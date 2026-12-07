"""Stage 1: Continued Pretraining (CPT) of Qwen3.5-4B with Unsloth bf16 High-Rank rsLoRA.

Key architectural choices for Qwen3.5-4B:
- `load_in_4bit=False` (bf16): avoids Gated DeltaNet quantization drift (per Unsloth docs).
- Targets ALL 12 text linear projections across both full_attention (8 layers) AND linear_attn
  Gated DeltaNet (24 layers) + MLP, plus `embed_tokens` (tied with `lm_head`) with differential LR.
- Mixes ~15% clean Spanish & English replay streamed from HF to prevent catastrophic forgetting.
- Evaluates periodically on stratified `val_cpt.parquet` (secular + religious tracked separately).
- Merges the trained CPT adapter cleanly into bf16 for Stage-2 Secular Annealing SFT.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch._dynamo
from datasets import Dataset, load_dataset, load_from_disk
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments

# Fall back gracefully on torch 2.12 Inductor CantSplit dynamic-shape edge cases
torch._dynamo.config.suppress_errors = True


def load_es_en_replay(target_words: int, seed: int = 3407) -> list[dict[str, Any]]:
    """Stream clean Spanish Wikipedia (67%) + English FineWeb-Edu (33%) replay documents."""
    es_target = int(target_words * 0.67)
    en_target = target_words - es_target
    rows: list[dict[str, Any]] = []

    print(
        f"[replay] Streaming ES Wikipedia (~{es_target:,} w) + "
        f"EN FineWeb-Edu (~{en_target:,} w)...",
        flush=True,
    )
    try:
        ds_es = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
        ds_es = ds_es.shuffle(seed=seed, buffer_size=2000)
        acc = 0
        for item in ds_es:
            txt = (item.get("text") or "").strip()
            if len(txt) < 200:
                continue
            # Trim super-long articles to ~600 words for balanced packing
            words = txt.split()
            if len(words) > 600:
                txt = " ".join(words[:600])
                wc = 600
            else:
                wc = len(words)
            rows.append({"text": txt, "bucket": "replay_es", "variant": "es", "words": wc})
            acc += wc
            if acc >= es_target:
                break
        print(f"[replay] Loaded {len(rows):,} ES docs ({acc:,} words)", flush=True)
    except Exception as exc:
        print(
            f"[replay] WARNING: ES Wikipedia stream failed ({exc}); continuing without ES replay",
            flush=True,
        )

    en_start = len(rows)
    try:
        ds_en = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        ds_en = ds_en.shuffle(seed=seed + 1, buffer_size=2000)
        acc = 0
        for item in ds_en:
            txt = (item.get("text") or "").strip()
            if len(txt) < 200:
                continue
            words = txt.split()
            if len(words) > 600:
                txt = " ".join(words[:600])
                wc = 600
            else:
                wc = len(words)
            rows.append({"text": txt, "bucket": "replay_en", "variant": "en", "words": wc})
            acc += wc
            if acc >= en_target:
                break
        print(f"[replay] Loaded {len(rows) - en_start:,} EN docs ({acc:,} words)", flush=True)
    except Exception as exc:
        print(
            f"[replay] WARNING: EN FineWeb-Edu stream failed ({exc}); continuing without EN replay",
            flush=True,
        )

    return rows


def eval_per_bucket_loss(
    model: Any,
    tokenizer: Any,
    val_ds: Dataset,
    *,
    max_seq_length: int,
) -> dict[str, float]:
    """Compute exact NLL / perplexity per validation bucket (secular vs religious)."""
    model.eval()
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    buckets: dict[str, list[str]] = {}
    for row in val_ds:
        b = str(row.get("bucket", "all"))
        buckets.setdefault(b, []).append(str(row["text"]))

    metrics: dict[str, float] = {}
    with torch.inference_mode():
        for b, texts in sorted(buckets.items()):
            total_loss = 0.0
            total_toks = 0
            for i in range(0, len(texts), 8):
                batch = texts[i : i + 8]
                enc = text_tok(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_length,
                ).to("cuda")
                labels = enc["input_ids"].clone()
                labels[enc["attention_mask"] == 0] = -100
                out = model(**enc, labels=labels)
                valid_toks = int((labels != -100).sum().item())
                total_loss += float(out.loss.item()) * valid_toks
                total_toks += valid_toks
            avg_nll = total_loss / max(1, total_toks)
            metrics[f"{b}_nll"] = round(avg_nll, 4)
            metrics[f"{b}_ppl"] = round(math.exp(min(avg_nll, 20.0)), 2)
    model.train()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1: Qwen3.5-4B bf16 LoRA CPT on Tlahtolli v2.1"
    )
    parser.add_argument("--base-model", type=str, default="unsloth/Qwen3.5-4B")
    parser.add_argument(
        "--train-parquet", type=Path, default=Path("/content/data/stage1_cpt.parquet")
    )
    parser.add_argument("--val-parquet", type=Path, default=Path("/content/data/val_cpt.parquet"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/content/checkpoints/stage1_cpt_lora")
    )
    parser.add_argument(
        "--merged-dir", type=Path, default=Path("/content/checkpoints/stage1_cpt_merged")
    )
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--embed-lr", type=float, default=2.5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument(
        "--max-steps", type=int, default=-1, help=">0 overrides epochs (e.g. smoke test)"
    )
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--grad-ckpt", choices=["none", "true", "unsloth"], default="unsloth")
    parser.add_argument("--optim", type=str, default="adamw_8bit")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--eval-steps", type=int, default=150)
    parser.add_argument("--save-steps", type=int, default=300)
    parser.add_argument("--skip-pre-val", action="store_true", default=False)
    parser.add_argument("--full-finetuning", action="store_true", default=False)
    parser.add_argument("--train-embeddings", action="store_true", default=True)
    parser.add_argument("--no-train-embeddings", dest="train_embeddings", action="store_false")
    parser.add_argument("--skip-merge", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.time()
    mode_label = "FULL bf16" if args.full_finetuning else f"bf16 rsLoRA r={args.lora_r}"
    print(f"[stage1] Loading {args.base_model} ({mode_label}, load_in_4bit=False)...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        full_finetuning=args.full_finetuning,
    )

    gc_arg: bool | str = (
        False if args.grad_ckpt == "none" else (True if args.grad_ckpt == "true" else "unsloth")
    )
    if args.full_finetuning:
        print(
            f"[stage1] FULL bf16 CPT enabled (grad_ckpt={gc_arg}, "
            f"optim={args.optim}, lr={args.lr})",
            flush=True,
        )
        if gc_arg is False and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
    else:
        # All 12 text linears: full_attn (8 layers) + linear_attn GDN (24 layers) + MLP
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        if args.train_embeddings:
            # Qwen3.5-4B has tie_word_embeddings=True; Unsloth handles embed_tokens + lm_head
            target_modules.extend(["embed_tokens", "lm_head"])

        print(
            f"[stage1] Attaching bf16 rsLoRA r={args.lora_r}, alpha={args.lora_alpha}, "
            f"grad_ckpt={gc_arg}, optim={args.optim}, targets={target_modules}",
            flush=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=target_modules,
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing=gc_arg,
            random_state=3407,
            use_rslora=True,
        )

    # Explicitly freeze any vision encoder parameters so text CPT never touches vision weights
    frozen_vis = 0
    for name, p in model.named_parameters():
        if "visual" in name and p.requires_grad:
            p.requires_grad = False
            frozen_vis += p.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"[stage1] Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%) | "
        f"frozen_visual={frozen_vis:,}",
        flush=True,
    )

    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    eos = text_tok.eos_token or "<|endoftext|>"

    train_cache = args.cache_dir / "stage1_train_ds" if args.cache_dir else None
    val_cache = args.cache_dir / "stage1_val_ds" if args.cache_dir else None
    if train_cache and val_cache and train_cache.exists() and val_cache.exists():
        print(f"[stage1] Loading cached datasets from {args.cache_dir}...", flush=True)
        train_ds = load_from_disk(str(train_cache))
        val_ds = load_from_disk(str(val_cache))
    else:
        print(
            f"[stage1] Loading {args.train_parquet} and {args.val_parquet} (EOS={eos!r})...",
            flush=True,
        )
        train_raw = load_dataset("parquet", data_files=str(args.train_parquet), split="train")
        val_raw = load_dataset("parquet", data_files=str(args.val_parquet), split="train")

        tlahtolli_words = int(sum(train_raw["words"]))
        train_rows = [{"text": t + eos} for t in train_raw["text"]]
        if args.replay_ratio > 0:
            replay_words = int(tlahtolli_words * (args.replay_ratio / (1.0 - args.replay_ratio)))
            replay_rows = load_es_en_replay(replay_words, seed=3407)
            train_rows.extend({"text": r["text"] + eos} for r in replay_rows)

        rng = random.Random(3407)
        rng.shuffle(train_rows)
        train_ds = Dataset.from_list(train_rows)
        val_ds = val_raw.map(lambda ex: {"text": ex["text"] + eos})
        if train_cache and val_cache:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
            train_ds.save_to_disk(str(train_cache))
            val_ds.save_to_disk(str(val_cache))
            print(f"[stage1] Cached datasets to {args.cache_dir}", flush=True)
    print(
        f"[stage1] Final Stage-1 train docs: {len(train_ds):,} | val docs: {len(val_ds):,}",
        flush=True,
    )

    if args.skip_pre_val:
        pre_val: dict[str, float] = {}
    else:
        print("[stage1] Computing Step-0 per-bucket validation NLL/PPL...", flush=True)
        pre_val = eval_per_bucket_loss(model, tokenizer, val_ds, max_seq_length=args.max_seq_length)
        print(f"[stage1] Pre-CPT val metrics: {json.dumps(pre_val)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = UnslothTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.05,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        embedding_learning_rate=args.embed_lr,
        bf16=True,
        fp16=False,
        gradient_checkpointing=(gc_arg is not False),
        optim=args.optim,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps if args.max_steps <= 0 else max(20, args.max_steps // 2),
        save_strategy="steps",
        save_steps=args.save_steps if args.max_steps <= 0 else max(50, args.max_steps),
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        seed=3407,
        report_to="none",
        dataset_num_proc=8,
        packing=True,
        max_length=args.max_seq_length,
        dataset_text_field="text",
    )

    trainer = UnslothTrainer(
        model=model,
        processing_class=text_tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
    )

    print("[stage1] Starting Stage-1 bf16 rsLoRA CPT...", flush=True)
    stats = trainer.train()
    print(f"[stage1] Training complete: {stats}", flush=True)

    print("[stage1] Computing Post-CPT per-bucket validation NLL/PPL...", flush=True)
    post_val = eval_per_bucket_loss(model, tokenizer, val_ds, max_seq_length=args.max_seq_length)
    print(f"[stage1] Post-CPT val metrics: {json.dumps(post_val)}", flush=True)

    # Save LoRA adapter
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    summary = {
        "stage": "stage1_cpt_lora",
        "base_model": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "embed_lr": args.embed_lr,
        "train_docs": len(train_ds),
        "val_docs": len(val_ds),
        "global_step": int(stats.global_step),
        "train_loss": round(float(stats.training_loss), 4),
        "pre_val": pre_val,
        "post_val": post_val,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.output_dir / "stage1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[stage1] Saved summary to {args.output_dir / 'stage1_summary.json'}", flush=True)

    if not args.skip_merge:
        if args.full_finetuning:
            print(
                f"[stage1] Full bf16 model already saved at {args.output_dir}; "
                f"symlinking to {args.merged_dir}",
                flush=True,
            )
            args.merged_dir.parent.mkdir(parents=True, exist_ok=True)
            if args.merged_dir.exists() or args.merged_dir.is_symlink():
                pass
            else:
                args.merged_dir.symlink_to(args.output_dir.resolve())
        else:
            print(
                f"[stage1] Merging Stage-1 CPT LoRA into bf16 at {args.merged_dir}...", flush=True
            )
            args.merged_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained_merged(
                str(args.merged_dir),
                tokenizer,
                save_method="merged_16bit",
            )
            print(f"[stage1] Merged bf16 checkpoint saved to {args.merged_dir}", flush=True)


if __name__ == "__main__":
    main()
