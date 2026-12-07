"""Stage 2: Secular Annealing + Multi-Task Chat/MT SFT of Qwen3.5-4B with Unsloth bf16 rsLoRA.

Loads the merged Stage-1 CPT bf16 checkpoint, attaches a fresh bf16 rsLoRA (r=32, alpha=64) across
all 12 text linear projections (full_attn + linear_attn Gated DeltaNet + MLP), mixes in ~20% clean
Spanish/English general chat replay, and trains strictly on assistant response tokens with Qwen3.5's
native non-thinking template (`<|im_start|>assistant\n<think>\n\n</think>\n\n`).
"""

from __future__ import annotations

import unsloth  # noqa: F401  # isort: skip  # pyright: ignore[reportUnusedImport]
import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch._dynamo
from datasets import Dataset, load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

torch._dynamo.config.suppress_errors = True


def load_chat_replay(target_examples: int, seed: int = 3407) -> list[dict[str, Any]]:
    """Load ~50/50 Spanish & English general instruction/chat turns for forgetting resistance."""
    es_target = target_examples // 2
    en_target = target_examples - es_target
    out: list[dict[str, Any]] = []

    print(
        f"[replay] Loading general chat replay: ~{es_target:,} ES + ~{en_target:,} EN...",
        flush=True,
    )
    # 1. Spanish chat replay from OpenAssistant oasst2 (public, clean, multi-turn)
    try:
        ds_es = load_dataset("OpenAssistant/oasst2", split="train")
        by_id: dict[str, dict[str, Any]] = {}
        for row in ds_es:
            if row.get("lang") == "es" and not row.get("deleted"):
                by_id[str(row["message_id"])] = row
        es_pairs: list[dict[str, Any]] = []
        for row in by_id.values():
            if row.get("role") == "assistant" and row.get("parent_id") in by_id:
                parent = by_id[str(row["parent_id"])]
                if parent.get("role") == "prompter":
                    u = str(parent.get("text") or "").strip()
                    a = str(row.get("text") or "").strip()
                    if 10 <= len(u) <= 1500 and 15 <= len(a) <= 2500:
                        es_pairs.append(
                            {
                                "messages": [
                                    {"role": "user", "content": u},
                                    {"role": "assistant", "content": a},
                                ]
                            }
                        )
        rng = random.Random(seed)
        rng.shuffle(es_pairs)
        out.extend(es_pairs[:es_target])
        print(
            f"[replay] Loaded {min(len(es_pairs), es_target):,} ES chat pairs from oasst2",
            flush=True,
        )
    except Exception as exc:
        print(f"[replay] WARNING: oasst2 ES load failed ({exc})", flush=True)

    # Top up ES if needed using CohereLabs/aya_dataset (Spanish)
    if len(out) < es_target:
        need = es_target - len(out)
        try:
            ds_aya = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True)
            added = 0
            for row in ds_aya:
                if row.get("language_code") == "spa":
                    u = str(row.get("inputs") or "").strip()
                    a = str(row.get("targets") or "").strip()
                    if 10 <= len(u) <= 1500 and 10 <= len(a) <= 2500:
                        out.append(
                            {
                                "messages": [
                                    {"role": "user", "content": u},
                                    {"role": "assistant", "content": a},
                                ]
                            }
                        )
                        added += 1
                        if added >= need:
                            break
            print(f"[replay] Added {added:,} ES chat pairs from aya_dataset", flush=True)
        except Exception as exc:
            print(f"[replay] WARNING: aya_dataset ES top-up failed ({exc})", flush=True)

    # 2. English chat replay from HuggingFaceH4/ultrachat_200k
    en_added = 0
    try:
        ds_en = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        ds_en = ds_en.shuffle(seed=seed + 2, buffer_size=2000)
        for row in ds_en:
            msgs = row.get("messages") or []
            if (
                len(msgs) >= 2
                and msgs[0].get("role") == "user"
                and msgs[1].get("role") == "assistant"
            ):
                u = str(msgs[0].get("content") or "").strip()
                a = str(msgs[1].get("content") or "").strip()
                if 10 <= len(u) <= 1500 and 15 <= len(a) <= 2500:
                    out.append(
                        {
                            "messages": [
                                {"role": "user", "content": u},
                                {"role": "assistant", "content": a},
                            ]
                        }
                    )
                    en_added += 1
                    if en_added >= en_target:
                        break
        print(f"[replay] Loaded {en_added:,} EN chat pairs from ultrachat_200k", flush=True)
    except Exception as exc:
        print(f"[replay] WARNING: ultrachat_200k EN load failed ({exc})", flush=True)

    return out


def format_chat_texts(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
    """Render user/assistant conversations into Qwen3.5's exact non-thinking template."""
    formatted: list[dict[str, str]] = []
    for r in rows:
        txt = tokenizer.apply_chat_template(
            r["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        formatted.append({"text": txt})
    return formatted


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Qwen3.5-4B bf16 LoRA Secular SFT")
    parser.add_argument(
        "--stage1-model", type=str, default="/content/checkpoints/stage1_cpt_merged"
    )
    parser.add_argument(
        "--train-parquet", type=Path, default=Path("/content/data/stage2_sft.parquet")
    )
    parser.add_argument(
        "--extra-sft-parquet", type=Path, default=None, help="Optional pivoted EN<->NAH parquet"
    )
    parser.add_argument("--val-parquet", type=Path, default=Path("/content/data/val_sft.parquet"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/content/checkpoints/stage2_sft_lora")
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=Path("/content/checkpoints/qwen35_4b_tlahtolli_v21_merged"),
    )
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--replay-ratio", type=float, default=0.18)
    parser.add_argument("--grad-ckpt", choices=["none", "true", "unsloth"], default="none")
    parser.add_argument("--optim", type=str, default="adamw_torch_fused")
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--skip-pre-val", action="store_true", default=False)
    parser.add_argument("--full-finetuning", action="store_true", default=False)
    parser.add_argument("--skip-merge", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.time()
    mode_label = "FULL bf16" if args.full_finetuning else f"bf16 rsLoRA r={args.lora_r}"
    print(f"[stage2] Loading Stage-1 model {args.stage1_model} ({mode_label})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.stage1_model,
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
            f"[stage2] FULL bf16 SFT enabled (grad_ckpt={gc_arg}, "
            f"optim={args.optim}, lr={args.lr})",
            flush=True,
        )
        if gc_arg is False and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
    else:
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
        print(
            f"[stage2] Attaching Stage-2 bf16 rsLoRA r={args.lora_r}, alpha={args.lora_alpha}, "
            f"grad_ckpt={gc_arg}, optim={args.optim}...",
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

    for name, p in model.named_parameters():
        if "visual" in name and p.requires_grad:
            p.requires_grad = False

    train_raw = load_dataset("parquet", data_files=str(args.train_parquet), split="train")
    val_raw = load_dataset("parquet", data_files=str(args.val_parquet), split="train")

    train_list = [{"messages": m} for m in train_raw["messages"]]
    if args.extra_sft_parquet and args.extra_sft_parquet.exists():
        extra_raw = load_dataset("parquet", data_files=str(args.extra_sft_parquet), split="train")
        train_list.extend({"messages": m} for m in extra_raw["messages"])
        print(
            f"[stage2] Added {len(extra_raw):,} pivoted EN<->NAH SFT turns "
            f"from {args.extra_sft_parquet}",
            flush=True,
        )
    val_list = [{"messages": m} for m in val_raw["messages"]]

    if args.replay_ratio > 0:
        n_replay = int(len(train_list) * (args.replay_ratio / (1.0 - args.replay_ratio)))
        n_replay = min(n_replay, 55_000)
        replay = load_chat_replay(n_replay, seed=3407)
        train_list.extend(replay)

    rng = random.Random(3407)
    rng.shuffle(train_list)

    train_formatted = format_chat_texts(train_list, tokenizer)
    val_formatted = format_chat_texts(val_list, tokenizer)

    # Sanity-check exact response delimiter before attaching train_on_responses_only
    sample_txt = train_formatted[0]["text"]
    print(f"[stage2] Sample rendered SFT turn:\n{sample_txt[:500]}\n---", flush=True)
    if "<|im_start|>assistant\n<think>\n\n</think>\n\n" in sample_txt:
        response_part = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    else:
        response_part = "<|im_start|>assistant\n"
    print(f"[stage2] Using response_part={response_part!r}", flush=True)

    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    train_ds = Dataset.from_list(train_formatted)
    val_ds = Dataset.from_list(val_formatted)
    print(
        f"[stage2] Final Stage-2 train examples: {len(train_ds):,} | val examples: {len(val_ds):,}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=text_tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            output_dir=str(args.output_dir),
            dataset_text_field="text",
            max_length=args.max_seq_length,
            packing=True,
            dataset_num_proc=8,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=0.05,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            bf16=True,
            fp16=False,
            gradient_checkpointing=(gc_arg is not False),
            optim=args.optim,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            logging_steps=20,
            eval_strategy="steps",
            eval_steps=args.eval_steps if args.max_steps <= 0 else max(20, args.max_steps // 2),
            save_strategy="steps",
            save_steps=args.save_steps if args.max_steps <= 0 else max(50, args.max_steps),
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            seed=3407,
            report_to="none",
        ),
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part=response_part,
    )

    if args.skip_pre_val:
        pre_eval: dict[str, Any] = {}
    else:
        print("[stage2] Computing Pre-SFT eval_loss on val_sft...", flush=True)
        pre_eval = trainer.evaluate()
        print(f"[stage2] Pre-SFT eval: {pre_eval}", flush=True)

    print("[stage2] Starting Stage-2 bf16 rsLoRA Secular Annealing SFT...", flush=True)
    stats = trainer.train()
    print(f"[stage2] Training complete: {stats}", flush=True)

    post_eval = trainer.evaluate()
    print(f"[stage2] Post-SFT eval: {post_eval}", flush=True)

    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    summary = {
        "stage": "stage2_sft_lora",
        "stage1_model": args.stage1_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "global_step": int(stats.global_step),
        "train_loss": round(float(stats.training_loss), 4),
        "pre_eval_loss": round(float(pre_eval.get("eval_loss", 0.0)), 4),
        "post_eval_loss": round(float(post_eval.get("eval_loss", 0.0)), 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.output_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not args.skip_merge:
        if args.full_finetuning:
            print(
                f"[stage2] Full bf16 SFT model saved at {args.output_dir}; "
                f"symlinking to {args.merged_dir}",
                flush=True,
            )
            args.merged_dir.parent.mkdir(parents=True, exist_ok=True)
            if not (args.merged_dir.exists() or args.merged_dir.is_symlink()):
                args.merged_dir.symlink_to(args.output_dir.resolve())
        else:
            print(
                f"[stage2] Merging Stage-2 SFT LoRA into final bf16 at {args.merged_dir}...",
                flush=True,
            )
            args.merged_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained_merged(
                str(args.merged_dir),
                tokenizer,
                save_method="merged_16bit",
            )
            print(f"[stage2] Final merged bf16 model saved to {args.merged_dir}", flush=True)


if __name__ == "__main__":
    main()
