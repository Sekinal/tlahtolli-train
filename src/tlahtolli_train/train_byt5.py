"""Byte-level Encoder-Decoder MT Contender (google/byt5-large 1.23B / google/byt5-xl 3.74B).

Operates on raw UTF-8 bytes with a bidirectional encoder, capturing Nahuatl polysynthetic
prefixes/suffixes, saltillos (h/j), vowel-length macrons, and cross-orthography patterns
natively without BPE subword fragmentation. Evaluates on the exact same zero-leakage
AmericasNLP 2021 + Meta BOUQuET dev & test splits as Qwen3.5-4B.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl

from tlahtolli_train.orthography import to_inali_norm


def format_byt5_prefix(src_lang: str, tgt_lang: str, variant: str) -> str:
    """Compact byte-efficient task tag for ByT5 (e.g. `es->nah[nhe]: `)."""
    if variant and variant != "unknown":
        return f"{src_lang}->{tgt_lang}[{variant}]: "
    return f"{src_lang}->{tgt_lang}: "


def build_byt5_pairs_from_sft(
    sft_parquet: Path,
    pivot_parquet: Path | None,
    *,
    tag_dropout: float = 0.25,
    seed: int = 3407,
) -> list[dict[str, str]]:
    """Extract clean MT pairs from Mix v2 stage2_sft + optional pivoted EN<->NAH parquet."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []

    def _consume(parquet_path: Path) -> None:
        df = pl.read_parquet(parquet_path)
        for r in df.iter_rows(named=True):
            task = str(r.get("task") or r.get("bucket") or "")
            if not task.startswith(
                ("mt_", "tail_variant_mt", "orthography_conv", "secular_mt", "lexical_orth")
            ):
                continue
            msgs = r["messages"]
            if not msgs or len(msgs) < 2:
                continue
            user = str(msgs[0]["content"])
            assistant = str(msgs[1]["content"]).strip()
            if "\n" not in user or not assistant:
                continue
            header, body = user.split("\n", 1)
            body = body.strip()
            if not body:
                continue
            v = str(r.get("variant") or "unknown")
            use_v = v if (rng.random() >= tag_dropout and v != "unknown") else ""
            if task.startswith("orthography_conv"):
                tgt = "inali" if "INALI" in header else "sep"
                prefix = f"orth->{tgt}: "
            elif "to_nah" in task:
                src_l = "en" if ("English" in header or "en" in task) else "es"
                prefix = format_byt5_prefix(src_l, "nah", use_v)
            else:
                tgt_l = "en" if ("English" in header or "en" in task) else "es"
                prefix = format_byt5_prefix("nah", tgt_l, use_v)
            rows.append({"input_text": prefix + body, "target_text": assistant})

    _consume(sft_parquet)
    if pivot_parquet and pivot_parquet.exists():
        _consume(pivot_parquet)
    rng.shuffle(rows)
    return rows


def eval_byt5_benchmarks(
    model: Any,
    tokenizer: Any,
    benchmarks_path: Path,
    output_path: Path,
    *,
    split: str = "dev",
    max_samples: int = 150,
    batch_size: int = 64,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    import sacrebleu
    import torch

    model.eval()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    keys = [k for k in sorted(benchmarks) if (split == "all" or f"_{split}_" in k)]

    results: dict[str, Any] = {}
    t0 = time.time()
    for key in keys:
        rows = benchmarks[key][:max_samples] if max_samples > 0 else benchmarks[key]
        if not rows:
            continue
        inputs = [
            format_byt5_prefix(r["src_lang"], r["tgt_lang"], r.get("variant", "unknown")) + r["src"]
            for r in rows
        ]
        refs = [r["tgt"] for r in rows]
        preds: list[str] = []
        for i in range(0, len(inputs), batch_size):
            enc = tokenizer(
                inputs[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    num_beams=4,
                    early_stopping=True,
                )
            preds.extend(s.strip() for s in tokenizer.batch_decode(out, skip_special_tokens=True))

        chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        is_to_nah = rows[0]["tgt_lang"] == "nah"
        chrf_inali = (
            sacrebleu.corpus_chrf(
                [to_inali_norm(p) for p in preds],
                [[to_inali_norm(r) for r in refs]],
                word_order=2,
            ).score
            if is_to_nah
            else chrf
        )
        results[key] = {
            "n": len(rows),
            "chrfpp": round(chrf, 2),
            "chrfpp_inali": round(chrf_inali, 2),
            "bleu": round(bleu, 2),
            "samples": [
                {"src": rows[j]["src"], "ref": refs[j], "pred": preds[j]}
                for j in range(min(5, len(rows)))
            ],
        }
        print(
            f"  {key:36s} | n={len(rows):4d} | chrF++={chrf:5.2f} | "
            f"INALI={chrf_inali:5.2f} | BLEU={bleu:5.2f}",
            flush=True,
        )

    to_nah = [k for k in results if k.endswith(("_to_nah", "_to_nhe", "_to_azz", "_to_nlv"))]
    from_nah = [k for k in results if k.endswith(("_to_es", "_to_en"))]
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "mean_chrfpp_all": round(
            sum(results[k]["chrfpp"] for k in results) / max(1, len(results)), 2
        ),
        "mean_chrfpp_to_nah": round(
            sum(results[k]["chrfpp"] for k in to_nah) / max(1, len(to_nah)), 2
        ),
        "mean_chrfpp_to_nah_inali": round(
            sum(results[k]["chrfpp_inali"] for k in to_nah) / max(1, len(to_nah)), 2
        ),
        "mean_chrfpp_from_nah": round(
            sum(results[k]["chrfpp"] for k in from_nah) / max(1, len(from_nah)), 2
        ),
        "benchmarks": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[byt5] EVAL ({split}) DONE in {summary['elapsed_sec']}s | "
        f"ALL={summary['mean_chrfpp_all']} | "
        f"->NAH={summary['mean_chrfpp_to_nah']} (INALI={summary['mean_chrfpp_to_nah_inali']}) | "
        f"NAH->={summary['mean_chrfpp_from_nah']}",
        flush=True,
    )
    return summary


def main() -> None:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    parser = argparse.ArgumentParser(
        description="Train and evaluate ByT5 byte-level Nahuatl MT model."
    )
    parser.add_argument("--base-model", type=str, default="google/byt5-large")
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--pivot-parquet", type=Path, default=None)
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-source-bytes", type=int, default=384)
    parser.add_argument("--max-target-bytes", type=int, default=384)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[byt5] Loading {args.base_model} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model, dtype=torch.bfloat16)

    train_pairs = build_byt5_pairs_from_sft(args.sft_parquet, args.pivot_parquet)
    val_pairs = build_byt5_pairs_from_sft(args.val_parquet, None, tag_dropout=0.25)
    print(f"[byt5] Train pairs: {len(train_pairs):,} | Val pairs: {len(val_pairs):,}", flush=True)

    train_ds = Dataset.from_list(train_pairs)
    val_ds = Dataset.from_list(val_pairs)

    def _tok(batch: dict[str, list[str]]) -> dict[str, Any]:
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=args.max_source_bytes,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=args.max_target_bytes,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_tok = train_ds.map(
        _tok, batched=True, num_proc=8, remove_columns=["input_text", "target_text"]
    )
    val_tok = val_ds.map(
        _tok, batched=True, num_proc=4, remove_columns=["input_text", "target_text"]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=3407,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8),
    )

    print(f"[byt5] Starting {args.base_model} training ({args.epochs} epochs)...", flush=True)
    stats = trainer.train()
    print(f"[byt5] Training complete in {(time.time() - t0) / 60:.1f}m: {stats}", flush=True)

    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    eval_byt5_benchmarks(
        model,
        tokenizer,
        args.benchmarks,
        args.eval_dir / "byt5_large_dev.json",
        split="dev",
        max_samples=150,
        batch_size=64,
    )
    eval_byt5_benchmarks(
        model,
        tokenizer,
        args.benchmarks,
        args.eval_dir / "byt5_large_test.json",
        split="test",
        max_samples=300,
        batch_size=64,
    )


if __name__ == "__main__":
    main()
