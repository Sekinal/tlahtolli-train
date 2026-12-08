"""Apples-to-apples ByT5-Large & NLLB-200-3.3B baselines on exact Mix v3 zero-leakage MT data.

Trains dedicated seq2seq NMT baselines (`google/byt5-large` 1.23B byte-level and
`facebook/nllb-200-3.3B` 3.3B dense — matching Qwen4-35B-A3B's 3B active params) on the EXACT
same zero-leakage parallel pairs from `stage2_sft.parquet` + `stage2_pivot_en_nah.parquet`, and
evaluates on the EXACT same `2,100`-sentence `dev` (14 splits) and untouched `3,600`-sentence
`Meta BOUQuET test` (12 splits) using identical `sacrebleu` ChrF / chrF++ / INALI / BLEU metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from tlahtolli_train.eval_chrf import clean_generation
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen4_gspo import _extract_src_from_prompt, _infer_langs_from_task

_MT_TASKS = frozenset(
    {
        "mt_gold_from_nah",
        "mt_gold_to_nah",
        "mt_silver_from_nah",
        "mt_silver_to_nah",
        "mt_pivot_en_to_nah",
        "mt_pivot_en_from_nah",
        "tail_variant_mt",
    }
)

_NAH_VARIANTS = (
    "nhe",
    "nhw",
    "azz",
    "nlv",
    "nhn",
    "nhi",
    "nci",
    "ppl",
    "ngu",
    "ncj",
    "ncx",
    "nch",
    "nsu",
    "nhg",
    "ncl",
    "nah",
)


@dataclass(frozen=True, slots=True)
class MTPair:
    src: str
    tgt: str
    src_lang: str
    tgt_lang: str
    variant: str


def _norm_variant(v: str) -> str:
    vv = (v or "").strip().lower()
    if vv in _NAH_VARIANTS:
        return vv
    return "nah"


def load_eval_keys(benchmarks_path: Path) -> set[str]:
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    keys: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            for field in ("src", "tgt"):
                val = str(r.get(field, "")).strip()
                if val:
                    keys.add(dedup_key(val))
                    keys.add(dedup_key(to_inali_norm(val)))
    return keys


def load_zero_leakage_mt_pairs(
    sft_parquet: Path,
    extra_parquet: Path | None,
    benchmarks_path: Path,
    *,
    exclude_bible: bool = False,
    seed: int = 3407,
) -> list[MTPair]:
    """Extract all zero-leakage parallel MT pairs from Mix v3 SFT parquets."""
    eval_keys = load_eval_keys(benchmarks_path)
    raw_rows = pq.read_table(sft_parquet).to_pylist()
    if extra_parquet is not None and extra_parquet.exists():
        raw_rows.extend(pq.read_table(extra_parquet).to_pylist())

    pairs: list[MTPair] = []
    skipped_leak = 0
    for r in raw_rows:
        task = str(r.get("task") or "")
        if task not in _MT_TASKS:
            continue
        if exclude_bible:
            src_name = str(r.get("source") or "").lower()
            if "bible" in src_name or "ebible" in src_name or "scripture" in src_name:
                continue
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        u_txt = ""
        a_txt = ""
        for m in msgs:
            if m.get("role") == "user":
                u_txt = str(m.get("content") or "").strip()
            elif m.get("role") == "assistant":
                a_txt = str(m.get("content") or "").strip()
        if not u_txt or not a_txt:
            continue
        langs = _infer_langs_from_task(task, u_txt)
        if langs is None:
            continue
        src_lang, tgt_lang = langs
        src_txt = _extract_src_from_prompt(u_txt)
        if not src_txt:
            continue
        if (
            dedup_key(src_txt) in eval_keys
            or dedup_key(a_txt) in eval_keys
            or dedup_key(to_inali_norm(src_txt)) in eval_keys
            or dedup_key(to_inali_norm(a_txt)) in eval_keys
        ):
            skipped_leak += 1
            continue
        pairs.append(
            MTPair(
                src=src_txt,
                tgt=a_txt,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                variant=_norm_variant(str(r.get("variant") or "nah")),
            )
        )

    rng = random.Random(seed)
    rng.shuffle(pairs)
    print(
        f"[seq2seq] Loaded {len(pairs):,} zero-leakage MT pairs "
        f"(excluded {skipped_leak:,} eval overlaps).",
        flush=True,
    )
    return pairs


def byt5_format_source(p: MTPair) -> str:
    if p.tgt_lang == "nah":
        return f"translate {p.src_lang} to nah ({p.variant}): {p.src}"
    if p.src_lang == "nah":
        return f"translate nah ({p.variant}) to {p.tgt_lang}: {p.src}"
    return f"translate {p.src_lang} to {p.tgt_lang}: {p.src}"


def nllb_lang_tag(lang: str, variant: str) -> str:
    if lang == "es":
        return "spa_Latn"
    if lang == "en":
        return "eng_Latn"
    v = _norm_variant(variant)
    return f"nah_{v}_Latn"


def _setup_nllb_tokenizer_and_model(
    model_name: str, device: str
) -> tuple[Any, Any, dict[str, int]]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)

    new_tags = [f"nah_{v}_Latn" for v in _NAH_VARIANTS]
    to_add = [t for t in new_tags if t not in tokenizer.get_vocab()]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        model.resize_token_embeddings(len(tokenizer))
        spa_id = int(tokenizer.convert_tokens_to_ids("spa_Latn"))
        emb = model.get_input_embeddings().weight
        out_emb = model.get_output_embeddings().weight
        with torch.no_grad():
            for t in to_add:
                tid = int(tokenizer.convert_tokens_to_ids(t))
                emb[tid].copy_(emb[spa_id])
                if out_emb is not None and out_emb.data_ptr() != emb.data_ptr():
                    out_emb[tid].copy_(out_emb[spa_id])

    tag_to_id: dict[str, int] = {
        "spa_Latn": int(tokenizer.convert_tokens_to_ids("spa_Latn")),
        "eng_Latn": int(tokenizer.convert_tokens_to_ids("eng_Latn")),
    }
    for t in new_tags:
        tag_to_id[t] = int(tokenizer.convert_tokens_to_ids(t))

    model.to(device)
    return model, tokenizer, tag_to_id


def _encode_nllb_batch(
    batch: list[MTPair],
    tokenizer: Any,
    tag_to_id: dict[str, int],
    *,
    max_len: int,
    include_labels: bool,
) -> tuple[Any, Any, Any | None]:
    import torch

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    src_tok = tokenizer(
        [p.src for p in batch],
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 2,
    )["input_ids"]
    src_seqs = [
        [tag_to_id[nllb_lang_tag(p.src_lang, p.variant)], *ids, eos_id]
        for p, ids in zip(batch, src_tok, strict=True)
    ]
    max_s = max(len(s) for s in src_seqs)
    input_ids = torch.full((len(batch), max_s), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_s), dtype=torch.long)
    for i, seq in enumerate(src_seqs):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, : len(seq)] = 1

    if not include_labels:
        return input_ids, attn_mask, None

    tgt_tok = tokenizer(
        [p.tgt for p in batch],
        add_special_tokens=False,
        truncation=True,
        max_length=max_len - 2,
    )["input_ids"]
    tgt_seqs = [
        [tag_to_id[nllb_lang_tag(p.tgt_lang, p.variant)], *ids, eos_id]
        for p, ids in zip(batch, tgt_tok, strict=True)
    ]
    max_t = max(len(s) for s in tgt_seqs)
    labels = torch.full((len(batch), max_t), -100, dtype=torch.long)
    for i, seq in enumerate(tgt_seqs):
        labels[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return input_ids, attn_mask, labels


def _evaluate_benchmarks(
    model: Any,
    tokenizer: Any,
    *,
    arch: str,
    tag_to_id: dict[str, int],
    benchmarks_path: Path,
    split: str,
    max_samples: int,
    batch_size: int,
    num_beams: int,
    max_new_tokens: int,
    max_src_len: int,
    out_path: Path,
    model_name: str,
) -> dict[str, Any]:
    import sacrebleu
    import torch

    st0 = time.time()
    model.eval()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    tag = f"_{split}_"
    keys = [k for k in sorted(benchmarks) if tag in k]
    results: dict[str, Any] = {}

    with torch.inference_mode():
        for k in keys:
            rows = benchmarks[k][:max_samples] if max_samples > 0 else benchmarks[k]
            preds: list[str] = []
            refs: list[str] = [r["tgt"] for r in rows]
            pairs = [
                MTPair(
                    src=r["src"],
                    tgt=r["tgt"],
                    src_lang=r["src_lang"],
                    tgt_lang=r["tgt_lang"],
                    variant=_norm_variant(r.get("variant", "nah")),
                )
                for r in rows
            ]

            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i : i + batch_size]
                if arch == "byt5":
                    enc = tokenizer(
                        [byt5_format_source(p) for p in chunk],
                        padding=True,
                        truncation=True,
                        max_length=max_src_len,
                        return_tensors="pt",
                    ).to("cuda")
                    gen = model.generate(
                        **enc,
                        num_beams=num_beams,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                else:
                    in_ids, attn_mask, _ = _encode_nllb_batch(
                        chunk, tokenizer, tag_to_id, max_len=max_src_len, include_labels=False
                    )
                    tgt_code_id = tag_to_id[
                        nllb_lang_tag(chunk[0].tgt_lang, chunk[0].variant)
                    ]
                    gen = model.generate(
                        input_ids=in_ids.to("cuda"),
                        attention_mask=attn_mask.to("cuda"),
                        forced_bos_token_id=tgt_code_id,
                        num_beams=num_beams,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                    )
                decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
                preds.extend(clean_generation(t) for t in decoded)

            chrf_wo0 = sacrebleu.corpus_chrf(preds, [refs], word_order=0).score
            chrf_raw = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
            bleu_raw = sacrebleu.corpus_bleu(preds, [refs]).score
            is_to_nah = rows[0]["tgt_lang"] == "nah"
            if is_to_nah:
                p_n = [to_inali_norm(p) for p in preds]
                r_n = [to_inali_norm(r) for r in refs]
                chrf_inali = sacrebleu.corpus_chrf(p_n, [r_n], word_order=2).score
                chrf_wo0_inali = sacrebleu.corpus_chrf(p_n, [r_n], word_order=0).score
            else:
                chrf_inali = chrf_raw
                chrf_wo0_inali = chrf_wo0

            results[k] = {
                "n": len(preds),
                "src_lang": rows[0]["src_lang"],
                "tgt_lang": rows[0]["tgt_lang"],
                "variant": rows[0].get("variant", "unknown"),
                "chrf_wo0": round(float(chrf_wo0), 2),
                "chrf_wo0_inali": round(float(chrf_wo0_inali), 2),
                "chrfpp": round(float(chrf_raw), 2),
                "chrfpp_inali": round(float(chrf_inali), 2),
                "bleu": round(float(bleu_raw), 2),
                "samples": [
                    {"src": rows[j]["src"], "ref": refs[j], "pred": preds[j]}
                    for j in range(min(5, len(preds)))
                ],
            }
            print(
                f"  [{arch}:{split}:b{num_beams}] {k:34s} | ChrF={chrf_wo0:5.2f} "
                f"| chrF++={chrf_raw:5.2f} | INALI={chrf_inali:5.2f} | BLEU={bleu_raw:5.2f}",
                flush=True,
            )

    to_nah = [v for v in results.values() if v["tgt_lang"] == "nah"]
    from_nah = [v for v in results.values() if v["tgt_lang"] != "nah"]
    summary = {
        "model": model_name,
        "arch": arch,
        "num_beams": num_beams,
        "split": split,
        "elapsed_sec": round(time.time() - st0, 1),
        "mean_chrfpp_all": round(
            sum(v["chrfpp"] for v in results.values()) / max(1, len(results)), 2
        ),
        "mean_chrfpp_to_nah": round(
            sum(v["chrfpp"] for v in to_nah) / max(1, len(to_nah)), 2
        ),
        "mean_chrfpp_to_nah_inali": round(
            sum(v["chrfpp_inali"] for v in to_nah) / max(1, len(to_nah)), 2
        ),
        "mean_chrfpp_from_nah": round(
            sum(v["chrfpp"] for v in from_nah) / max(1, len(from_nah)), 2
        ),
        "benchmarks": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[seq2seq-eval] {arch.upper()} {split.upper()} (beam={num_beams}) DONE in "
        f"{summary['elapsed_sec']}s | ALL={summary['mean_chrfpp_all']} | "
        f"->NAH={summary['mean_chrfpp_to_nah']} (INALI={summary['mean_chrfpp_to_nah_inali']}) | "
        f"NAH->={summary['mean_chrfpp_from_nah']}",
        flush=True,
    )
    model.train()
    return summary


def main() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Train & eval ByT5 / NLLB-200 MT baselines.")
    parser.add_argument("--arch", choices=["byt5", "nllb"], required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, default=None)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--microbatch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-src-len", type=int, default=384)
    parser.add_argument("--max-tgt-len", type=int, default=384)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pairs = load_zero_leakage_mt_pairs(
        args.sft_parquet, args.extra_sft_parquet, args.benchmarks, seed=args.seed
    )

    tag_to_id: dict[str, int] = {}
    if args.arch == "byt5":
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(
            "cuda"
        )
    else:
        model, tokenizer, tag_to_id = _setup_nllb_tokenizer_and_model(args.model, "cuda")

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[seq2seq] Loaded {args.model} ({n_params / 1e9:.2f}B params) in {time.time() - t0:.1f}s",
        flush=True,
    )

    grad_accum = max(1, args.batch_size // args.microbatch_size)
    steps_per_epoch = max(1, len(pairs) // args.batch_size)
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    warmup_steps = max(10, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=args.weight_decay,
        fused=True,
    )

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    rng = random.Random(args.seed)
    epoch_pairs = list(pairs)
    cursor = 0
    loss_ema = 0.0
    t_train = time.time()

    for step in range(1, total_steps + 1):
        mult = _lr_mult(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * mult
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(grad_accum):
            if cursor + args.microbatch_size > len(epoch_pairs):
                rng.shuffle(epoch_pairs)
                cursor = 0
            mb = epoch_pairs[cursor : cursor + args.microbatch_size]
            cursor += args.microbatch_size

            if args.arch == "byt5":
                enc = tokenizer(
                    [byt5_format_source(p) for p in mb],
                    padding=True,
                    truncation=True,
                    max_length=args.max_src_len,
                    return_tensors="pt",
                )
                tgt = tokenizer(
                    text_target=[p.tgt for p in mb],
                    padding=True,
                    truncation=True,
                    max_length=args.max_tgt_len,
                    return_tensors="pt",
                )
                lbl = tgt["input_ids"].clone()
                lbl[lbl == tokenizer.pad_token_id] = -100
                lbl_gpu = lbl.to("cuda", non_blocking=True)
                out = model(
                    input_ids=enc["input_ids"].to("cuda", non_blocking=True),
                    attention_mask=enc["attention_mask"].to("cuda", non_blocking=True),
                    labels=lbl_gpu,
                )
            else:
                in_ids, attn_mask, lbl = _encode_nllb_batch(
                    mb, tokenizer, tag_to_id, max_len=args.max_src_len, include_labels=True
                )
                assert lbl is not None
                lbl_gpu = lbl.to("cuda", non_blocking=True)
                out = model(
                    input_ids=in_ids.to("cuda", non_blocking=True),
                    attention_mask=attn_mask.to("cuda", non_blocking=True),
                    labels=lbl_gpu,
                )

            if args.label_smoothing > 0.0:
                logits = out.logits.float()
                flat_l = logits.reshape(-1, logits.size(-1))
                flat_t = lbl_gpu.reshape(-1)
                loss = F.cross_entropy(
                    flat_l, flat_t, ignore_index=-100, label_smoothing=args.label_smoothing
                )
            else:
                loss = out.loss
            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        loss_ema = step_loss if step == 1 else (0.92 * loss_ema + 0.08 * step_loss)

        if step % 50 == 0 or step == 1 or step == total_steps:
            elapsed = time.time() - t_train
            rate = (step * args.batch_size) / max(1e-6, elapsed)
            print(
                f"[seq2seq:{args.arch}] step {step:4d}/{total_steps} | "
                f"loss={loss_ema:.4f} gnorm={gnorm:.3f} lr={args.lr * mult:.2e} "
                f"rate={rate:.1f} pairs/s elapsed={elapsed / 60.0:.1f}m",
                flush=True,
            )

    # Save checkpoint cleanly
    ckpt_dir = args.output_dir / "final_model"
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    tokenizer.save_pretrained(ckpt_dir)

    # Evaluate on full zero-leakage DEV (greedy + beam=4) and untouched Meta BOUQuET TEST (beam=4)
    max_gen_toks = 384 if args.arch == "byt5" else 160
    _evaluate_benchmarks(
        model,
        tokenizer,
        arch=args.arch,
        tag_to_id=tag_to_id,
        benchmarks_path=args.benchmarks,
        split="dev",
        max_samples=args.dev_samples,
        batch_size=args.eval_batch_size,
        num_beams=1,
        max_new_tokens=max_gen_toks,
        max_src_len=args.max_src_len,
        out_path=args.output_dir / f"{args.arch}_dev_greedy.json",
        model_name=args.model,
    )
    _evaluate_benchmarks(
        model,
        tokenizer,
        arch=args.arch,
        tag_to_id=tag_to_id,
        benchmarks_path=args.benchmarks,
        split="dev",
        max_samples=args.dev_samples,
        batch_size=args.eval_batch_size,
        num_beams=4,
        max_new_tokens=max_gen_toks,
        max_src_len=args.max_src_len,
        out_path=args.output_dir / f"{args.arch}_dev_beam4.json",
        model_name=args.model,
    )
    _evaluate_benchmarks(
        model,
        tokenizer,
        arch=args.arch,
        tag_to_id=tag_to_id,
        benchmarks_path=args.benchmarks,
        split="test",
        max_samples=args.test_samples,
        batch_size=args.eval_batch_size,
        num_beams=4,
        max_new_tokens=max_gen_toks,
        max_src_len=args.max_src_len,
        out_path=args.output_dir / f"{args.arch}_test_beam4.json",
        model_name=args.model,
    )
    print(f"[seq2seq:{args.arch}] ALL DONE in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
