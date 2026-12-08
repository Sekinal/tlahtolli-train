"""Steel-manned ByT5-Large & NLLB-200-3.3B baselines on exact Mix v3 zero-leakage MT data.

Maximally optimized WMT/AmericasNLP seq2seq training recipe on 1× B300 (288 GB HBM3e):
  - **FP32 master weights + BF16 `torch.amp.autocast`:** Zero BF16 AdamW update underflow while
    running full Blackwell BF16 Tensor Cores (ByT5-Large uses ~20 GB, NLLB-3.3B uses ~55 GB).
  - **Length-bucketed microbatches:** Mega-batch length sorting + microbatch shuffling cuts padding
    waste ~2.5× without hurting SGD stochasticity.
  - **Two-phase curriculum (matching Qwen4's secular anneal):**
      Phase 1 (~75% steps): Full zero-leakage parallel pool (gold + silver + EN↔NAH pivot + tail).
      Phase 2 (~25% steps): Pure living secular gold + EN↔NAH pivot + tail (zero Bible bleed!).
  - **Exact NLLB-200 variant tokens:** Per-variant `nah_{v}_Latn` tags initialized from the mean of
    `spa_Latn` + `quy_Latn` (Indigenous Americas transfer) with `forced_bos_token_id` decoding.
  - **Mid-training dev tracking + best-checkpoint restore:** Evaluates dev periodically and restores
    the highest-dev checkpoint before final full `2,100` `dev` (greedy + beam=5) and untouched
    `3,600` `Meta BOUQuET test` (beam=5) evaluation.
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
_GOLD_SECULAR_TASKS = frozenset(
    {
        "mt_gold_from_nah",
        "mt_gold_to_nah",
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
    is_living_gold: bool


def _norm_variant(v: str) -> str:
    vv = (v or "").strip().lower()
    return vv if vv in _NAH_VARIANTS else "nah"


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
    seed: int = 3407,
) -> tuple[list[MTPair], list[MTPair]]:
    """Return `(all_zero_leakage_pairs, pure_living_secular_gold_pairs)`."""
    eval_keys = load_eval_keys(benchmarks_path)
    raw_rows = pq.read_table(sft_parquet).to_pylist()
    if extra_parquet is not None and extra_parquet.exists():
        raw_rows.extend(pq.read_table(extra_parquet).to_pylist())

    all_pairs: list[MTPair] = []
    skipped_leak = 0
    for r in raw_rows:
        task = str(r.get("task") or "")
        if task not in _MT_TASKS:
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
        src_name = str(r.get("source") or "").lower()
        is_bible = any(tok in src_name for tok in ("bible", "ebible", "scripture"))
        is_living_gold = (task in _GOLD_SECULAR_TASKS) and (not is_bible)
        all_pairs.append(
            MTPair(
                src=src_txt,
                tgt=a_txt,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                variant=_norm_variant(str(r.get("variant") or "nah")),
                is_living_gold=is_living_gold,
            )
        )

    rng = random.Random(seed)
    rng.shuffle(all_pairs)
    secular_gold = [p for p in all_pairs if p.is_living_gold]
    print(
        f"[seq2seq] Loaded {len(all_pairs):,} zero-leakage MT pairs "
        f"({len(secular_gold):,} living secular gold, excluded {skipped_leak:,} eval overlaps).",
        flush=True,
    )
    return all_pairs, secular_gold


def build_length_bucketed_microbatches(
    pairs: list[MTPair],
    microbatch_size: int,
    rng: random.Random,
    *,
    mega_mult: int = 32,
) -> list[list[MTPair]]:
    """Build length-tight microbatches via mega-batch sorting, then shuffle microbatch order."""
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    mega_size = microbatch_size * mega_mult
    batches: list[list[MTPair]] = []
    for start in range(0, len(shuffled), mega_size):
        mega = shuffled[start : start + mega_size]
        mega.sort(key=lambda p: len(p.src) + len(p.tgt))
        for j in range(0, len(mega), microbatch_size):
            chunk = mega[j : j + microbatch_size]
            if len(chunk) == microbatch_size:
                batches.append(chunk)
    rng.shuffle(batches)
    return batches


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
    return f"nah_{_norm_variant(variant)}_Latn"


def _setup_nllb_tokenizer_and_model(
    model_name: str, device: str
) -> tuple[Any, Any, dict[str, int]]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # FP32 master weights on B300 (~13 GB weights, ~53 GB w/ AdamW) + BF16 autocast!
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.float32)

    new_tags = [f"nah_{v}_Latn" for v in _NAH_VARIANTS]
    vocab = tokenizer.get_vocab()
    to_add = [t for t in new_tags if t not in vocab]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        model.resize_token_embeddings(len(tokenizer))
        spa_id = int(tokenizer.convert_tokens_to_ids("spa_Latn"))
        quy_id = int(tokenizer.convert_tokens_to_ids("quy_Latn")) if "quy_Latn" in vocab else spa_id
        emb = model.get_input_embeddings().weight
        out_emb = model.get_output_embeddings().weight
        with torch.no_grad():
            init_vec = 0.5 * (emb[spa_id] + emb[quy_id])
            out_init = (
                0.5 * (out_emb[spa_id] + out_emb[quy_id])
                if out_emb is not None and out_emb.data_ptr() != emb.data_ptr()
                else None
            )
            for t in to_add:
                tid = int(tokenizer.convert_tokens_to_ids(t))
                emb[tid].copy_(init_vec)
                if out_init is not None and out_emb is not None:
                    out_emb[tid].copy_(out_init)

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
    out_path: Path | None,
    model_name: str,
    verbose: bool = True,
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

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
                    is_living_gold=True,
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
                        length_penalty=1.0,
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
                        length_penalty=1.0,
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
            if verbose:
                print(
                    f"  [{arch}:{split}:b{num_beams}] {k:34s} | ChrF={chrf_wo0:5.2f} "
                    f"| chrF++={chrf_raw:5.2f} | INALI={chrf_inali:5.2f} | BLEU={bleu_raw:5.2f}",
                    flush=True,
                )

    to_nah = [v for v in results.values() if v["tgt_lang"] == "nah"]
    from_nah = [v for v in results.values() if v["tgt_lang"] != "nah"]
    amnlp = results.get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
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
        "americasnlp_es_to_nah_chrf": amnlp,
        "benchmarks": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[seq2seq-eval] {arch.upper()} {split.upper()} (beam={num_beams}, n={max_samples}) "
        f"in {summary['elapsed_sec']}s | ALL={summary['mean_chrfpp_all']} | "
        f"->NAH={summary['mean_chrfpp_to_nah']} (INALI={summary['mean_chrfpp_to_nah_inali']}) | "
        f"NAH->={summary['mean_chrfpp_from_nah']} | AMNLP={amnlp}",
        flush=True,
    )
    model.train()
    return summary


def main() -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Steel-manned ByT5 / NLLB-200 MT baselines.")
    parser.add_argument("--arch", choices=["byt5", "nllb"], required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, default=None)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--anneal-frac", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--microbatch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-src-len", type=int, default=384)
    parser.add_argument("--max-tgt-len", type=int, default=384)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-every-steps", type=int, default=1200)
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
    all_pairs, secular_gold = load_zero_leakage_mt_pairs(
        args.sft_parquet, args.extra_sft_parquet, args.benchmarks, seed=args.seed
    )

    tag_to_id: dict[str, int] = {}
    if args.arch == "byt5":
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        # FP32 master weights + BF16 autocast eliminates BF16 AdamW update underflow!
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float32).to(
            "cuda"
        )
    else:
        model, tokenizer, tag_to_id = _setup_nllb_tokenizer_and_model(args.model, "cuda")

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[seq2seq] Loaded {args.model} ({n_params / 1e9:.2f}B FP32 master + BF16 autocast) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    grad_accum = max(1, args.batch_size // args.microbatch_size)
    steps_per_epoch = max(1, len(all_pairs) // args.batch_size)
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    warmup_steps = max(20, int(0.06 * total_steps))
    anneal_start_step = int(total_steps * (1.0 - args.anneal_frac))

    betas = (0.9, 0.999) if args.arch == "byt5" else (0.9, 0.98)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=betas,
        eps=1e-6,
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
    phase = 1
    mb_queue = build_length_bucketed_microbatches(all_pairs, args.microbatch_size, rng)
    q_idx = 0
    loss_ema = 0.0
    best_dev_score = -1.0
    best_ckpt = args.output_dir / "best_dev_model"
    max_gen_toks = 384 if args.arch == "byt5" else 160
    t_train = time.time()

    for step in range(1, total_steps + 1):
        if phase == 1 and step >= anneal_start_step and secular_gold:
            phase = 2
            mb_queue = build_length_bucketed_microbatches(secular_gold, args.microbatch_size, rng)
            q_idx = 0
            print(
                f"[seq2seq:{args.arch}] === Phase 2 Secular Anneal step {step}/{total_steps} "
                f"({len(secular_gold):,} pure living gold pairs) ===",
                flush=True,
            )

        mult = _lr_mult(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * mult
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(grad_accum):
            if q_idx >= len(mb_queue):
                pool_src = secular_gold if phase == 2 else all_pairs
                mb_queue = build_length_bucketed_microbatches(pool_src, args.microbatch_size, rng)
                q_idx = 0
            mb = mb_queue[q_idx]
            q_idx += 1

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        lbl_gpu.reshape(-1),
                        ignore_index=-100,
                        label_smoothing=args.label_smoothing,
                    )
                else:
                    loss = out.loss.float()

            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        loss_ema = step_loss if step == 1 else (0.92 * loss_ema + 0.08 * step_loss)

        if step % 100 == 0 or step == 1 or step == total_steps:
            elapsed = time.time() - t_train
            rate = (step * args.batch_size) / max(1e-6, elapsed)
            print(
                f"[seq2seq:{args.arch}:P{phase}] step {step:4d}/{total_steps} | "
                f"loss={loss_ema:.4f} gnorm={gnorm:.3f} lr={args.lr * mult:.2e} "
                f"rate={rate:.1f} pairs/s elapsed={elapsed / 60.0:.1f}m",
                flush=True,
            )

        if (
            args.eval_every_steps > 0
            and (step % args.eval_every_steps == 0 or step == total_steps)
        ):
            mid = _evaluate_benchmarks(
                model,
                tokenizer,
                arch=args.arch,
                tag_to_id=tag_to_id,
                benchmarks_path=args.benchmarks,
                split="dev",
                max_samples=60,
                batch_size=args.eval_batch_size,
                num_beams=1,
                max_new_tokens=max_gen_toks,
                max_src_len=args.max_src_len,
                out_path=None,
                model_name=args.model,
                verbose=False,
            )
            cur_sc = float(mid["mean_chrfpp_all"])
            if cur_sc > best_dev_score:
                best_dev_score = cur_sc
                model.save_pretrained(best_ckpt, safe_serialization=True)
                tokenizer.save_pretrained(best_ckpt)
                print(
                    f"[seq2seq:{args.arch}] NEW BEST mid-dev ({cur_sc}) -> {best_ckpt}",
                    flush=True,
                )

    # Restore best dev checkpoint for final full zero-leakage DEV + untouched TEST evaluation!
    if best_ckpt.exists():
        print(
            f"[seq2seq:{args.arch}] Restoring best checkpoint ({best_dev_score}) from {best_ckpt}",
            flush=True,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(best_ckpt, torch_dtype=torch.bfloat16).to(
            "cuda"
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
        num_beams=5,
        max_new_tokens=max_gen_toks,
        max_src_len=args.max_src_len,
        out_path=args.output_dir / f"{args.arch}_dev_beam5.json",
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
        num_beams=5,
        max_new_tokens=max_gen_toks,
        max_src_len=args.max_src_len,
        out_path=args.output_dir / f"{args.arch}_test_beam5.json",
        model_name=args.model,
    )
    print(f"[seq2seq:{args.arch}] ALL DONE in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
