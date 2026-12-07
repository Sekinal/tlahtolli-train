"""Frontier SFT Data Curation + Stage-1 CPT Perplexity Superfiltering (Mix v2.5 SFT).

Fixes every structural issue discovered in Mix v2 SFT auditing:
  1. Drops broken mid-word `mono_continuation` turns.
  2. Scrubs trailing footnote/bracket artifacts (`[`, `[1]`, stray markup) and bad length ratios.
  3. Caps Classical `nci` to <=10% while gently balancing sparse living variants (`azz`, `nlv`,
     `nhw`, `ngu`, `nch`, `ppl`, `nhe`).
  4. Merges lossless ES->EN pivoted human-NAH turns (`~40k` bidirectional EN<->NAH).
  5. Runs GLM-5 / ACL 2024 Superfiltering with our Stage-1 CPT model to drop the worst ~6%
     highest-perplexity misaligned/corrupted MT rows per task, and writes both:
       - `stage2_sft_v3_curated.parquet` (broad ultra-clean multi-task SFT)
       - `stage2_sft_v3_polish.parquet` (Phase-2B gold living-variant MT + EN<->NAH polish)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

_TRAILING_BRACKET_RE = re.compile(r"\s*(?:\[\d*\]?|\[)\s*$")
_WS_RE = re.compile(r"\s+")

_LIVING_BOOST_VARIANTS = frozenset({"azz", "nlv", "nhw", "ngu", "nch", "ppl", "ncl", "nhg", "nhx"})


def clean_turn_text(text: str) -> str:
    txt = _TRAILING_BRACKET_RE.sub("", text.strip())
    txt = _WS_RE.sub(" ", txt).strip()
    return txt


def is_clean_mt_pair(user_txt: str, asst_txt: str, task: str) -> bool:
    if len(asst_txt) < 2 or len(user_txt) < 6:
        return False
    # Drop obvious unclosed bracket / HTML / template junk
    if asst_txt.endswith("[") or "<html" in asst_txt.lower() or "http://" in asst_txt.lower():
        return False
    if task.startswith("mt_") or task in ("tail_variant_mt", "pivot_en_nah"):
        # Extract source sentence (usually after last newline in prompt)
        src = user_txt.split("\n")[-1].strip()
        sw = max(1, len(src.split()))
        tw = max(1, len(asst_txt.split()))
        ratio = tw / sw
        if sw >= 4 and (ratio < 0.22 or ratio > 4.5):
            return False
    return True


@torch.inference_mode()
def score_assistant_nll(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 64,
    max_length: int = 512,
) -> list[float]:
    """Compute exact per-example assistant-token NLL using our Stage-1 CPT model."""
    model.eval()
    sample = tokenizer.apply_chat_template(
        rows[0]["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    resp_marker = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if "<|im_start|>assistant\n<think>\n\n</think>\n\n" in sample
        else "<|im_start|>assistant\n"
    )
    resp_ids = tokenizer.encode(resp_marker, add_special_tokens=False)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    # Pre-render and tokenize all rows cleanly
    rendered = [
        tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        for r in rows
    ]
    scores = [0.0] * len(rows)
    t0 = time.time()

    for start in range(0, len(rendered), batch_size):
        batch_txt = rendered[start : start + batch_size]
        enc = tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to("cuda", non_blocking=True)
        attn_mask = enc["attention_mask"].to("cuda", non_blocking=True)

        # Build per-row assistant-only labels
        ids_cpu = enc["input_ids"].tolist()
        mask_cpu = enc["attention_mask"].tolist()
        lbl_list = []
        rlen = len(resp_ids)
        for seq, m in zip(ids_cpu, mask_cpu, strict=True):
            lbl = [-100] * len(seq)
            # Find response marker
            found = -1
            for j in range(len(seq) - rlen + 1):
                if seq[j : j + rlen] == resp_ids:
                    found = j + rlen
                    break
            if found >= 0:
                for j in range(found, len(seq)):
                    if m[j] == 1:
                        lbl[j] = seq[j]
            lbl_list.append(lbl)

        labels = torch.tensor(lbl_list, dtype=torch.long, device="cuda")
        out = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        hidden = out[0]

        # Vectorized active-token scoring across the whole batch (10x faster than per-row loop!)
        shift_h = hidden[:, :-1, :]
        shift_y = labels[:, 1:]
        valid_mask = shift_y != -100
        row_idx, col_idx = torch.nonzero(valid_mask, as_tuple=True)
        if row_idx.numel() > 0:
            active_h = shift_h[row_idx, col_idx]
            active_y = shift_y[row_idx, col_idx]
            # Chunked lm_head projection to keep VRAM tiny even at 248k vocab
            nll_chunks = []
            for cs in range(0, active_y.numel(), 2048):
                ce = min(cs + 2048, active_y.numel())
                lg = torch.nn.functional.linear(active_h[cs:ce], model.lm_head.weight).float()
                nll_chunks.append(
                    torch.nn.functional.cross_entropy(lg, active_y[cs:ce], reduction="none")
                )
            tok_nll = torch.cat(nll_chunks, dim=0)
            bsz = hidden.size(0)
            row_sum = torch.zeros(bsz, device="cuda", dtype=torch.float32)
            row_cnt = torch.zeros(bsz, device="cuda", dtype=torch.float32)
            row_sum.index_add_(0, row_idx, tok_nll)
            row_cnt.index_add_(0, row_idx, torch.ones_like(tok_nll))
            row_mean = torch.where(row_cnt > 0, row_sum / row_cnt.clamp(min=1.0), 99.0)
            for bi, val in enumerate(row_mean.cpu().tolist()):
                scores[start + bi] = float(val)
        else:
            for bi in range(hidden.size(0)):
                scores[start + bi] = 99.0

        done = min(start + batch_size, len(rendered))
        if done % (batch_size * 50) == 0 or done == len(rendered):
            print(
                f"[superfilter] Scored {done:,}/{len(rendered):,} turns ({time.time() - t0:.1f}s)",
                flush=True,
            )

    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier SFT Curation + CPT Superfiltering")
    parser.add_argument("--cpt-model", type=str, required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--pivot-parquet", type=Path, default=None)
    parser.add_argument("--output-curated", type=Path, required=True)
    parser.add_argument("--output-polish", type=Path, required=True)
    parser.add_argument("--drop-worst-frac", type=float, default=0.06)
    parser.add_argument("--max-nci-frac", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-scoring", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    df = pl.read_parquet(str(args.sft_parquet))
    rows: list[dict[str, Any]] = []
    dropped_mono = 0
    dropped_dirty = 0

    for r in df.iter_rows(named=True):
        task = str(r.get("task", "mt"))
        if task == "mono_continuation":
            dropped_mono += 1
            continue
        msgs = r["messages"]
        if not msgs or len(msgs) < 2:
            continue
        u = clean_turn_text(str(msgs[0]["content"]))
        a = clean_turn_text(str(msgs[1]["content"]))
        if not is_clean_mt_pair(u, a, task):
            dropped_dirty += 1
            continue
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ],
                "task": task,
                "variant": str(r.get("variant", "unknown")),
                "words": len(a.split()),
            }
        )

    n_piv = 0
    if args.pivot_parquet is not None and args.pivot_parquet.exists():
        pdf = pl.read_parquet(str(args.pivot_parquet))
        for r in pdf.iter_rows(named=True):
            msgs = r["messages"]
            if not msgs or len(msgs) < 2:
                continue
            u = clean_turn_text(str(msgs[0]["content"]))
            a = clean_turn_text(str(msgs[1]["content"]))
            if not is_clean_mt_pair(u, a, "pivot_en_nah"):
                dropped_dirty += 1
                continue
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                    "task": "pivot_en_nah",
                    "variant": str(r.get("variant", "nah")),
                    "words": len(a.split()),
                }
            )
            n_piv += 1

    print(
        f"[superfilter] Pre-filter pool: {len(rows):,} turns (pivot={n_piv:,}, "
        f"dropped_mono={dropped_mono:,}, dropped_dirty={dropped_dirty:,})",
        flush=True,
    )

    # Cap Classical `nci` to <= max_nci_frac BEFORE scoring to save compute
    nci_rows = [r for r in rows if r["variant"] == "nci"]
    non_nci = [r for r in rows if r["variant"] != "nci"]
    max_nci = int(len(non_nci) * (args.max_nci_frac / max(1e-6, 1.0 - args.max_nci_frac)))
    rng.shuffle(nci_rows)
    if len(nci_rows) > max_nci:
        print(f"[superfilter] Capping Classical nci: {len(nci_rows):,} -> {max_nci:,}", flush=True)
        nci_rows = nci_rows[:max_nci]
    pool = non_nci + nci_rows
    rng.shuffle(pool)

    # Score with Stage-1 CPT model to strip highest-perplexity misaligned/corrupted rows
    if not args.skip_scoring and args.drop_worst_frac > 0:
        print(f"[superfilter] Loading CPT scorer {args.cpt_model}...", flush=True)
        tok = AutoTokenizer.from_pretrained(args.cpt_model)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.cpt_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
        )
        nlls = score_assistant_nll(model, tok, pool, batch_size=args.batch_size)
        for r, s in zip(pool, nlls, strict=True):
            r["cpt_nll"] = round(float(s), 4)

        # Drop top drop_worst_frac highest-NLL outliers WITHIN each task bucket
        by_task: dict[str, list[dict[str, Any]]] = {}
        for r in pool:
            by_task.setdefault(r["task"], []).append(r)

        curated: list[dict[str, Any]] = []
        stats: dict[str, dict[str, Any]] = {}
        for t, grp in sorted(by_task.items()):
            vals = np.array([x["cpt_nll"] for x in grp], dtype=np.float64)
            cutoff = float(np.quantile(vals, 1.0 - args.drop_worst_frac))
            kept = [x for x in grp if x["cpt_nll"] <= cutoff]
            curated.extend(kept)
            stats[t] = {
                "before": len(grp),
                "after": len(kept),
                "median_nll": round(float(np.median(vals)), 3),
                "p94_cutoff": round(cutoff, 3),
            }
        print(f"[superfilter] Per-task cutoffs: {json.dumps(stats, indent=2)}", flush=True)
        del model
        torch.cuda.empty_cache()
    else:
        for r in pool:
            r["cpt_nll"] = 0.0
        curated = pool

    # Gently boost sparse living variants (azz, nlv, nhw, ngu, ppl, etc.) in curated SFT
    boosted: list[dict[str, Any]] = list(curated)
    n_boost = 0
    for r in curated:
        if r["variant"] in _LIVING_BOOST_VARIANTS and r["task"] in (
            "mt_gold_to_nah",
            "mt_gold_from_nah",
            "pivot_en_nah",
        ):
            boosted.append(r)
            n_boost += 1
    rng.shuffle(boosted)

    # Build Phase-2B Ultra-Clean Living-Variant MT Polish set (zero silver, zero nci dominance)
    polish = [
        r
        for r in curated
        if r["variant"] != "nci"
        and r["task"] in ("mt_gold_to_nah", "mt_gold_from_nah", "pivot_en_nah", "tail_variant_mt")
    ]
    rng.shuffle(polish)

    args.output_curated.parent.mkdir(parents=True, exist_ok=True)
    args.output_polish.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(boosted).write_parquet(str(args.output_curated))
    pl.DataFrame(polish).write_parquet(str(args.output_polish))
    print(
        f"[superfilter] DONE in {time.time() - t0:.1f}s | curated={len(boosted):,} "
        f"(+{n_boost:,} living boosts) -> {args.output_curated} | "
        f"polish={len(polish):,} -> {args.output_polish}",
        flush=True,
    )


if __name__ == "__main__":
    main()
