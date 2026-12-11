"""Moonshot #2: Source-Blind Semantic Diff-Guided Repair Bridge (Masked Human-Target SFT).

Trains a zero-synthetic-Nahuatl two-pass semantic repair model (`x -> y_1 -> x_hat_1 -> y_2`):
  1. Generates diverse forward drafts `y_1` on 6,000 authentic `(ES/EN, real human NAH)` pairs:
       - 40% greedy draft from RL-4 Step 80
       - 35% noisier sampled draft (`T=0.95`) — exposes real morphological/lexical omission errors!
       - 25% authentic human target `h` as an already-correct draft — teaches safe KEEP / no-harm!
  2. Runs a **strictly source-blind frozen reconstructor** (`disable_4b_rslora`, sees ONLY `y_1`
     and language/variant tag!) to produce back-translation `x_hat_1`.
  3. Trains rsLoRA (`r=16, alpha=32`, `128` steps, `lr=1e-5`) on:
       - 75% Repair prompt `(Source x, Draft y_1, Back-translation x_hat_1) -> authentic human h`
         (ALL draft & back-translation tokens MASKED `-100`; 100% authentic human Nahuatl targets!)
       - 25% Direct translation replay (`x -> authentic human h`) to protect single-pass quality!
  4. Evaluates on full 7-split zero-leakage `->NAH` dev (`1,050` sents):
       - Single-pass `DIRECT` (pass 1)
       - Two-pass `SOURCE_BLIND_DIFF_REPAIR` (pass 2)
       - Exact edit diagnostics: `helpful_rate`, `harmful_rate`, `keep_rate`, `pair_oracle_gain`!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)


def build_repair_prompt(
    src: str, src_lang: str, variant: str, draft_nah: str, back_trans: str
) -> str:
    lang_name = "Spanish" if src_lang == "es" else "English"
    return (
        f"You are reviewing a Nahuatl ({variant}) translation of the {lang_name} source below.\n"
        f"Compare the source against the source-blind back-translation of the draft. "
        f"If the draft is already accurate and natural, output it unchanged; otherwise output "
        f"the corrected Nahuatl ({variant}) translation only.\n\n"
        f"Source ({lang_name}): {src}\n"
        f"Draft Nahuatl ({variant}): {draft_nah}\n"
        f"Back-translation ({lang_name}): {back_trans}"
    )


def batch_generate_texts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    do_sample: bool = False,
    temperature: float = 0.95,
    batch_size: int = 64,
    max_new_tokens: int = 128,
) -> list[str]:
    model.eval()
    _set_use_cache(model, True)
    pad_id = int(tokenizer.pad_token_id)
    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
    out_txts: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            id_lists = [_render_4b_prompt_ids(tokenizer, p)[:448] for p in chunk]
            max_p = max(len(x) for x in id_lists)
            in_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_p), dtype=torch.long)
            for i, seq in enumerate(id_lists):
                ln = len(seq)
                in_ids[i, max_p - ln :] = torch.tensor(seq, dtype=torch.long)
                mask[i, max_p - ln :] = 1
            gen_kwargs: dict[str, Any] = {
                "input_ids": in_ids.to("cuda"),
                "attention_mask": mask.to("cuda"),
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "eos_token_id": eos_ids,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95
            gen = model.generate(**gen_kwargs)
            dec = tokenizer.batch_decode(gen[:, max_p:], skip_special_tokens=True)
            out_txts.extend(clean_generation(d) for d in dec)
    return out_txts


def evaluate_repair_dev(
    model: Any,
    tokenizer: Any,
    benchmarks: dict[str, list[dict[str, str]]],
    *,
    max_samples: int = 150,
) -> dict[str, Any]:
    """Evaluate 1-pass DIRECT vs 2-pass SOURCE_BLIND_DIFF_REPAIR on all 7 `->NAH` dev splits."""
    import sacrebleu

    to_nah_keys = [
        key
        for key in sorted(benchmarks)
        if "_dev_" in key and "_to_" in key and not key.endswith(("_to_es", "_to_en"))
    ]
    d1_raw: list[float] = []
    d2_raw: list[float] = []
    d1_inali: list[float] = []
    d2_inali: list[float] = []
    per_split: dict[str, Any] = {}
    helpful = 0
    harmful = 0
    kept_n = 0
    total_n = 0
    oracle_gains: list[float] = []

    for key in to_nah_keys:
        rows = benchmarks[key][:max_samples]
        p1_prompts = [build_prompt(r) for r in rows]
        # Pass 1: direct greedy drafts
        drafts = batch_generate_texts(
            model, tokenizer, p1_prompts, do_sample=False, batch_size=64, max_new_tokens=160
        )
        # Source-blind back-translation using FROZEN base weights!
        bt_prompts = [
            build_prompt(
                {
                    "src": d,
                    "src_lang": "nah",
                    "tgt_lang": r.get("src_lang", "es"),
                    "variant": r.get("variant", "unknown"),
                }
            )
            for d, r in zip(drafts, rows, strict=True)
        ]
        with disable_4b_rslora(model):
            bts = batch_generate_texts(
                model, tokenizer, bt_prompts, do_sample=False, batch_size=64, max_new_tokens=160
            )
        # Pass 2: diff-guided repair
        rep_prompts = [
            build_repair_prompt(
                r["src"], r.get("src_lang", "es"), r.get("variant", "unknown"), d, bt
            )
            for r, d, bt in zip(rows, drafts, bts, strict=True)
        ]
        repaired = batch_generate_texts(
            model, tokenizer, rep_prompts, do_sample=False, batch_size=64, max_new_tokens=160
        )
        refs = [r["tgt"] for r in rows]
        sc1 = score_predictions(drafts, refs, is_nah_target=True)
        sc2 = score_predictions(repaired, refs, is_nah_target=True)
        d1_raw.append(float(sc1["chrfpp"]))
        d2_raw.append(float(sc2["chrfpp"]))
        d1_inali.append(float(sc1["chrfpp_inali"]))
        d2_inali.append(float(sc2["chrfpp_inali"]))
        per_split[key] = {"pass1": sc1, "pass2": sc2}

        for d, rep, ref in zip(drafts, repaired, refs, strict=True):
            total_n += 1
            if rep.strip() == d.strip():
                kept_n += 1
                oracle_gains.append(0.0)
                continue
            q1 = sacrebleu.sentence_chrf(d, [ref], word_order=2).score
            q2 = sacrebleu.sentence_chrf(rep, [ref], word_order=2).score
            if q2 > q1 + 0.5:
                helpful += 1
            elif q2 < q1 - 0.5:
                harmful += 1
            oracle_gains.append(max(0.0, q2 - q1))

    return {
        "pass1_to_nah": round(sum(d1_raw) / max(1, len(d1_raw)), 2),
        "pass2_to_nah": round(sum(d2_raw) / max(1, len(d2_raw)), 2),
        "pass1_inali": round(sum(d1_inali) / max(1, len(d1_inali)), 2),
        "pass2_inali": round(sum(d2_inali) / max(1, len(d2_inali)), 2),
        "helpful_rate": round(helpful / max(1, total_n), 4),
        "harmful_rate": round(harmful / max(1, total_n), 4),
        "keep_rate": round(kept_n / max(1, total_n), 4),
        "pair_oracle_gain": round(sum(oracle_gains) / max(1, len(oracle_gains)), 3),
        "splits": per_split,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Moonshot #2: Source-Blind Diff-Guided Repair Bridge (Masked Human-Target SFT)"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--triples-parquet", type=Path, default=None)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-examples", type=int, default=6000)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=8201)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    raw_items: list[dict[str, str]] = []
    seen_nah: set[str] = set()
    piv_df = pl.read_parquet(args.pivot_parquet)
    for row in piv_df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 10 or len(nah) < 10 or len(es) > 240 or len(nah) > 240:
            continue
        kn = dedup_key(nah)
        ke = dedup_key(es)
        if kn in banned or ke in banned or kn in seen_nah:
            continue
        seen_nah.add(kn)
        raw_items.append({"src": es, "tgt": nah, "src_lang": "es", "variant": var})

    if args.triples_parquet is not None and args.triples_parquet.exists():
        tr_df = pl.read_parquet(args.triples_parquet)
        en_items: list[dict[str, str]] = []
        for row in tr_df.iter_rows(named=True):
            en = str(row.get("en_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            var = str(row.get("variant") or "unknown").strip().lower()
            if len(en) < 10 or len(nah) < 10 or len(en) > 240 or len(nah) > 240:
                continue
            if dedup_key(nah) in banned or dedup_key(en) in banned:
                continue
            en_items.append({"src": en, "tgt": nah, "src_lang": "en", "variant": var})
        rng_en = random.Random(args.seed + 3)
        rng_en.shuffle(en_items)
        raw_items.extend(en_items[:2500])

    rng = random.Random(args.seed)
    rng.shuffle(raw_items)
    pool = raw_items[: args.num_examples]
    print(
        f"[repair] Building draft + source-blind BT corpus for {len(pool):,} authentic pairs...",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=True)

    # Split pool: 40% greedy draft, 35% sampled draft, 25% authentic human draft (KEEP!)
    n_greedy = int(len(pool) * 0.40)
    n_samp = int(len(pool) * 0.35)
    g_items = pool[:n_greedy]
    s_items = pool[n_greedy : n_greedy + n_samp]
    k_items = pool[n_greedy + n_samp :]

    g_prompts = [
        build_prompt(
            {"src": r["src"], "src_lang": r["src_lang"], "tgt_lang": "nah", "variant": r["variant"]}
        )
        for r in g_items
    ]
    s_prompts = [
        build_prompt(
            {"src": r["src"], "src_lang": r["src_lang"], "tgt_lang": "nah", "variant": r["variant"]}
        )
        for r in s_items
    ]
    g_drafts = batch_generate_texts(
        model, tokenizer, g_prompts, do_sample=False, batch_size=96, max_new_tokens=112
    )
    s_drafts = batch_generate_texts(
        model,
        tokenizer,
        s_prompts,
        do_sample=True,
        temperature=0.95,
        batch_size=96,
        max_new_tokens=112,
    )
    all_drafts = g_drafts + s_drafts + [r["tgt"] for r in k_items]
    all_items = g_items + s_items + k_items

    bt_prompts = [
        build_prompt(
            {"src": d, "src_lang": "nah", "tgt_lang": r["src_lang"], "variant": r["variant"]}
        )
        for d, r in zip(all_drafts, all_items, strict=True)
    ]
    all_bts = batch_generate_texts(
        model, tokenizer, bt_prompts, do_sample=False, batch_size=96, max_new_tokens=112
    )
    print(
        f"[repair] Built {len(all_items):,} repair pairs in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Tokenize 75% repair + 25% direct replay (100% authentic human targets ONLY!)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    tok_examples: list[tuple[list[int], int]] = []
    for idx, (r, d, bt) in enumerate(zip(all_items, all_drafts, all_bts, strict=True)):
        rep_p = build_repair_prompt(r["src"], r["src_lang"], r["variant"], d, bt)
        pids = _render_4b_prompt_ids(tokenizer, rep_p)[:448]
        rids = [int(x) for x in tokenizer(r["tgt"], add_special_tokens=False)["input_ids"]][:120]
        rids.append(eos_id)
        tok_examples.append((pids + rids, len(pids)))
        if idx % 3 == 0:
            dir_p = build_prompt(
                {
                    "src": r["src"],
                    "src_lang": r["src_lang"],
                    "tgt_lang": "nah",
                    "variant": r["variant"],
                }
            )
            dpids = _render_4b_prompt_ids(tokenizer, dir_p)[:340]
            tok_examples.append((dpids + rids, len(dpids)))

    rng.shuffle(tok_examples)
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(
        f"[repair] rsLoRA={stats} | training {args.steps} steps on {len(tok_examples):,} seqs",
        flush=True,
    )

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )

    cur = 0
    best_p2 = -1.0
    history: list[dict[str, Any]] = []
    for step in range(1, args.steps + 1):
        st0 = time.time()
        model.train()
        _set_use_cache(model, False)
        lr_mult = lr_schedule_multiplier(
            step - 1, args.steps, schedule="cosine", warmup_frac=0.08, min_ratio=0.10
        )
        opt.set_lr_multiplier(lr_mult)
        opt.zero_grad()
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            ch = [tok_examples[(cur + j) % len(tok_examples)] for j in range(args.batch_size)]
            cur += args.batch_size
            max_l = max(len(c[0]) for c in ch)
            mb_ids = torch.full((len(ch), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(ch), max_l - 1), dtype=torch.float32)
            for i, (seq, plen) in enumerate(ch):
                mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
            mb_mask_g = mb_mask.to("cuda")
            lp = compute_4b_chunked_token_logprobs(
                model, mb_ids.to("cuda"), token_mask=mb_mask_g, need_grad=True
            )
            nll = -(lp * mb_mask_g).sum() / mb_mask_g.sum().clamp_min(1.0)
            (nll / float(args.grad_accum)).backward()
            loss_acc += float(nll.detach().item()) / float(args.grad_accum)
        gn = float(opt.step(max_grad_norm=1.0))

        if step % 16 == 0 or step == 1 or step == args.steps:
            print(
                f"[repair] step {step:3d}/{args.steps} | loss={loss_acc:.4f} "
                f"gn={gn:.3f} ({time.time() - st0:.1f}s/step)",
                flush=True,
            )

        if step % 64 == 0 or step == args.steps:
            ev = evaluate_repair_dev(model, tokenizer, benchmarks, max_samples=args.dev_samples)
            delta = float(ev["pass2_to_nah"]) - float(ev["pass1_to_nah"])
            print(
                f"[repair EVAL step {step}] P1={ev['pass1_to_nah']} -> P2={ev['pass2_to_nah']} "
                f"({delta:+.2f}) | INALI {ev['pass1_inali']}->{ev['pass2_inali']} | "
                f"help={ev['helpful_rate']:.1%} harm={ev['harmful_rate']:.1%} "
                f"keep={ev['keep_rate']:.1%} pairOracle={ev['pair_oracle_gain']:+.3f}",
                flush=True,
            )
            history.append({"step": step, **ev})
            if float(ev["pass2_to_nah"]) > best_p2:
                best_p2 = float(ev["pass2_to_nah"])
                _save_adapter_state(
                    model, args.output_dir / "best_repair_adapter", {"step": step, "p2": best_p2}
                )
                _export_merged_copy(
                    model, tokenizer, args.model, args.output_dir / "best_repair_merged"
                )

    out_json = args.output_dir / "diff_repair_results.json"
    out_json.write_text(
        json.dumps(
            {"model": args.model, "history": history, "elapsed_sec": round(time.time() - t0, 1)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[repair] DONE in {(time.time() - t0) / 60:.1f}m | best_p2={best_p2}", flush=True)


if __name__ == "__main__":
    main()
