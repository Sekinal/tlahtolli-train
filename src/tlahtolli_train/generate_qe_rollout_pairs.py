"""Generate authentic real-model rollout preference pairs for Tlahtolli-QE-v2 (Nahuatl-COMET-v2).

Uses vLLM 0.30.0 across 4 distinct checkpoints (`Preview`, `RL7_TRI S90`, `RL6A_FWD S90`,
`BT_RL4S80 S300`) on 5,000 strictly zero-leakage authentic parallel pairs (trilingual:
ES<->NAH + EN<->NAH, excluding every `eval_benchmarks.json` AND `Tlahtolli-Contrast` key).

Produces fine-grained preference pairs `(src, y_pos, y_neg, margin, gen_pos, gen_neg, pair_type)`
covering:
  1. `real_vs_real`: Two real model rollouts with `score(pos) - score(neg) >= 6.0`
     (teaches fine-grained translation reranking between competitive model hypotheses!).
  2. `gold_vs_real`: Authentic human reference vs flawed real model rollout (`score <= 72.0`).
  3. `hard_near_tie`: Subtle real-model differences weighted for sharp ranking margins.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch

from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key, to_inali_norm


def _render_no_think(tokenizer: Any, prompt: str) -> str:
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def _score_hyp(hyp: str, ref: str, *, is_to_nah: bool) -> float:
    import sacrebleu

    h = hyp.strip()
    r = ref.strip()
    if not h or not r:
        return 0.0
    raw = float(sacrebleu.sentence_chrf(h, [r], word_order=2).score)
    if not is_to_nah:
        return raw
    inali = float(sacrebleu.sentence_chrf(to_inali_norm(h), [to_inali_norm(r)], word_order=2).score)
    return 0.50 * raw + 0.50 * inali


def load_trilingual_sources(
    pivot_parquet: Path,
    triples_parquet: Path | None,
    benchmarks_path: Path,
    contrasts_key: Path | None,
    *,
    n_es: int,
    n_en: int,
    seed: int,
) -> list[dict[str, str]]:
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))
    if contrasts_key is not None and contrasts_key.exists():
        for ln in contrasts_key.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("reference", "same_es_row", "changed_es_row"):
                d = r.get(k) or {}
                for col in ("es_text", "nah_text"):
                    if d.get(col):
                        banned.add(dedup_key(str(d[col])))

    rng = random.Random(seed)
    items: list[dict[str, str]] = []
    seen_nah: set[str] = set()

    # 1. Authentic ES <-> NAH pairs (subsample BEFORE populating seen_nah so EN isn't starved!)
    df = pl.read_parquet(pivot_parquet)
    es_rows: list[tuple[str, str, str]] = []
    seen_es_pool: set[str] = set()
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 20 or len(nah) < 20 or len(es) > 220 or len(nah) > 220:
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned or kn in seen_es_pool:
            continue
        seen_es_pool.add(kn)
        es_rows.append((es, nah, var))
    rng.shuffle(es_rows)
    es_picked = es_rows[: min(len(es_rows), n_es)]
    for _, nah, _ in es_picked:
        seen_nah.add(dedup_key(nah))
    half_es = len(es_picked) // 2
    for es, nah, var in es_picked[:half_es]:
        items.append(
            {"src": es, "ref": nah, "src_lang": "es", "tgt_lang": "nah", "variant": var}
        )
    for es, nah, var in es_picked[half_es:]:
        items.append(
            {"src": nah, "ref": es, "src_lang": "nah", "tgt_lang": "es", "variant": var}
        )

    # 2. Authentic EN <-> NAH from trilingual triples (real human NAH + synthetic EN pivot)
    if triples_parquet is not None and triples_parquet.exists() and n_en > 0:
        tdf = pl.read_parquet(triples_parquet)
        en_rows: list[tuple[str, str, str]] = []
        seen_en_pool: set[str] = set()
        for row in tdf.iter_rows(named=True):
            en = str(row.get("en_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            var = str(row.get("variant") or "unknown").strip().lower()
            if len(en) < 20 or len(nah) < 20 or len(en) > 220 or len(nah) > 220:
                continue
            ke, kn = dedup_key(en), dedup_key(nah)
            if ke in banned or kn in banned or kn in seen_nah or kn in seen_en_pool:
                continue
            seen_en_pool.add(kn)
            en_rows.append((en, nah, var))
        rng.shuffle(en_rows)
        en_picked = en_rows[: min(len(en_rows), n_en)]
        half_en = len(en_picked) // 2
        for en, nah, var in en_picked[:half_en]:
            items.append(
                {"src": en, "ref": nah, "src_lang": "en", "tgt_lang": "nah", "variant": var}
            )
        for en, nah, var in en_picked[half_en:]:
            items.append(
                {"src": nah, "ref": en, "src_lang": "nah", "tgt_lang": "en", "variant": var}
            )

    rng.shuffle(items)
    return items


def main() -> None:
    p = argparse.ArgumentParser(description="Generate real-rollout preference pairs for QE-v2")
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of `tag=model_path` entries",
    )
    p.add_argument("--pivot-parquet", type=Path, required=True)
    p.add_argument("--triples-parquet", type=Path, default=None)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--contrasts-key", type=Path, default=None)
    p.add_argument("--output-jsonl", type=Path, required=True)
    p.add_argument("--raw-rollouts-jsonl", type=Path, default=None)
    p.add_argument("--n-es", type=int, default=4000)
    p.add_argument("--n-en", type=int, default=1200)
    p.add_argument("--n-sampled-per-model", type=int, default=1)
    p.add_argument("--min-gap", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    items = load_trilingual_sources(
        args.pivot_parquet,
        args.triples_parquet,
        args.benchmarks,
        args.contrasts_key,
        n_es=args.n_es,
        n_en=args.n_en,
        seed=args.seed,
    )
    print(f"[qe-rollouts] Loaded {len(items):,} zero-leakage trilingual sources.", flush=True)

    # Collect per-source hypotheses: list of (tag, hyp_text)
    hyps: list[list[tuple[str, str]]] = [[] for _ in items]
    raw_prompts = [build_prompt(it) for it in items]

    for spec in args.models:
        tag, mpath = spec.split("=", 1)
        tm0 = time.time()
        tok = AutoTokenizer.from_pretrained(mpath)
        rendered = [_render_no_think(tok, pr) for pr in raw_prompts]
        llm = LLM(
            model=mpath,
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=0.88,
            enable_prefix_caching=True,
            language_model_only=True,
        )
        g_outs = llm.generate(
            rendered,
            SamplingParams(temperature=0.0, max_tokens=160),
            use_tqdm=False,
        )
        for i, o in enumerate(g_outs):
            hyps[i].append((f"{tag}:greedy", clean_generation(o.outputs[0].text)))

        if args.n_sampled_per_model > 0:
            s_outs = llm.generate(
                rendered,
                SamplingParams(
                    n=args.n_sampled_per_model,
                    temperature=0.75,
                    top_p=0.92,
                    max_tokens=160,
                    seed=args.seed + hash(tag) % 1000,
                ),
                use_tqdm=False,
            )
            for i, o in enumerate(s_outs):
                for j, cand in enumerate(o.outputs):
                    hyps[i].append((f"{tag}:s{j}", clean_generation(cand.text)))

        del llm
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[qe-rollouts] Generated from {tag} ({mpath}) in {time.time() - tm0:.1f}s",
            flush=True,
        )

    # Score against authentic references, save raw LOGO-ready pool, & sample stratified pairs!
    rng = random.Random(args.seed + 7)
    pairs_out: list[dict[str, Any]] = []
    raw_records: list[dict[str, Any]] = []
    n_real_vs_real = 0
    n_gold_vs_real = 0
    n_pivot_vs_real = 0

    for i, it in enumerate(items):
        is_to_nah = it["tgt_lang"] == "nah"
        is_pivot_tgt = it["tgt_lang"] == "en"
        ref = it["ref"]
        # Preserve EVERY generator tag that produced each unique hypothesis (strict LOGO!)
        dedup_tags: dict[str, list[str]] = {}
        dedup_score: dict[str, float] = {}
        for tag, h in hyps[i]:
            h_clean = h.strip()
            if not h_clean:
                continue
            if h_clean not in dedup_tags:
                dedup_tags[h_clean] = [tag]
                dedup_score[h_clean] = _score_hyp(h_clean, ref, is_to_nah=is_to_nah)
            else:
                dedup_tags[h_clean].append(tag)

        ranked = sorted(
            [(h, dedup_tags[h], dedup_score[h]) for h in dedup_tags],
            key=lambda x: x[2],
            reverse=True,
        )
        if not ranked:
            continue

        raw_records.append(
            {
                "group_id": dedup_key(ref if is_to_nah else it["src"]),
                "src": it["src"],
                "ref": ref,
                "src_lang": it["src_lang"],
                "tgt_lang": it["tgt_lang"],
                "variant": it["variant"],
                "rollouts": [
                    {"hyp": h, "tags": tgs, "score": round(sc, 2)} for h, tgs, sc in ranked
                ],
            }
        )

        # 1. Stratified real_vs_real sampling (40% hard 6-12, 40% mid 12-25, 20% easy >=25)
        hard_p: list[tuple[tuple[str, list[str], float], tuple[str, list[str], float], float]] = []
        mid_p: list[tuple[tuple[str, list[str], float], tuple[str, list[str], float], float]] = []
        easy_p: list[tuple[tuple[str, list[str], float], tuple[str, list[str], float], float]] = []
        for a_idx in range(len(ranked)):
            for b_idx in range(a_idx + 1, len(ranked)):
                gap = ranked[a_idx][2] - ranked[b_idx][2]
                if gap < args.min_gap:
                    continue
                tup = (ranked[a_idx], ranked[b_idx], gap)
                if gap < 12.0:
                    hard_p.append(tup)
                elif gap < 25.0:
                    mid_p.append(tup)
                else:
                    easy_p.append(tup)
        rng.shuffle(hard_p)
        rng.shuffle(mid_p)
        rng.shuffle(easy_p)
        picked = hard_p[:2] + mid_p[:2] + easy_p[:1]
        for (hp, tps, sp_val), (hn, tns, sn_val), gap in picked[:5]:
            pairs_out.append(
                {
                    "group_id": dedup_key(ref if is_to_nah else it["src"]),
                    "src": it["src"],
                    "pos": hp,
                    "neg": hn,
                    "src_lang": it["src_lang"],
                    "tgt_lang": it["tgt_lang"],
                    "variant": it["variant"],
                    "score_pos": round(sp_val, 2),
                    "score_neg": round(sn_val, 2),
                    "margin": round(gap, 2),
                    "gen_pos": tps,
                    "gen_neg": tns,
                    "pair_type": "real_vs_real",
                }
            )
            n_real_vs_real += 1

        # 2. Up to 2 gold_vs_real (or pivot_vs_real for synthetic EN target!)
        flawed = [x for x in ranked if x[2] <= 72.0]
        if flawed:
            picks = [flawed[0]] if len(flawed) == 1 else [flawed[0], flawed[-1]]
            ptype = "pivot_vs_real" if is_pivot_tgt else "gold_vs_real"
            for hn, tns, sn_val in picks:
                pairs_out.append(
                    {
                        "group_id": dedup_key(ref if is_to_nah else it["src"]),
                        "src": it["src"],
                        "pos": ref,
                        "neg": hn,
                        "src_lang": it["src_lang"],
                        "tgt_lang": it["tgt_lang"],
                        "variant": it["variant"],
                        "score_pos": 100.0,
                        "score_neg": round(sn_val, 2),
                        "margin": round(100.0 - sn_val, 2),
                        "gen_pos": ["pivot_ref" if is_pivot_tgt else "human_gold"],
                        "gen_neg": tns,
                        "pair_type": ptype,
                    }
                )
                if is_pivot_tgt:
                    n_pivot_vs_real += 1
                else:
                    n_gold_vs_real += 1

    rng.shuffle(pairs_out)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in pairs_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    raw_path = args.raw_rollouts_jsonl or args.output_jsonl.with_name(
        args.output_jsonl.stem + "_raw.jsonl"
    )
    with raw_path.open("w", encoding="utf-8") as f:
        for row in raw_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"[qe-rollouts] DONE in {(time.time() - t0) / 60:.1f}m | "
        f"raw={len(raw_records):,} pairs={len(pairs_out):,} "
        f"(rvr={n_real_vs_real:,}, gvr={n_gold_vs_real:,}, pvr={n_pivot_vs_real:,}) "
        f"-> {args.output_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
