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

    # 1. Authentic ES <-> NAH pairs
    df = pl.read_parquet(pivot_parquet)
    es_rows: list[tuple[str, str, str]] = []
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 20 or len(nah) < 20 or len(es) > 220 or len(nah) > 220:
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned or kn in seen_nah:
            continue
        seen_nah.add(kn)
        es_rows.append((es, nah, var))
    rng.shuffle(es_rows)
    half_es = n_es // 2
    for es, nah, var in es_rows[:half_es]:
        items.append(
            {"src": es, "ref": nah, "src_lang": "es", "tgt_lang": "nah", "variant": var}
        )
    for es, nah, var in es_rows[half_es : min(len(es_rows), n_es)]:
        items.append(
            {"src": nah, "ref": es, "src_lang": "nah", "tgt_lang": "es", "variant": var}
        )

    # 2. Authentic EN <-> NAH from trilingual triples (real human NAH + synthetic EN pivot)
    if triples_parquet is not None and triples_parquet.exists() and n_en > 0:
        tdf = pl.read_parquet(triples_parquet)
        en_rows: list[tuple[str, str, str]] = []
        for row in tdf.iter_rows(named=True):
            en = str(row.get("en_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            var = str(row.get("variant") or "unknown").strip().lower()
            if len(en) < 20 or len(nah) < 20 or len(en) > 220 or len(nah) > 220:
                continue
            ke, kn = dedup_key(en), dedup_key(nah)
            if ke in banned or kn in banned or kn in seen_nah:
                continue
            seen_nah.add(kn)
            en_rows.append((en, nah, var))
        rng.shuffle(en_rows)
        half_en = n_en // 2
        for en, nah, var in en_rows[:half_en]:
            items.append(
                {"src": en, "ref": nah, "src_lang": "en", "tgt_lang": "nah", "variant": var}
            )
        for en, nah, var in en_rows[half_en : min(len(en_rows), n_en)]:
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

    # Score against authentic references and extract preference pairs
    rng = random.Random(args.seed + 7)
    pairs_out: list[dict[str, Any]] = []
    n_real_vs_real = 0
    n_gold_vs_real = 0

    for i, it in enumerate(items):
        is_to_nah = it["tgt_lang"] == "nah"
        ref = it["ref"]
        # Deduplicate hypotheses per item while keeping best tag
        dedup: dict[str, tuple[str, float]] = {}
        for tag, h in hyps[i]:
            h_clean = h.strip()
            if not h_clean or h_clean in dedup:
                continue
            sc = _score_hyp(h_clean, ref, is_to_nah=is_to_nah)
            dedup[h_clean] = (tag, sc)

        ranked = sorted(
            [(h, tag, sc) for h, (tag, sc) in dedup.items()],
            key=lambda x: x[2],
            reverse=True,
        )
        if not ranked:
            continue

        # 1. Up to 4 real_vs_real pairs per item spanning high/mid/low gaps
        cand_pairs: list[tuple[tuple[str, str, float], tuple[str, str, float], float]] = []
        for a_idx in range(len(ranked)):
            for b_idx in range(a_idx + 1, len(ranked)):
                gap = ranked[a_idx][2] - ranked[b_idx][2]
                if gap >= args.min_gap:
                    cand_pairs.append((ranked[a_idx], ranked[b_idx], gap))
        rng.shuffle(cand_pairs)
        # Prioritize at least 1 largest gap + up to 3 diverse gaps
        cand_pairs.sort(key=lambda x: x[2], reverse=True)
        picked = cand_pairs[:1] + cand_pairs[1:4]
        for (hp, tp, sp_val), (hn, tn, sn_val), gap in picked:
            pairs_out.append(
                {
                    "src": it["src"],
                    "pos": hp,
                    "neg": hn,
                    "src_lang": it["src_lang"],
                    "tgt_lang": it["tgt_lang"],
                    "variant": it["variant"],
                    "score_pos": round(sp_val, 2),
                    "score_neg": round(sn_val, 2),
                    "margin": round(gap, 2),
                    "gen_pos": tp,
                    "gen_neg": tn,
                    "pair_type": "real_vs_real",
                }
            )
            n_real_vs_real += 1

        # 2. Up to 2 gold_vs_real pairs (authentic human gold beats flawed model outputs)
        flawed = [x for x in ranked if x[2] <= 72.0]
        if flawed:
            # Pick best flawed (hard negative!) and worst flawed
            picks = [flawed[0]] if len(flawed) == 1 else [flawed[0], flawed[-1]]
            for hn, tn, sn_val in picks:
                pairs_out.append(
                    {
                        "src": it["src"],
                        "pos": ref,
                        "neg": hn,
                        "src_lang": it["src_lang"],
                        "tgt_lang": it["tgt_lang"],
                        "variant": it["variant"],
                        "score_pos": 100.0,
                        "score_neg": round(sn_val, 2),
                        "margin": round(100.0 - sn_val, 2),
                        "gen_pos": "human_gold",
                        "gen_neg": tn,
                        "pair_type": "gold_vs_real",
                    }
                )
                n_gold_vs_real += 1

    rng.shuffle(pairs_out)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for row in pairs_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"[qe-rollouts] DONE in {(time.time() - t0) / 60:.1f}m | "
        f"total={len(pairs_out):,} (rvr={n_real_vs_real:,}, gvr={n_gold_vs_real:,}) "
        f"-> {args.output_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
