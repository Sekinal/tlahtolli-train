"""Single-load vLLM 0.35.0 Big-Leagues Data Miner for Stage-4 MoE SFT.

Zero Synthetic Nahuatl + Zero Eval Leakage:
  1. Back-Translation (`45k` real human living Nahuatl sentences -> ES & EN):
     Generates Spanish & English sources with our Stage-3 champion, applies strict length-ratio,
     anti-repetition, anti-untranslated-copy, and zero-leakage filters, and emits `ES/EN -> NAH`
     training pairs where every Nahuatl target is 100% real human text.
  2. Best-of-8 Rejection Fine-Tuning (`NAH -> ES/EN`) & Hard-Example Gold Mining (`ES/EN -> NAH`):
     Samples `N=8` rollouts on `12,000` living secular prompts (`96,000` rollouts in ~3.5 min!).
       - For `NAH -> ES/EN`, distills high-reward `Oracle@8` winners (English/Spanish outputs only).
       - For `ES/EN -> NAH`, NEVER writes synthetic Nahuatl — instead selects hard prompts
         (`mean_r < hard_threshold`) and emits the 100% real human Nahuatl gold reference!
  3. Clean Living Secular Gold Anchor Mix:
     Mixes in a balanced slice of zero-leakage living secular gold + lexical/orthography turns so
     Stage-4 SFT stays rock-solid across all living varieties, Classical Nahuatl, and Pipil.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen4_gspo import (
    _norm_cmp,
    build_zero_leakage_rl_pool,
    compute_translation_reward,
)
from tlahtolli_train.vllm_qwen4_rollout import (
    _build_vllm_engine,
    _encode_prompts,
    _vllm_generate_ids,
)

_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚáéíóúÑñĀĒĪŌŪāēīōū']+")


def _alpha_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def load_eval_dedup_keys(benchmarks_path: Path) -> set[str]:
    """Build normalized dedup key set covering every `src` and `tgt` in `eval_benchmarks.json`."""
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


def passes_backtrans_filter(nah_text: str, trans_text: str) -> bool:
    """Reject empty, garbled, repetitive, length-skewed, or untranslated-copy ES/EN sources."""
    if not nah_text or not trans_text:
        return False
    t_words = _alpha_words(trans_text)
    n_words = _alpha_words(nah_text)
    if len(t_words) < 3 or len(n_words) < 2:
        return False

    ratio = len(t_words) / float(len(n_words))
    if ratio < 0.40 or ratio > 3.5:
        return False

    # Anti-repetition guard
    if len(t_words) >= 4:
        cur_run = 1
        for prev_w, cur_w in itertools.pairwise(t_words):
            if cur_w == prev_w:
                cur_run += 1
                if cur_run >= 3:
                    return False
            else:
                cur_run = 1
        bigrams = list(itertools.pairwise(t_words))
        uniq_bi = len(set(bigrams)) / float(max(1, len(bigrams)))
        if uniq_bi < 0.55:
            return False

    # Anti-untranslated-copy check: reject if >35% of long Nahuatl words leaked raw into ES/EN
    long_nah = {_norm_cmp(w) for w in n_words if len(w) >= 6}
    if long_nah:
        t_norm = {_norm_cmp(w) for w in t_words}
        leaked = sum(1 for w in long_nah if w in t_norm)
        if (leaked / float(len(long_nah))) > 0.35:
            return False

    return True


def _extract_turn_texts(msgs: list[dict[str, Any]]) -> tuple[str, str]:
    user_txt = ""
    asst_txt = ""
    for m in msgs:
        role = str(m.get("role", ""))
        content = str(m.get("content", "")).strip()
        if role == "user":
            user_txt = content
        elif role == "assistant":
            asst_txt = content
    return user_txt, asst_txt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-load vLLM Big-Leagues miner (45k Back-Trans + RFT + Hard Gold)."
    )
    parser.add_argument("--model", type=str, required=True, help="Merged Stage-3 champion dir")
    parser.add_argument("--mono-parquet", type=Path, required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, default=None)
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    parser.add_argument("--out-parquet", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--max-mono-rows", type=int, default=0)
    parser.add_argument("--rft-prompts", type=int, default=12000)
    parser.add_argument("--rft-group-size", type=int, default=8)
    parser.add_argument("--rft-min-reward", type=float, default=0.62)
    parser.add_argument("--rft-min-gain", type=float, default=0.02)
    parser.add_argument("--hard-gold-max-mean-r", type=float, default=0.66)
    parser.add_argument("--gold-anchor-rows", type=int, default=24000)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    eval_keys = load_eval_dedup_keys(args.benchmarks)
    print(f"[big-leagues] Loaded {len(eval_keys):,} normalized eval dedup keys.", flush=True)

    # Load vLLM engine ONCE with enable_lora=False (~95s startup, ~14,000 output tok/s!)
    llm, tokenizer, eos_ids = _build_vllm_engine(
        args.model,
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        enable_lora=False,
        arch_override="Qwen4ExpForCausalLM",
    )
    print(f"[big-leagues] vLLM engine ready in {time.time() - t0:.1f}s", flush=True)

    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"model": args.model, "seed": args.seed}

    # ------------------------------------------------------------------
    # TASK A: 45,000-sentence Zero-Synthetic-Nahuatl Back-Translation
    # ------------------------------------------------------------------
    bt0 = time.time()
    mono_rows = pq.read_table(args.mono_parquet).to_pylist()
    if args.max_mono_rows > 0:
        mono_rows = mono_rows[: args.max_mono_rows]

    clean_mono: list[dict[str, Any]] = []
    leaked_mono = 0
    for r in mono_rows:
        nah_txt = str(r.get("nah_text") or r.get("text") or r.get("src") or "").strip()
        if not nah_txt or len(nah_txt.split()) < 2:
            continue
        if dedup_key(nah_txt) in eval_keys or dedup_key(to_inali_norm(nah_txt)) in eval_keys:
            leaked_mono += 1
            continue
        clean_mono.append(
            {
                "nah_text": nah_txt,
                "variant": str(r.get("variant") or "unknown"),
                "source": str(r.get("source") or "backtrans_mono"),
            }
        )
    print(
        f"[big-leagues] Task A: {len(clean_mono):,} clean human living Nahuatl sentences "
        f"(filtered {leaked_mono} eval overlaps).",
        flush=True,
    )

    bt_kept: dict[str, int] = {"es": 0, "en": 0}
    bt_rej: dict[str, int] = {"es": 0, "en": 0}
    for tgt_lang in ("es", "en"):
        p_texts = [
            build_prompt(
                {
                    "src": r["nah_text"],
                    "src_lang": "nah",
                    "tgt_lang": tgt_lang,
                    "variant": r["variant"],
                }
            )
            for r in clean_mono
        ]
        p_ids = _encode_prompts(tokenizer, p_texts, reasoning_effort="off")
        outs = _vllm_generate_ids(
            llm,
            p_ids,
            eos_ids=eos_ids,
            max_tokens=args.max_new_tokens,
            temperature=0.0,
            n=1,
        )
        for r, req_out in zip(clean_mono, outs, strict=True):
            trans = clean_generation(str(req_out.outputs[0].text))
            if (
                not passes_backtrans_filter(r["nah_text"], trans)
                or dedup_key(trans) in eval_keys
            ):
                bt_rej[tgt_lang] += 1
                continue
            # Reverse direction: model-generated ES/EN source -> 100% REAL HUMAN NAHUATL target!
            user_prompt = build_prompt(
                {
                    "src": trans,
                    "src_lang": tgt_lang,
                    "tgt_lang": "nah",
                    "variant": r["variant"],
                }
            )
            records.append(
                {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": r["nah_text"]},
                    ],
                    "task": f"mt_backtrans_{tgt_lang}_to_nah",
                    "variant": r["variant"],
                    "source": r["source"],
                    "words": len(r["nah_text"].split()) + len(trans.split()),
                }
            )
            bt_kept[tgt_lang] += 1
        print(
            f"[big-leagues] Back-trans NAH->{tgt_lang.upper()} done in {time.time() - bt0:.1f}s | "
            f"kept={bt_kept[tgt_lang]:,} rejected={bt_rej[tgt_lang]:,}",
            flush=True,
        )

    stats["backtrans"] = {
        "mono_input": len(clean_mono),
        "leaked_mono_skipped": leaked_mono,
        "kept_es_to_nah": bt_kept["es"],
        "kept_en_to_nah": bt_kept["en"],
        "rejected_es": bt_rej["es"],
        "rejected_en": bt_rej["en"],
        "elapsed_sec": round(time.time() - bt0, 1),
    }

    # ------------------------------------------------------------------
    # TASK B: Oracle@8 RFT (NAH->ES/EN) + Hard-Example Gold Mining (ES/EN->NAH)
    # ------------------------------------------------------------------
    rt0 = time.time()
    rl_pool = build_zero_leakage_rl_pool(
        args.sft_parquet,
        args.extra_sft_parquet,
        args.benchmarks,
        max_prompts=args.rft_prompts,
        seed=args.seed,
    )
    rft_ids = _encode_prompts(
        tokenizer, [it.prompt_text for it in rl_pool], reasoning_effort="off"
    )
    rft_outs = _vllm_generate_ids(
        llm,
        rft_ids,
        eos_ids=eos_ids,
        max_tokens=args.max_new_tokens,
        temperature=0.75,
        top_p=0.95,
        n=args.rft_group_size,
    )

    n_rft_from_nah = 0
    n_hard_gold_to_nah = 0
    n_hard_gold_from_nah = 0
    for it, req_out in zip(rl_pool, rft_outs, strict=True):
        cand_texts = [clean_generation(str(o.text)) for o in req_out.outputs]
        scores = [
            compute_translation_reward(
                c,
                src_text=it.src_text,
                reference=it.reference,
                src_lang=it.src_lang,
                tgt_lang=it.tgt_lang,
                variant=it.variant,
            )["total"]
            for c in cand_texts
        ]
        mean_r = sum(scores) / float(max(1, len(scores)))
        best_i = max(range(len(scores)), key=lambda idx: scores[idx])
        best_r = scores[best_i]
        best_txt = cand_texts[best_i]

        if it.tgt_lang in ("es", "en"):
            # Zero synthetic Nahuatl: target is Spanish/English!
            if (
                best_txt
                and best_r >= args.rft_min_reward
                and best_r > (mean_r + args.rft_min_gain)
                and dedup_key(best_txt) not in eval_keys
            ):
                records.append(
                    {
                        "messages": [
                            {"role": "user", "content": it.prompt_text},
                            {"role": "assistant", "content": best_txt},
                        ],
                        "task": f"rft_oracle8_nah_to_{it.tgt_lang}",
                        "variant": it.variant,
                        "source": it.source_name,
                        "words": len(it.src_text.split()) + len(best_txt.split()),
                    }
                )
                n_rft_from_nah += 1
            if mean_r < args.hard_gold_max_mean_r:
                records.append(
                    {
                        "messages": [
                            {"role": "user", "content": it.prompt_text},
                            {"role": "assistant", "content": it.reference},
                        ],
                        "task": f"hard_gold_nah_to_{it.tgt_lang}",
                        "variant": it.variant,
                        "source": it.source_name,
                        "words": len(it.src_text.split()) + len(it.reference.split()),
                    }
                )
                n_hard_gold_from_nah += 1
        elif it.tgt_lang == "nah" and mean_r < args.hard_gold_max_mean_r:
            # STRICT ZERO SYNTHETIC NAHUATL: keep ONLY the 100% real human reference on hard items!
            records.append(
                {
                    "messages": [
                        {"role": "user", "content": it.prompt_text},
                        {"role": "assistant", "content": it.reference},
                    ],
                    "task": f"hard_gold_{it.src_lang}_to_nah",
                    "variant": it.variant,
                    "source": it.source_name,
                    "words": len(it.src_text.split()) + len(it.reference.split()),
                }
            )
            n_hard_gold_to_nah += 1

    print(
        f"[big-leagues] Task B done in {time.time() - rt0:.1f}s | "
        f"oracle8_from_nah={n_rft_from_nah:,} hard_gold_to_nah={n_hard_gold_to_nah:,} "
        f"hard_gold_from_nah={n_hard_gold_from_nah:,}",
        flush=True,
    )
    stats["rft_and_hard_mining"] = {
        "prompts_sampled": len(rl_pool),
        "group_size": args.rft_group_size,
        "oracle8_from_nah": n_rft_from_nah,
        "hard_gold_to_nah": n_hard_gold_to_nah,
        "hard_gold_from_nah": n_hard_gold_from_nah,
        "elapsed_sec": round(time.time() - rt0, 1),
    }

    # ------------------------------------------------------------------
    # TASK C: Clean Living Secular Gold Anchor Mix (prevents forgetting!)
    # ------------------------------------------------------------------
    anchor_candidates: list[dict[str, Any]] = []
    sft_rows = pq.read_table(args.sft_parquet).to_pylist()
    if args.extra_sft_parquet is not None and args.extra_sft_parquet.exists():
        sft_rows.extend(pq.read_table(args.extra_sft_parquet).to_pylist())
    rng.shuffle(sft_rows)

    for r in sft_rows:
        if len(anchor_candidates) >= args.gold_anchor_rows:
            break
        src_name = str(r.get("source") or "").lower()
        if "bible" in src_name or "ebible" in src_name or "scripture" in src_name:
            continue
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        u_txt, a_txt = _extract_turn_texts(msgs)
        if not u_txt or not a_txt:
            continue
        if (
            dedup_key(u_txt) in eval_keys
            or dedup_key(a_txt) in eval_keys
            or dedup_key(to_inali_norm(a_txt)) in eval_keys
        ):
            continue
        anchor_candidates.append(
            {
                "messages": msgs,
                "task": f"anchor_{r.get('task', 'gold')}",
                "variant": str(r.get("variant") or "unknown"),
                "source": str(r.get("source") or "gold_anchor"),
                "words": int(r.get("words") or (len(u_txt.split()) + len(a_txt.split()))),
            }
        )

    records.extend(anchor_candidates)
    rng.shuffle(records)

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), args.out_parquet)

    task_counts = dict(Counter(str(r["task"]) for r in records).most_common())
    variant_counts = dict(Counter(str(r["variant"]) for r in records).most_common())
    stats["gold_anchor_rows"] = len(anchor_candidates)
    stats["total_rows"] = len(records)
    stats["total_words"] = sum(int(r["words"]) for r in records)
    stats["task_counts"] = task_counts
    stats["variant_counts"] = variant_counts
    stats["total_elapsed_min"] = round((time.time() - t0) / 60.0, 2)

    args.manifest_json.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_json.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[big-leagues] DONE in {stats['total_elapsed_min']} min | "
        f"total={len(records):,} rows ({stats['total_words']:,} words) -> {args.out_parquet}",
        flush=True,
    )


if __name__ == "__main__":
    main()
