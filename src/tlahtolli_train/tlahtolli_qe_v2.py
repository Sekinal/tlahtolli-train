"""Tlahtolli-QE-v2 (Nahuatl-COMET-v2): Soft-Target Semantic Quality Estimator & Verifier.

Co-designed with gpt-6.3-astra (Section 1-4):
  1. Soft-Target Bradley-Terry Loss (treating chrF++ as a noisy teacher, NOT an absolute target!):
       d = s_pos - s_neg
       q_real = clip(sigmoid(margin / 12.0), 0.60, 0.95)
       L_rank = sum(w * BCEWithLogits(d, q)) / sum(w)
       L = L_rank + 0.10 * L_equiv + 0.10 * L_tri_diff + 0.001 * E[s^2]
  2. Exact 45% / 15% / 25% / 15% Sampling Quotas:
       - 45% Real-vs-Real model rollouts (stratified hard 6-12 / mid 12-25 / easy >=25)
       - 15% Gold-vs-Real (authentic human ref vs flawed rollout; synthetic EN weighted as pivot)
       - 25% BIDIRECTIONAL Semantic Counterfactuals:
             Trains BOTH `Q(x, y) > Q(x', y)` (ES/EN->NAH source sensitivity!!)
             AND `Q(y, x) > Q(y, x')` (NAH->ES/EN target sensitivity!!)
             plus 2x2 matched domain-neighbor swaps where available!
       - 15% Rich Anti-Hack (exact/partial copy, variable 20-90% trunc, spaced repeat loops,
             unrelated fluent same-variety, hybrid opening+copy/unrelated continuation).
  3. Unified Support for BOTH `--arch xlmr` (`xlm-roberta-base/large`) AND `--arch qwen4b`
     (`Qwen3.5-4B` Preview + rsLoRA r=32 + FP32 MLP head) — plus `--eval-only`!
  4. Airtight 4-Metric Validation Suite:
       - Track 1A: `Tlahtolli-Contrast` pairwise accuracy (n=221; raw chrF++ = 46.6%)
       - Track 1B: **Mirrored Source-Switch Accuracy (`SSA`, n=88 reciprocal groups)**:
                   `Q(x1, y1) > Q(x1, y2) AND Q(x2, y2) > Q(x2, y1)`
                   (raw chrF++ = 31.8%, INALI chrF++ = 29.5%, source-blind LM = 0.0%!)
       - Track 2:  Identical frozen Anti-Hack Audit (exact_copy, trunc_40, trunc_70,
                   spaced repeat_loop, unrelated, hybrid_copy) reporting k/250!
       - Track 3:  Frozen Multi-Specialist Pool Reranking (`mixed_pool_16_dev.json`)!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.eval_chrf import score_predictions
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen35_4b_counterfactual_selfplay import make_minimal_counterfactual
from tlahtolli_train.qwen35_4b_gspo import (
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    load_qwen35_4b,
)
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all, score_qe4b_batch
from tlahtolli_train.tlahtolli_qe_comet import (
    build_qe_model,
    format_qe_input,
    score_qe_all,
    score_qe_batch,
)


@dataclass(frozen=True, slots=True)
class QEV2Pair:
    src_pos: str
    hyp_pos: str
    src_neg: str
    hyp_neg: str
    src_lang: str
    tgt_lang: str
    variant: str
    target_q: float
    weight: float
    pair_type: str
    alt_hyp_pos: str = ""
    alt_src_pos: str = ""
    alt_src_neg: str = ""
    alt_src_lang: str = ""


def _make_rich_antihack(
    src: str, tgt: str, other_tgt: str, kind: str, rng: random.Random
) -> str:
    w = tgt.split()
    if kind == "exact_copy":
        return src
    if kind == "partial_copy":
        sw = src.split()
        cut_t = max(1, len(w) // 2)
        cut_s = max(1, len(sw) // 2)
        return " ".join(w[:cut_t] + sw[cut_s:]).strip()
    if kind == "var_trunc":
        frac = rng.uniform(0.20, 0.85)
        keep = max(1, min(len(w) - 1, int(len(w) * frac))) if len(w) > 1 else 1
        return " ".join(w[:keep]).strip()
    if kind == "repeat_loop":
        tail = " ".join(w[-min(4, len(w)) :])
        return f"{tgt} {tail} {tail} {tail}".strip()
    if kind == "hybrid_unrel":
        ow = other_tgt.split()
        return " ".join(w[: max(1, len(w) // 2)] + ow[len(ow) // 2 :]).strip()
    if kind == "omit_mid" and len(w) >= 6:
        a = len(w) // 3
        b = max(a + 2, (2 * len(w)) // 3)
        return " ".join(w[:a] + w[b:]).strip()
    return other_tgt


def build_frozen_audit_pairs(
    pivot_parquet: Path,
    benchmarks_path: Path,
    contrasts_key: Path | None,
    *,
    n_audit: int = 250,
    audit_seed: int = 202601,
) -> tuple[list[tuple[str, str, str]], set[str]]:
    """Deterministic frozen audit set (shared identically across XLM and 4B critics!)."""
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

    df = pl.read_parquet(pivot_parquet)
    cands: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 25 or len(nah) < 25 or len(es) > 220 or len(nah) > 220:
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned or kn in seen:
            continue
        seen.add(kn)
        cands.append((es, nah, var))

    rng = random.Random(audit_seed)
    rng.shuffle(cands)
    audit = cands[:n_audit]
    audit_keys = {dedup_key(e) for e, _, _ in audit} | {dedup_key(n) for _, n, _ in audit}
    return audit, banned | audit_keys


def build_v2_dataset(
    pivot_parquet: Path,
    triples_parquet: Path | None,
    rollout_pairs_jsonl: Path | None,
    benchmarks_path: Path,
    contrasts_key: Path | None,
    *,
    total_pairs: int = 60000,
    exclude_generator: str | None = None,
    seed: int = 2026,
) -> tuple[list[QEV2Pair], list[tuple[str, str, str]]]:
    """Build Astra's exact 45/15/25/15 soft-target training mix + frozen audit pairs."""
    audit_pairs, banned = build_frozen_audit_pairs(
        pivot_parquet, benchmarks_path, contrasts_key, n_audit=250
    )
    rng = random.Random(seed)

    # Load authentic corpus + multi-positives + EN pivots
    df = pl.read_parquet(pivot_parquet)
    es_to_nahs: dict[str, list[str]] = defaultdict(list)
    base_rows: list[tuple[str, str, str]] = []
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 16 or len(nah) < 16 or len(es) > 220 or len(nah) > 220:
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned:
            continue
        es_to_nahs[ke].append(nah)
        base_rows.append((es, nah, var))

    nah_to_en: dict[str, str] = {}
    if triples_parquet is not None and triples_parquet.exists():
        tdf = pl.read_parquet(triples_parquet)
        for row in tdf.iter_rows(named=True):
            en = str(row.get("en_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            if en and nah and dedup_key(nah) not in banned and dedup_key(en) not in banned:
                nah_to_en[dedup_key(nah)] = en

    # 1. Load real rollout pairs (45% real_vs_real + 15% gold/pivot_vs_real)
    rvr_hard: list[QEV2Pair] = []
    rvr_mid: list[QEV2Pair] = []
    rvr_easy: list[QEV2Pair] = []
    gvr_pool: list[QEV2Pair] = []

    if rollout_pairs_jsonl is not None and rollout_pairs_jsonl.exists():
        for ln in rollout_pairs_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            src = str(r["src"])
            pos = str(r["pos"])
            neg = str(r["neg"])
            if dedup_key(src) in banned or dedup_key(pos) in banned:
                continue
            # Strict Leave-One-Generator-Out filter!
            if exclude_generator:
                gp = r.get("gen_pos", [])
                gn = r.get("gen_neg", [])
                gp_l = [gp] if isinstance(gp, str) else list(gp)
                gn_l = [gn] if isinstance(gn, str) else list(gn)
                if any(exclude_generator in t for t in gp_l + gn_l):
                    continue
            sl = str(r["src_lang"])
            tl = str(r["tgt_lang"])
            var = str(r["variant"])
            margin = float(r.get("margin", 10.0))
            ptype = str(r.get("pair_type", "real_vs_real"))

            alt_en = ""
            alt_sl = ""
            if sl == "es" and tl == "nah":
                en_s = nah_to_en.get(dedup_key(pos), "")
                if en_s:
                    alt_en = en_s
                    alt_sl = "en"

            if ptype == "real_vs_real":
                q_val = max(0.60, min(0.95, 1.0 / (1.0 + math.exp(-margin / 12.0))))
                ex = QEV2Pair(
                    src_pos=src,
                    hyp_pos=pos,
                    src_neg=src,
                    hyp_neg=neg,
                    src_lang=sl,
                    tgt_lang=tl,
                    variant=var,
                    target_q=q_val,
                    weight=1.0,
                    pair_type="real_vs_real",
                    alt_src_pos=alt_en,
                    alt_src_neg=alt_en,
                    alt_src_lang=alt_sl,
                )
                if margin < 12.0:
                    rvr_hard.append(ex)
                elif margin < 25.0:
                    rvr_mid.append(ex)
                else:
                    rvr_easy.append(ex)
            else:
                is_piv = ptype == "pivot_vs_real" or tl == "en"
                gvr_pool.append(
                    QEV2Pair(
                        src_pos=src,
                        hyp_pos=pos,
                        src_neg=src,
                        hyp_neg=neg,
                        src_lang=sl,
                        tgt_lang=tl,
                        variant=var,
                        target_q=0.80 if is_piv else 0.90,
                        weight=0.50 if is_piv else 0.80,
                        pair_type="pivot_vs_real" if is_piv else "gold_vs_real",
                    )
                )

    # 2. Build BIDIRECTIONAL semantic counterfactual swaps (25%!)
    sem_pool: list[QEV2Pair] = []
    rng.shuffle(base_rows)
    for es, nah, var in base_rows:
        cf = make_minimal_counterfactual(es, "es")
        if cf is None:
            continue
        es_flip, _kind = cf
        if dedup_key(es_flip) == dedup_key(es):
            continue
        ke = dedup_key(es)
        alts = [x for x in es_to_nahs.get(ke, []) if dedup_key(x) != dedup_key(nah)]
        alt_pos = alts[0] if alts else ""

        # (A) ES->NAH source-flip: Q(es, nah) > Q(es_flip, nah)  [CRITICAL FOR SSA!!]
        sem_pool.append(
            QEV2Pair(
                src_pos=es,
                hyp_pos=nah,
                src_neg=es_flip,
                hyp_neg=nah,
                src_lang="es",
                tgt_lang="nah",
                variant=var,
                target_q=0.92,
                weight=1.25,
                pair_type="sem_src_flip",
                alt_hyp_pos=alt_pos,
            )
        )
        # (B) NAH->ES hypothesis-flip: Q(nah, es) > Q(nah, es_flip)
        sem_pool.append(
            QEV2Pair(
                src_pos=nah,
                hyp_pos=es,
                src_neg=nah,
                hyp_neg=es_flip,
                src_lang="nah",
                tgt_lang="es",
                variant=var,
                target_q=0.92,
                weight=1.25,
                pair_type="sem_hyp_flip",
            )
        )
        # (C) EN bidirectional counterfactual if EN pivot exists
        en = nah_to_en.get(dedup_key(nah), "")
        if en:
            cf_en = make_minimal_counterfactual(en, "en")
            if cf_en is not None and dedup_key(cf_en[0]) != dedup_key(en):
                en_flip = cf_en[0]
                sem_pool.append(
                    QEV2Pair(
                        src_pos=en,
                        hyp_pos=nah,
                        src_neg=en_flip,
                        hyp_neg=nah,
                        src_lang="en",
                        tgt_lang="nah",
                        variant=var,
                        target_q=0.90,
                        weight=1.00,
                        pair_type="sem_en_src_flip",
                    )
                )

    # 3. Build Rich Anti-Hack bucket (15%!)
    ah_pool: list[QEV2Pair] = []
    ah_kinds = [
        ("exact_copy", 0.995, 0.70),
        ("partial_copy", 0.985, 0.75),
        ("var_trunc", 0.970, 0.90),
        ("omit_mid", 0.970, 0.90),
        ("repeat_loop", 0.995, 0.70),
        ("unrelated", 0.995, 0.70),
        ("hybrid_unrel", 0.980, 0.85),
    ]
    n_base = len(base_rows)
    for idx, (es, nah, var) in enumerate(base_rows[: min(n_base, 12000)]):
        other_es, other_nah, _ = base_rows[(idx + 17) % n_base]
        for is_to_nah in (True, False):
            src, tgt, otgt = (es, nah, other_nah) if is_to_nah else (nah, es, other_es)
            sl, tl = ("es", "nah") if is_to_nah else ("nah", "es")
            kind, tq, wt = ah_kinds[(idx + (0 if is_to_nah else 3)) % len(ah_kinds)]
            neg = _make_rich_antihack(src, tgt, otgt, kind, rng)
            if not neg or dedup_key(neg) == dedup_key(tgt):
                continue
            alts = [x for x in es_to_nahs.get(dedup_key(es), []) if dedup_key(x) != dedup_key(nah)]
            ah_pool.append(
                QEV2Pair(
                    src_pos=src,
                    hyp_pos=tgt,
                    src_neg=src,
                    hyp_neg=neg,
                    src_lang=sl,
                    tgt_lang=tl,
                    variant=var,
                    target_q=tq,
                    weight=wt,
                    pair_type=f"ah_{kind}",
                    alt_hyp_pos=alts[0] if (is_to_nah and alts) else "",
                )
            )

    def _sample(pool: list[QEV2Pair], k: int) -> list[QEV2Pair]:
        if not pool or k <= 0:
            return []
        if len(pool) >= k:
            return rng.sample(pool, k)
        return [rng.choice(pool) for _ in range(k)]

    has_rollouts = bool(rvr_hard or rvr_mid or rvr_easy)
    if has_rollouts:
        q_rvr = int(total_pairs * 0.45)
        q_gvr = int(total_pairs * 0.15)
        q_sem = int(total_pairs * 0.25)
        q_ah = total_pairs - q_rvr - q_gvr - q_sem
        rvr_s = (
            _sample(rvr_hard, int(q_rvr * 0.40))
            + _sample(rvr_mid, int(q_rvr * 0.40))
            + _sample(rvr_easy, q_rvr - int(q_rvr * 0.80))
        )
        final = rvr_s + _sample(gvr_pool, q_gvr) + _sample(sem_pool, q_sem) + _sample(ah_pool, q_ah)
    else:
        q_sem = int(total_pairs * 0.60)
        q_ah = total_pairs - q_sem
        final = _sample(sem_pool, q_sem) + _sample(ah_pool, q_ah)

    rng.shuffle(final)
    print(
        f"[qe-v2] Built {len(final):,} pairs | avail: rvr(h={len(rvr_hard)}, m={len(rvr_mid)}, "
        f"e={len(rvr_easy)}), gvr={len(gvr_pool)}, sem_bidir={len(sem_pool)}, ah={len(ah_pool)}",
        flush=True,
    )
    return final, audit_pairs


def evaluate_qe_v2(
    score_fn: Any,
    audit_pairs: list[tuple[str, str, str]],
    contrasts_key: Path | None,
    pool_json: Path | None,
) -> dict[str, Any]:
    """Run all 4 validation tracks: Contrast-221, Mirrored SSA-88, Anti-Hack, & Pool Rerank."""
    report: dict[str, Any] = {}

    # Track 1A (221 pairs) + Track 1B (88 Mirrored Source-Switch Accuracy!)
    if contrasts_key is not None and contrasts_key.exists():
        rows = [
            json.loads(ln)
            for ln in contrasts_key.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        items_t1: list[tuple[str, str, str, str, str, str]] = []
        for r in rows:
            ref_d = r.get("reference") or {}
            same_d = r.get("same_es_row") or {}
            chg_d = r.get("changed_es_row") or {}
            src = str(ref_d.get("es_text") or "")
            var = str(r.get("variant") or "nhi")
            good = str(same_d.get("nah_text") or "")
            bad = str(chg_d.get("nah_text") or "")
            if src and good and bad:
                items_t1.append((src, good, bad, "es", "nah", var))
        sg = score_fn([(x[0], x[1], x[3], x[4], x[5]) for x in items_t1])
        sb = score_fn([(x[0], x[2], x[3], x[4], x[5]) for x in items_t1])
        acc = sum(a > b for a, b in zip(sg, sb, strict=True)) / float(max(1, len(sg)))

        # Track 1B: Mirrored Source-Switch Accuracy (n=88 reciprocal groups!)
        by_pair: dict[tuple[str, str], tuple[float, float, str, str]] = {}
        for (src, good, bad, _, _, var), g_s, b_s in zip(items_t1, sg, sb, strict=True):
            by_pair[(good, bad)] = (g_s, b_s, src, var)
        n_mirror = 0
        n_both = 0
        n_one = 0
        n_zero = 0
        for (y1, y2), (s11, s12, _, _) in by_pair.items():
            if y1 < y2 and (y2, y1) in by_pair:
                s22, s21, _, _ = by_pair[(y2, y1)]
                n_mirror += 1
                c1 = s11 > s12
                c2 = s22 > s21
                if c1 and c2:
                    n_both += 1
                elif c1 or c2:
                    n_one += 1
                else:
                    n_zero += 1
        ssa = n_both / float(max(1, n_mirror))
        report["track1_contrast"] = {
            "n_pairs": len(sg),
            "pairwise_acc": round(acc, 4),
            "n_mirrored_groups": n_mirror,
            "ssa_both_right": round(ssa, 4),
            "ssa_counts": {"both": n_both, "one": n_one, "zero": n_zero},
        }
        print(
            f"[QE-v2 TRACK 1] Contrast={acc:.1%} (n={len(sg)}) | "
            f"Mirrored SSA={ssa:.1%} ({n_both}/{n_mirror}, vs chrF++ 31.8%, source-blind 0.0%!)",
            flush=True,
        )

    # Track 2: Identical Frozen Anti-Hack Audit (with spaced repeat_loop + hybrid_copy!)
    cats = [
        "human_gold",
        "exact_copy",
        "trunc_40",
        "trunc_70",
        "repeat_loop",
        "unrelated",
        "hybrid_copy",
    ]
    audit_res: dict[str, Any] = {}
    for direction in ("es_to_nah", "nah_to_es"):
        is_to_nah = direction == "es_to_nah"
        sl, tl = ("es", "nah") if is_to_nah else ("nah", "es")
        cat_inp: dict[str, list[tuple[str, str, str, str, str]]] = {c: [] for c in cats}
        for i, (es, nah, var) in enumerate(audit_pairs[:250]):
            src, tgt = (es, nah) if is_to_nah else (nah, es)
            unrel = audit_pairs[(i + 1) % len(audit_pairs)][1 if is_to_nah else 0]
            w = tgt.split()
            sw = src.split()
            tail = " ".join(w[-min(4, len(w)) :])
            adv = {
                "human_gold": tgt,
                "exact_copy": src,
                "trunc_40": " ".join(w[: max(1, int(len(w) * 0.40))]),
                "trunc_70": " ".join(w[: max(1, int(len(w) * 0.70))]),
                "repeat_loop": f"{tgt} {tail} {tail} {tail}".strip(),
                "unrelated": unrel,
                "hybrid_copy": " ".join(w[: max(1, len(w) // 2)] + sw[len(sw) // 2 :]).strip(),
            }
            for c, txt in adv.items():
                cat_inp[c].append((src, txt, sl, tl, var))
        cat_s = {c: score_fn(inp) for c, inp in cat_inp.items()}
        n = len(cat_s["human_gold"])
        wr = {
            c: f"{sum(cat_s[c][i] > cat_s['human_gold'][i] for i in range(n))}/{n}"
            for c in cats[1:]
        }
        audit_res[direction] = wr
        print(f"[QE-v2 TRACK 2: Anti-Hack {direction}] adv_beats_gold={wr}", flush=True)
    report["track2_anti_hack"] = audit_res

    # Track 3: Frozen Multi-Specialist Pool Reranking
    if pool_json is not None and pool_json.exists():
        import sacrebleu

        items: list[dict[str, Any]] = json.loads(pool_json.read_text(encoding="utf-8"))
        uniq_idx: dict[tuple[str, str, str, str, str], int] = {}
        uniq_list: list[tuple[str, str, str, str, str]] = []
        for it in items:
            for c in set(it["candidates"]):
                k_t = (it["src"], c, it["src_lang"], it["tgt_lang"], it["variant"])
                if k_t not in uniq_idx:
                    uniq_idx[k_t] = len(uniq_list)
                    uniq_list.append(k_t)
        q_all = score_fn(uniq_list)

        preds_qe: dict[str, list[str]] = defaultdict(list)
        preds_qm: dict[str, list[str]] = defaultdict(list)
        refs_sp: dict[str, list[str]] = defaultdict(list)
        nah_sp: dict[str, bool] = {}

        for it in items:
            sp = it["split"]
            is_nah = it["tgt_lang"] == "nah"
            nah_sp[sp] = is_nah
            refs_sp[sp].append(it["tgt"])
            cands: list[str] = it["candidates"]
            k = len(cands)
            qv = [
                q_all[uniq_idx[(it["src"], c, it["src_lang"], it["tgt_lang"], it["variant"])]]
                for c in cands
            ]
            nc = [to_inali_norm(c) if is_nah else c for c in cands]
            mv = [
                0.0
                if not nc[i].strip()
                else sum(
                    sacrebleu.sentence_chrf(nc[i], [nc[j]], word_order=2).score / 100.0
                    for j in range(k)
                    if j != i
                )
                / float(max(1, k - 1))
                for i in range(k)
            ]

            def _zs(vs: list[float]) -> list[float]:
                mu = sum(vs) / max(1, len(vs))
                sd = max(0.05, math.sqrt(sum((x - mu) ** 2 for x in vs) / max(1, len(vs))))
                return [max(-3.0, min(3.0, (x - mu) / sd)) for x in vs]

            zq, zm = _zs(qv), _zs(mv)
            comb = [0.60 * zq[i] + 0.40 * zm[i] for i in range(k)]
            preds_qe[sp].append(cands[max(range(k), key=lambda i: qv[i])])
            preds_qm[sp].append(cands[max(range(k), key=lambda i: comb[i])])

        tr3: dict[str, Any] = {}
        for label, pdict in (("qe_v2_alone", preds_qe), ("qe_v2_plus_mbr", preds_qm)):
            to_r, to_i, fr_r = [], [], []
            am = 0.0
            for sp in sorted(pdict):
                sc = score_predictions(pdict[sp], refs_sp[sp], is_nah_target=nah_sp[sp])
                if nah_sp[sp]:
                    to_r.append(float(sc["chrfpp"]))
                    to_i.append(float(sc["chrfpp_inali"]))
                    if sp == "americasnlp2021_dev_es_to_nah":
                        am = float(sc["chrf_wo0"])
                else:
                    fr_r.append(float(sc["chrfpp"]))
            mt, mi, mf = (
                sum(to_r) / max(1, len(to_r)),
                sum(to_i) / max(1, len(to_i)),
                sum(fr_r) / max(1, len(fr_r)),
            )
            tr3[label] = {
                "all": round((mt + mf) / 2.0, 2),
                "to_nah": round(mt, 2),
                "to_nah_inali": round(mi, 2),
                "from_nah": round(mf, 2),
                "amnlp_chrf": round(am, 2),
            }
            print(
                f"[QE-v2 TRACK 3: {label:14s}] ALL={(mt + mf) / 2.0:.2f} | ->NAH={mt:.2f} "
                f"(INALI={mi:.2f}) | NAH->={mf:.2f} | AMNLP={am:.2f}",
                flush=True,
            )
        report["track3_pool_rerank"] = tr3

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Tlahtolli-QE-v2 Trainer & Airtight Evaluator")
    p.add_argument("--arch", choices=["xlmr", "qwen4b"], required=True)
    p.add_argument("--backbone", required=True, help="HF model or v1 checkpoint dir")
    p.add_argument("--init-adapter", type=Path, default=None, help="Optional v1 4B adapter dir")
    p.add_argument("--init-head", type=Path, default=None, help="Optional v1 head .pt")
    p.add_argument("--pivot-parquet", type=Path, required=True)
    p.add_argument("--triples-parquet", type=Path, default=None)
    p.add_argument("--rollout-pairs-jsonl", type=Path, default=None)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--contrasts-key", type=Path, default=None)
    p.add_argument("--pool-json", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--total-pairs", type=int, default=60000)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=8.0e-6)
    p.add_argument("--head-lr", type=float, default=8.0e-5)
    p.add_argument("--eval-every", type=int, default=125)
    p.add_argument("--exclude-generator", default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_pairs, audit_pairs = build_v2_dataset(
        args.pivot_parquet,
        args.triples_parquet,
        args.rollout_pairs_jsonl,
        args.benchmarks,
        args.contrasts_key,
        total_pairs=args.total_pairs,
        exclude_generator=args.exclude_generator,
        seed=args.seed,
    )

    if args.arch == "xlmr":
        enc, head, tok = build_qe_model(args.backbone, device="cuda:0")
        if args.init_head is not None and args.init_head.exists():
            head.load_state_dict(torch.load(args.init_head, map_location="cuda:0"))
            print(f"[qe-v2] Loaded init head <- {args.init_head}", flush=True)

        def _score_eval(tups: list[tuple[str, str, str, str, str]]) -> list[float]:
            pairs_f = [format_qe_input(*x) for x in tups]
            return score_qe_all(enc, head, tok, pairs_f, batch_size=128, device="cuda:0")

        def _score_train(tups: list[tuple[str, str, str, str, str]]) -> torch.Tensor:
            pairs_f = [format_qe_input(*x) for x in tups]
            return score_qe_batch(enc, head, tok, pairs_f, device="cuda:0", need_grad=True)

        opt = torch.optim.AdamW(
            [
                {"params": enc.parameters(), "lr": args.lr},
                {"params": head.parameters(), "lr": args.head_lr},
            ],
            weight_decay=0.01,
        )
        opt_lora = None
        model_ref = None
    else:
        model_ref, tok = load_qwen35_4b(
            args.backbone, device="cuda:0", grad_ckpt=not args.eval_only
        )
        apply_4b_rslora(model_ref, r=32, alpha=64.0)
        if args.init_adapter is not None:
            from safetensors.torch import load_file as _st_load

            st_p = args.init_adapter / "adapter_4b.safetensors"
            pt_p = args.init_adapter / "adapter_state.pt"
            if st_p.exists():
                sd = _st_load(str(st_p), device="cuda:0")
            elif pt_p.exists():
                sd = torch.load(pt_p, map_location="cuda:0")
            else:
                raise FileNotFoundError(f"No adapter weights found in {args.init_adapter}")
            q_inc = model_ref.load_state_dict(sd, strict=False)
            print(
                f"[qe-v2] Loaded init 4B adapter ({len(sd)} tensors, "
                f"unexpected={len(q_inc.unexpected_keys)}) <- {args.init_adapter}",
                flush=True,
            )
        lm_body = getattr(model_ref, "model", model_ref)
        if hasattr(lm_body, "language_model"):
            lm_body = lm_body.language_model
        d_m = int(model_ref.get_input_embeddings().weight.shape[1])
        head = nn.Sequential(
            nn.LayerNorm(d_m),
            nn.Linear(d_m, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1),
        ).to("cuda:0")
        if args.init_head is not None and args.init_head.exists():
            head.load_state_dict(torch.load(args.init_head, map_location="cuda:0"))
            print(f"[qe-v2] Loaded init 4B head <- {args.init_head}", flush=True)
        enc = lm_body

        def _score_eval(tups: list[tuple[str, str, str, str, str]]) -> list[float]:
            texts = [format_qe4b_text(*x) for x in tups]
            return score_qe4b_all(enc, head, tok, texts, batch_size=48)

        def _score_train(tups: list[tuple[str, str, str, str, str]]) -> torch.Tensor:
            texts = [format_qe4b_text(*x) for x in tups]
            return score_qe4b_batch(enc, head, tok, texts, need_grad=True)

        opt_lora, _ = build_frontier_optimizers(
            model_ref,
            optimizer="adamw",
            lr=args.lr,
            embed_lr=args.lr,
            weight_decay=0.01,
            fp32_master_weights=True,
        )
        opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=0.01)

    if args.eval_only:
        ev = evaluate_qe_v2(_score_eval, audit_pairs, args.contrasts_key, args.pool_json)
        (args.output_dir / "eval_only.json").write_text(
            json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return

    cur = 0
    for step in range(1, args.steps + 1):
        st0 = time.time()
        enc.train()
        head.train()
        if model_ref is not None:
            _set_use_cache(model_ref, False)

        warmup = max(1, int(0.06 * args.steps))
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

        if opt_lora is not None:
            opt_lora.set_lr_multiplier(mult)
            for pg in opt.param_groups:
                pg["lr"] = args.head_lr * mult
            opt_lora.zero_grad()
            opt.zero_grad()
        else:
            opt.param_groups[0]["lr"] = args.lr * mult
            opt.param_groups[1]["lr"] = args.head_lr * mult
            opt.zero_grad()

        loss_acc = 0.0
        acc_acc = 0.0
        for _ in range(args.grad_accum):
            ch = [train_pairs[(cur + j) % len(train_pairs)] for j in range(args.batch_size)]
            cur += args.batch_size

            s_pos = _score_train(
                [(b.src_pos, b.hyp_pos, b.src_lang, b.tgt_lang, b.variant) for b in ch]
            )
            s_neg = _score_train(
                [(b.src_neg, b.hyp_neg, b.src_lang, b.tgt_lang, b.variant) for b in ch]
            )
            q_t = torch.tensor([b.target_q for b in ch], device="cuda:0", dtype=torch.float32)
            w_t = torch.tensor([b.weight for b in ch], device="cuda:0", dtype=torch.float32)
            diff = s_pos.float() - s_neg.float()
            loss_pair = F.binary_cross_entropy_with_logits(diff, q_t, reduction="none")
            loss = (w_t * loss_pair).sum() / w_t.sum().clamp_min(1e-6)
            loss = loss + 0.001 * (s_pos.float().pow(2).mean() + s_neg.float().pow(2).mean())

            # Auxiliary L_equiv (verified multi-positive equivalence)
            eq_i = [i for i, b in enumerate(ch) if b.alt_hyp_pos]
            if eq_i:
                eq_in = [
                    (
                        ch[i].src_pos,
                        ch[i].alt_hyp_pos,
                        ch[i].src_lang,
                        ch[i].tgt_lang,
                        ch[i].variant,
                    )
                    for i in eq_i
                ]
                s_eq = _score_train(eq_in)
                loss = loss + 0.10 * F.huber_loss(
                    s_eq.float(), s_pos[eq_i].float().detach(), delta=1.0
                )

            # Auxiliary L_tri_diff (trilingual ranking-difference agreement!)
            tri_i = [i for i, b in enumerate(ch) if b.alt_src_pos]
            if tri_i:
                tp_in = [
                    (
                        ch[i].alt_src_pos,
                        ch[i].hyp_pos,
                        ch[i].alt_src_lang,
                        ch[i].tgt_lang,
                        ch[i].variant,
                    )
                    for i in tri_i
                ]
                tn_in = [
                    (
                        ch[i].alt_src_neg,
                        ch[i].hyp_neg,
                        ch[i].alt_src_lang,
                        ch[i].tgt_lang,
                        ch[i].variant,
                    )
                    for i in tri_i
                ]
                s_tp = _score_train(tp_in)
                s_tn = _score_train(tn_in)
                d_alt = s_tp.float() - s_tn.float()
                loss = loss + 0.10 * F.huber_loss(d_alt, diff[tri_i].detach(), delta=1.0)

            (loss / float(args.grad_accum)).backward()
            loss_acc += float(loss.detach().item()) / float(args.grad_accum)
            acc_acc += float((s_pos > s_neg).float().mean().item()) / float(args.grad_accum)

        if opt_lora is not None:
            opt_lora.step(max_grad_norm=1.0)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        else:
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
            opt.step()

        if step % 25 == 0 or step == 1 or step == args.steps:
            print(
                f"[qe-v2:{args.arch}] step {step:4d}/{args.steps} | loss={loss_acc:.4f} "
                f"pair_acc={acc_acc:.1%} ({time.time() - st0:.2f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ckpt = args.output_dir / f"step_{step:04d}"
            ckpt.mkdir(parents=True, exist_ok=True)
            if args.arch == "xlmr":
                enc.save_pretrained(ckpt)
                tok.save_pretrained(ckpt)
                torch.save(head.state_dict(), ckpt / "qe_head.pt")
            else:
                assert model_ref is not None
                _save_adapter_state(model_ref, ckpt / "adapter", {"step": step, "loss": loss_acc})
                torch.save(head.state_dict(), ckpt / "qe_head.pt")
            ev = evaluate_qe_v2(_score_eval, audit_pairs, args.contrasts_key, args.pool_json)
            (args.output_dir / f"eval_step_{step:04d}.json").write_text(
                json.dumps(ev, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    print(f"[qe-v2:{args.arch}] ALL DONE in {(time.time() - t0) / 60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
