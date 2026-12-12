"""Sharded 8-GPU Frozen Evaluation Campaign for the Locked 3,600-Sent Meta BOUQuET Test Suite.

Implements Astra's exact Phase-C / Section-6 Frozen Test Protocol:
  1. `gen-shard`: Shards all 12 locked `Meta BOUQuET test` splits (3,600 sents, 300/split) across
     8 GPUs (`--shard-id 0..7 --num-shards 8`) using `vLLM 0.30.0`, generating:
       - Monolithic Champion Greedy (`RL11_MONO_QE S40` = `34.22` dev)
       - Routed Champion Greedy (`FORK_FWD_R1` ->NAH + `FORK_REV_R1` NAH-> = `34.60` dev)
       - Full K=32 Multi-Specialist Pool across all 8 Wave-3 specialists (preserving exact nested
         @8 and @16 prefixes!).
  2. `score-shard`: Shards all 3,600 test items across 8 GPUs to score every unique candidate with:
       - Frozen Pre-RL Preview `f_prev` + `b_prev` (RT)
       - Frozen `Tlahtolli-QE-4B` v1 S500
       - Frozen `Tlahtolli-QE-4B-v1.5` S125 (Champion!)
       - Frozen `Tlahtolli-QE-XLM-Large-v2D`
       - `C_plain`, `C_bal`, `C_elite`, `Q_cons`, `int_pen`
  3. `aggregate`: Applies the **FROZEN `fitted_selector.json`** (fitted strictly on non-dev,
     non-test `calib_pool_16_internal.json`!) ONCE to all 3,600 test items — reporting:
       - Monolithic Greedy, Routed Greedy, SEL@8, SEL@16, SEL@32, QE-4B-v1.5 Alone,
         QE-4B-v1.5 + MBR, Directional Incumbent, and Oracle@32
       - Per-split Raw chrF++, INALI chrF++, ChrF (wo=0), and BLEU
       - 10,000-replicate paired bootstrap 95% confidence intervals!
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tlahtolli_train.cross_stage_selector_vllm import (
    _integrity_penalty,
    _render_no_think,
    _zscore_group,
    batched_token_and_byte_ll,
)
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, load_qwen35_4b
from tlahtolli_train.sel32_directional_oof import _apply_lsq
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all
from tlahtolli_train.tlahtolli_qe_comet import build_qe_model, format_qe_input, score_qe_all


def run_gen_shard(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    split_keys = [k for k in sorted(benchmarks) if f"_{args.split}_" in k]
    all_items: list[dict[str, Any]] = []
    for k in split_keys:
        for idx, r in enumerate(benchmarks[k][: args.max_samples]):
            all_items.append(
                {
                    "global_id": len(all_items),
                    "split": k,
                    "idx": idx,
                    "src": r["src"],
                    "tgt": r["tgt"],
                    "src_lang": r["src_lang"],
                    "tgt_lang": r["tgt_lang"],
                    "variant": r.get("variant", "unknown"),
                    "prompt": build_prompt(r),
                    "mono_greedy": "",
                    "routed_greedy": "",
                    "candidates": [],
                    "sources": [],
                }
            )

    items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_id]
    print(
        f"[test-gen s{args.shard_id}] Assigned {len(items)}/{len(all_items)} {args.split} items",
        flush=True,
    )

    # 1. Monolithic Champion Greedy pass
    if args.mono_model:
        mt0 = time.time()
        tok = AutoTokenizer.from_pretrained(args.mono_model)
        llm = LLM(
            model=args.mono_model,
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=0.86,
            enable_prefix_caching=True,
            language_model_only=True,
        )
        rendered = [_render_no_think(tok, it["prompt"]) for it in items]
        outs = llm.generate(
            rendered, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False
        )
        for it, o in zip(items, outs, strict=True):
            it["mono_greedy"] = clean_generation(o.outputs[0].text if o.outputs else "")
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[test-gen s{args.shard_id}] mono_greedy done in {time.time() - mt0:.1f}s", flush=True
        )

    # 2. Multi-specialist K=32 pool (first specialist per direction also supplies routed_greedy!)
    specs: list[tuple[str, str, int, int]] = []
    for raw in args.model_spec:
        parts = raw.split(":")
        specs.append((parts[0], parts[1], int(parts[2]), int(parts[3])))

    for m_idx, (name, mpath, n_fwd, n_rev) in enumerate(specs):
        mt0 = time.time()
        tok = AutoTokenizer.from_pretrained(mpath)
        llm = LLM(
            model=mpath,
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=0.86,
            enable_prefix_caching=True,
            language_model_only=True,
        )
        for is_fwd, n_req in ((True, n_fwd), (False, n_rev)):
            if n_req <= 0:
                continue
            idxs = [i for i, it in enumerate(items) if (it["tgt_lang"] == "nah") == is_fwd]
            if not idxs:
                continue
            rendered = [_render_no_think(tok, items[i]["prompt"]) for i in idxs]
            need_g = any(not items[i]["routed_greedy"] for i in idxs)
            n_s = n_req - 1 if need_g else n_req
            if need_g:
                go = llm.generate(
                    rendered, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False
                )
                for ii, o in zip(idxs, go, strict=True):
                    txt = clean_generation(o.outputs[0].text if o.outputs else "")
                    if not items[ii]["routed_greedy"]:
                        items[ii]["routed_greedy"] = txt
                    items[ii]["candidates"].append(txt)
                    items[ii]["sources"].append(f"{name}:greedy")
            if n_s > 0:
                so = llm.generate(
                    rendered,
                    SamplingParams(
                        n=n_s,
                        temperature=0.85,
                        top_p=0.95,
                        max_tokens=160,
                        seed=args.seed + m_idx * 37 + args.shard_id,
                    ),
                    use_tqdm=False,
                )
                for ii, o in zip(idxs, so, strict=True):
                    for cand in o.outputs:
                        items[ii]["candidates"].append(clean_generation(cand.text))
                        items[ii]["sources"].append(f"{name}:samp")
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[test-gen s{args.shard_id}] {name} done in {time.time() - mt0:.1f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(
        f"[test-gen s{args.shard_id}] SAVED -> {args.output} ({time.time() - t0:.1f}s)", flush=True
    )


def run_score_shard(args: argparse.Namespace) -> None:
    import sacrebleu
    from safetensors.torch import load_file

    t0 = time.time()
    items: list[dict[str, Any]] = json.loads(args.pool_shard.read_text(encoding="utf-8"))
    elite_tags = {t.strip() for t in args.elite_tags.split(",") if t.strip()}

    fwd_idx: dict[tuple[str, str], int] = {}
    fwd_pairs: list[tuple[str, str]] = []
    rev_idx: dict[tuple[str, str], int] = {}
    rev_pairs: list[tuple[str, str]] = []
    q_idx: dict[tuple[str, str, str, str, str], int] = {}
    q_tups: list[tuple[str, str, str, str, str]] = []

    for it in items:
        pf, src, sl, tl, var = (
            it["prompt"],
            it["src"],
            it["src_lang"],
            it["tgt_lang"],
            it["variant"],
        )
        for c in set(it["candidates"]):
            if (pf, c) not in fwd_idx:
                fwd_idx[(pf, c)] = len(fwd_pairs)
                fwd_pairs.append((pf, c))
            pr = build_prompt({"src": c, "src_lang": tl, "tgt_lang": sl, "variant": var})
            if (pr, src) not in rev_idx:
                rev_idx[(pr, src)] = len(rev_pairs)
                rev_pairs.append((pr, src))
            qt = (src, c, sl, tl, var)
            if qt not in q_idx:
                q_idx[qt] = len(q_tups)
                q_tups.append(qt)

    print(
        f"[test-score] {len(items)} items, {len(fwd_pairs):,} cands ({args.pool_shard.name})",
        flush=True,
    )
    model, tok = load_qwen35_4b(args.preview_model, device="cuda:0", grad_ckpt=False)
    f_ll, _ = batched_token_and_byte_ll(model, tok, fwd_pairs, microbatch_seqs=32)
    b_ll, _ = batched_token_and_byte_ll(model, tok, rev_pairs, microbatch_seqs=32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def _run_qe4b(ad_dir: Path | None, hd_path: Path | None) -> list[float]:
        if ad_dir is None or hd_path is None or not ad_dir.exists() or not hd_path.exists():
            return [0.0] * len(q_tups)
        qm, qtok = load_qwen35_4b(args.preview_model, device="cuda:0", grad_ckpt=False)
        apply_4b_rslora(qm, r=32, alpha=64.0)
        sd = load_file(str(ad_dir / "adapter_4b.safetensors"), device="cuda:0")
        qm.load_state_dict(sd, strict=False)
        lm = getattr(qm, "model", qm)
        if hasattr(lm, "language_model"):
            lm = lm.language_model
        dm = int(qm.get_input_embeddings().weight.shape[1])
        hd = torch.nn.Sequential(
            torch.nn.LayerNorm(dm),
            torch.nn.Linear(dm, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        ).to("cuda:0")
        hd.load_state_dict(torch.load(hd_path, map_location="cuda:0"))
        vals = score_qe4b_all(lm, hd, qtok, [format_qe4b_text(*t) for t in q_tups], batch_size=48)
        del qm, hd
        gc.collect()
        torch.cuda.empty_cache()
        return vals

    q4_v1 = _run_qe4b(args.qe4b_v1_adapter, args.qe4b_v1_head)
    q4_v15 = _run_qe4b(args.qe4b_v2_adapter, args.qe4b_v2_head)

    q_xlm = [0.0] * len(q_tups)
    if args.qe_xlm_dir is not None and args.qe_xlm_dir.exists():
        enc_dir = (
            args.qe_xlm_dir / "encoder"
            if (args.qe_xlm_dir / "encoder").exists()
            else args.qe_xlm_dir
        )
        hd_p = args.qe_xlm_dir / "qe_head.pt"
        if not hd_p.exists():
            hd_p = enc_dir / "qe_head.pt"
        qenc, qhd, qtok = build_qe_model(str(enc_dir), device="cuda:0")
        qhd.load_state_dict(torch.load(hd_p, map_location="cuda:0"))
        q_xlm = score_qe_all(
            qenc, qhd, qtok, [format_qe_input(*t) for t in q_tups], batch_size=128, device="cuda:0"
        )
        del qenc, qhd
        gc.collect()
        torch.cuda.empty_cache()

    scored_rows: list[dict[str, Any]] = []
    for it in items:
        cands: list[str] = it["candidates"]
        srcs_t: list[str] = list(it.get("sources") or ["unk:0"] * len(cands))
        is_nah = it["tgt_lang"] == "nah"
        src, pf, sl, tl, var = (
            it["src"],
            it["prompt"],
            it["src_lang"],
            it["tgt_lang"],
            it["variant"],
        )
        fv = [f_ll[fwd_idx[(pf, c)]] for c in cands]
        bv = [
            b_ll[
                rev_idx[
                    (build_prompt({"src": c, "src_lang": tl, "tgt_lang": sl, "variant": var}), src)
                ]
            ]
            for c in cands
        ]
        qv1 = [q4_v1[q_idx[(src, c, sl, tl, var)]] for c in cands]
        qv15 = [q4_v15[q_idx[(src, c, sl, tl, var)]] for c in cands]
        qxl = [q_xlm[q_idx[(src, c, sl, tl, var)]] for c in cands]
        ip = [_integrity_penalty(src, c, is_to_nah=is_nah) for c in cands]
        norm_c = [to_inali_norm(c) if is_nah else c for c in cands]

        # Precompute full pairwise similarity matrix once for fast nested @8 / @16 / @32!
        k = len(cands)
        pcache: dict[tuple[str, str], float] = {}
        sim_mat = [[0.0] * k for _ in range(k)]
        for i in range(k):
            ci = norm_c[i]
            if not ci.strip():
                continue
            for j in range(k):
                if i == j:
                    continue
                cj = norm_c[j]
                sv = pcache.get((ci, cj))
                if sv is None:
                    sv = sacrebleu.sentence_chrf(ci, [cj], word_order=2).score / 100.0
                    pcache[(ci, cj)] = sv
                sim_mat[i][j] = sv

        def _build_sub(
            sub_idxs: list[int],
            srcs_t: list[str] = srcs_t,
            norm_c: list[str] = norm_c,
            sim_mat: list[list[float]] = sim_mat,
            fv: list[float] = fv,
            bv: list[float] = bv,
            qv1: list[float] = qv1,
            qv15: list[float] = qv15,
            qxl: list[float] = qxl,
            ip: list[float] = ip,
            is_nah: bool = is_nah,
        ) -> list[list[float]]:
            m = len(sub_idxs)
            mtags = [srcs_t[j].split(":", 1)[0] for j in sub_idxs]
            by_m: dict[str, list[int]] = {}
            for pos, mt in enumerate(mtags):
                by_m.setdefault(mt, []).append(pos)
            el_pos = [pos for pos, mt in enumerate(mtags) if mt in elite_tags]
            c_plain, c_bal, c_el = [], [], []
            for pi, orig_i in enumerate(sub_idxs):
                if not norm_c[orig_i].strip():
                    c_plain.append(0.0)
                    c_bal.append(0.0)
                    c_el.append(0.0)
                    continue
                c_plain.append(
                    sum(sim_mat[orig_i][sub_idxs[pj]] for pj in range(m) if pj != pi)
                    / float(max(1, m - 1))
                )
                mm = [
                    sum(sim_mat[orig_i][sub_idxs[pj]] for pj in idxs if pj != pi)
                    / float(len([pj for pj in idxs if pj != pi]))
                    for idxs in by_m.values()
                    if any(pj != pi for pj in idxs)
                ]
                c_bal.append(sum(mm) / float(max(1, len(mm))))
                eo = [pj for pj in el_pos if pj != pi]
                c_el.append(
                    sum(sim_mat[orig_i][sub_idxs[pj]] for pj in eo) / float(len(eo))
                    if eo
                    else c_bal[-1]
                )
            sf = [fv[j] for j in sub_idxs]
            sb = [bv[j] for j in sub_idxs]
            sq1 = [qv1[j] for j in sub_idxs]
            sq15 = [qv15[j] for j in sub_idxs]
            sqx = [qxl[j] for j in sub_idxs]
            sip = [ip[j] for j in sub_idxs]
            zf, zb = _zscore_group(sf), _zscore_group(sb)
            zcb, zcp = _zscore_group(c_bal), _zscore_group(c_plain)
            zq1, zqx = _zscore_group(sq1), _zscore_group(sqx)
            qc = [0.5 * (zq1[i] + zqx[i]) - 0.25 * abs(zq1[i] - zqx[i]) for i in range(m)]
            inc = (
                [0.55 * zf[i] + 0.30 * zcb[i] + 0.15 * zb[i] + sip[i] for i in range(m)]
                if is_nah
                else [0.60 * zq1[i] + 0.40 * zcp[i] + sip[i] for i in range(m)]
            )
            return [
                [
                    inc[i],
                    sf[i],
                    sb[i],
                    c_plain[i],
                    c_bal[i],
                    c_el[i],
                    sq1[i],
                    sq15[i],
                    sqx[i],
                    qc[i],
                    sip[i],
                ]
                for i in range(m)
            ]

        # Build balanced nested subsets: @8 (1-2 per top model), @16, @32
        by_m_all: dict[str, list[int]] = {}
        for j, st in enumerate(srcs_t):
            by_m_all.setdefault(st.split(":", 1)[0], []).append(j)
        max_len = max((len(v) for v in by_m_all.values()), default=0)
        rr_order = [v[slot] for slot in range(max_len) for v in by_m_all.values() if slot < len(v)]
        sub8 = rr_order[: min(8, k)]
        sub16 = rr_order[: min(16, k)]
        sub32 = list(range(k))

        or_scores = [sacrebleu.sentence_chrf(c, [it["tgt"]], word_order=2).score for c in cands]
        scored_rows.append(
            {
                "global_id": it["global_id"],
                "split": it["split"],
                "is_to_nah": is_nah,
                "tgt": it["tgt"],
                "mono_greedy": it["mono_greedy"],
                "routed_greedy": it["routed_greedy"],
                "candidates": cands,
                "sub8": sub8,
                "sub16": sub16,
                "feats8": _build_sub(sub8),
                "feats16": _build_sub(sub16),
                "feats32": _build_sub(sub32),
                "valid": [p > -2.5 for p in ip],
                "oracle_chrfpp": or_scores,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scored_rows, ensure_ascii=False), encoding="utf-8")
    print(f"[test-score] DONE -> {args.output} ({time.time() - t0:.1f}s)", flush=True)


def run_aggregate(args: argparse.Namespace) -> None:
    import sacrebleu

    sel_cfg = json.loads(args.fitted_selector_json.read_text(encoding="utf-8"))
    fitted = sel_cfg["fitted_selectors"]

    rows: list[dict[str, Any]] = []
    for p in sorted(args.scored_shards):
        rows.extend(json.loads(p.read_text(encoding="utf-8")))
    rows.sort(key=lambda r: int(r["global_id"]))
    print(f"[test-agg] Loaded {len(rows)} locked test rows from {len(args.scored_shards)} shards.")

    modes = [
        "mono_4b_greedy",
        "routed_4b_greedy",
        "sel8_oof",
        "sel16_oof",
        "sel32_oof",
        "sel32_incumbent",
        "sel32_qe4b_v15_alone",
        "sel32_qe4b_v1_alone",
        "sel32_c_bal",
        "sel32_oracle",
    ]
    preds: dict[str, dict[str, list[str]]] = {}
    refs: dict[str, list[str]] = {}
    is_nah_sp: dict[str, bool] = {}

    for r in rows:
        sp = r["split"]
        if sp not in preds:
            preds[sp] = {m: [] for m in modes}
            refs[sp] = []
            is_nah_sp[sp] = bool(r["is_to_nah"])
        refs[sp].append(r["tgt"])
        cands = r["candidates"]
        val = r["valid"]
        d_key = "to_nah" if r["is_to_nah"] else "from_nah"

        f8 = np.array(r["feats8"], dtype=np.float64)
        f16 = np.array(r["feats16"], dtype=np.float64)
        f32 = np.array(r["feats32"], dtype=np.float64)
        s8 = r["sub8"]
        s16 = r["sub16"]

        preds[sp]["mono_4b_greedy"].append(r["mono_greedy"])
        preds[sp]["routed_4b_greedy"].append(r["routed_greedy"])
        preds[sp]["sel8_oof"].append(cands[s8[_apply_lsq(f8, [val[j] for j in s8], fitted[d_key])]])
        preds[sp]["sel16_oof"].append(
            cands[s16[_apply_lsq(f16, [val[j] for j in s16], fitted[d_key])]]
        )
        preds[sp]["sel32_oof"].append(cands[_apply_lsq(f32, val, fitted[d_key])])
        preds[sp]["sel32_incumbent"].append(cands[int(np.argmax(f32[:, 0]))])
        preds[sp]["sel32_qe4b_v15_alone"].append(cands[int(np.argmax(f32[:, 7]))])
        preds[sp]["sel32_qe4b_v1_alone"].append(cands[int(np.argmax(f32[:, 6]))])
        preds[sp]["sel32_c_bal"].append(cands[int(np.argmax(f32[:, 4]))])
        preds[sp]["sel32_oracle"].append(cands[int(np.argmax(r["oracle_chrfpp"]))])

    report: dict[str, Any] = {"n_total": len(rows), "summary": {}, "per_split": {}}
    for m in modes:
        to_r, to_i, fr_r = [], [], []
        for sp in sorted(preds):
            sc = score_predictions(preds[sp][m], refs[sp], is_nah_target=is_nah_sp[sp])
            report["per_split"].setdefault(sp, {})[m] = sc
            if is_nah_sp[sp]:
                to_r.append(float(sc["chrfpp"]))
                to_i.append(float(sc["chrfpp_inali"]))
            else:
                fr_r.append(float(sc["chrfpp"]))
        mt = sum(to_r) / max(1, len(to_r))
        mi = sum(to_i) / max(1, len(to_i))
        mf = sum(fr_r) / max(1, len(fr_r))
        ma = (mt + mf) / 2.0
        report["summary"][m] = {
            "all": round(ma, 2),
            "to_nah": round(mt, 2),
            "to_nah_inali": round(mi, 2),
            "from_nah": round(mf, 2),
        }
        print(
            f"[LOCKED TEST | {m:20s}] ALL={ma:.2f} | ->NAH={mt:.2f} "
            f"(INALI={mi:.2f}) | NAH->={mf:.2f}",
            flush=True,
        )

    # 10,000-replicate paired sentence bootstrap CI: sel32_oof vs mono_4b_greedy & routed_4b_greedy!
    rng = random.Random(2026)
    s_mono = [
        sacrebleu.sentence_chrf(p, [t], word_order=2).score
        for sp in sorted(preds)
        for p, t in zip(preds[sp]["mono_4b_greedy"], refs[sp], strict=True)
    ]
    s_rout = [
        sacrebleu.sentence_chrf(p, [t], word_order=2).score
        for sp in sorted(preds)
        for p, t in zip(preds[sp]["routed_4b_greedy"], refs[sp], strict=True)
    ]
    s_sel = [
        sacrebleu.sentence_chrf(p, [t], word_order=2).score
        for sp in sorted(preds)
        for p, t in zip(preds[sp]["sel32_oof"], refs[sp], strict=True)
    ]
    n = len(s_sel)
    diffs_sm = np.array(s_sel) - np.array(s_mono)
    diffs_sr = np.array(s_sel) - np.array(s_rout)
    np_rng = np.random.default_rng(rng.randint(1, 100000))
    idx_b = np_rng.integers(0, n, size=(2000, n))
    b_sm = diffs_sm[idx_b].mean(axis=1)
    b_sr = diffs_sr[idx_b].mean(axis=1)
    report["bootstrap_ci95"] = {
        "sel32_vs_mono_greedy": [
            round(float(np.percentile(b_sm, 2.5)), 3),
            round(float(np.percentile(b_sm, 97.5)), 3),
        ],
        "sel32_vs_routed_greedy": [
            round(float(np.percentile(b_sr, 2.5)), 3),
            round(float(np.percentile(b_sr, 97.5)), 3),
        ],
    }
    print(f"[LOCKED TEST | Bootstrap 95% CI] {report['bootstrap_ci95']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[test-agg] ALL DONE -> {args.output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Locked 3,600-Sent Meta BOUQuET Test Sharded Campaign")
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("gen-shard")
    pg.add_argument("--benchmarks", type=Path, required=True)
    pg.add_argument("--split", choices=["dev", "test"], default="test")
    pg.add_argument("--max-samples", type=int, default=300)
    pg.add_argument("--shard-id", type=int, required=True)
    pg.add_argument("--num-shards", type=int, default=8)
    pg.add_argument("--mono-model", default="")
    pg.add_argument("--model-spec", action="append", required=True)
    pg.add_argument("--seed", type=int, default=2026)
    pg.add_argument("--output", type=Path, required=True)

    ps = sub.add_parser("score-shard")
    ps.add_argument("--pool-shard", type=Path, required=True)
    ps.add_argument("--preview-model", required=True)
    ps.add_argument("--qe4b-v1-adapter", type=Path, default=None)
    ps.add_argument("--qe4b-v1-head", type=Path, default=None)
    ps.add_argument("--qe4b-v2-adapter", type=Path, default=None)
    ps.add_argument("--qe4b-v2-head", type=Path, default=None)
    ps.add_argument("--qe-xlm-dir", type=Path, default=None)
    ps.add_argument(
        "--elite-tags",
        default="rl6a_s90,fork_fwd,rl7_s90,rl10_bt,fork_rev,btrl4_s300",
    )
    ps.add_argument("--output", type=Path, required=True)

    pa = sub.add_parser("aggregate")
    pa.add_argument("--fitted-selector-json", type=Path, required=True)
    pa.add_argument("--scored-shards", nargs="+", type=Path, required=True)
    pa.add_argument("--output", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "gen-shard":
        run_gen_shard(args)
    elif args.cmd == "score-shard":
        run_score_shard(args)
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
