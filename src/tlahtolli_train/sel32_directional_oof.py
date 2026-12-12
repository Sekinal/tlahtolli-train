"""SEL32_DIRECTIONAL_OOF: Zero-Dev-Tuning Regularized Directional Stacking (Astra Section 3).

Strictly separates calibration from evaluation:
  1. `gen-calib`: Generates an internal calibration candidate pool (`calib_pool.json`) from
     authentic zero-leakage parallel pairs STRICTLY EXCLUDING `eval_benchmarks.json` (`dev` AND
     `test`) AND `reports/natural_contrasts/key.jsonl`.
  2. `score-and-fit`:
     - Computes all 9 orthogonal features per candidate on BOTH `calib_pool.json` and
       `eval_pool.json` (`f_prev`, `b_prev`, `C_plain`, `C_bal`, `C_elite`, `Q_4B_v1`,
       `Q_4B_v2`, `Q_XLM_L`, `Q_cons`, plus hard integrity guard).
     - Fits SEPARATE nonnegative regularized residual models (`scipy.optimize.lsq_linear`) for
       `->NAH` (anchored on `f_prev + C_bal + RT`) and `NAH->` (anchored on `Q_4B_v1 + MBR`)
       **STRICTLY on `calib_pool.json`** using 5-fold grouped internal CV to select `lambda`!
     - Applies the frozen selector ONCE to `eval_pool.json` (ZERO dev tuning!), reporting
       every single-verifier baseline, directional incumbent, and `SEL_DIRECTIONAL_OOF`!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from tlahtolli_train.cross_stage_selector_vllm import (
    _integrity_penalty,
    _render_no_think,
    _zscore_group,
    batched_token_and_byte_ll,
)
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, load_qwen35_4b
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all
from tlahtolli_train.tlahtolli_qe_comet import build_qe_model, format_qe_input, score_qe_all


def run_gen_calib(args: argparse.Namespace) -> None:
    """Generate internal zero-leakage calibration pool strictly outside dev & test!"""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))
    if args.contrasts_key is not None and args.contrasts_key.exists():
        for ln in args.contrasts_key.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("reference", "same_es_row", "changed_es_row"):
                d = r.get(k) or {}
                for col in ("es_text", "nah_text"):
                    if d.get(col):
                        banned.add(dedup_key(str(d[col])))

    # Also exclude QE training rollouts if provided (strict OOF separation!)
    if args.exclude_jsonl is not None and args.exclude_jsonl.exists():
        for ln in args.exclude_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("src"):
                banned.add(dedup_key(str(r["src"])))
            if r.get("ref"):
                banned.add(dedup_key(str(r["ref"])))

    rng = random.Random(args.seed)
    df = pl.read_parquet(args.pivot_parquet)
    es_rows: list[tuple[str, str, str]] = []
    seen_k: set[str] = set()
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "nhe").strip().lower()
        if len(es) < 22 or len(nah) < 22 or len(es) > 220 or len(nah) > 220:
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned or kn in seen_k:
            continue
        seen_k.add(kn)
        es_rows.append((es, nah, var))
    rng.shuffle(es_rows)
    n_each = args.n_per_dir
    picked_fwd = es_rows[:n_each]
    picked_rev = es_rows[n_each : 2 * n_each]

    items: list[dict[str, Any]] = []
    for idx, (es, nah, var) in enumerate(picked_fwd):
        items.append(
            {
                "split": "calib_es_to_nah",
                "idx": idx,
                "src": es,
                "tgt": nah,
                "src_lang": "es",
                "tgt_lang": "nah",
                "variant": var,
                "prompt": build_prompt(
                    {"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": var}
                ),
                "greedy": "",
                "candidates": [],
                "sources": [],
            }
        )
    for idx, (es, nah, var) in enumerate(picked_rev):
        items.append(
            {
                "split": "calib_nah_to_es",
                "idx": idx,
                "src": nah,
                "tgt": es,
                "src_lang": "nah",
                "tgt_lang": "es",
                "variant": var,
                "prompt": build_prompt(
                    {"src": nah, "src_lang": "nah", "tgt_lang": "es", "variant": var}
                ),
                "greedy": "",
                "candidates": [],
                "sources": [],
            }
        )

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
            rendered = [_render_no_think(tok, items[i]["prompt"]) for i in idxs]
            need_g = any(not items[i]["greedy"] for i in idxs)
            n_s = n_req - 1 if need_g else n_req
            if need_g:
                go = llm.generate(
                    rendered, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False
                )
                for ii, o in zip(idxs, go, strict=True):
                    txt = clean_generation(o.outputs[0].text if o.outputs else "")
                    if not items[ii]["greedy"]:
                        items[ii]["greedy"] = txt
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
                        seed=args.seed + m_idx * 31,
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
        print(f"[calib-pool] {name} done in {time.time() - mt0:.1f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(
        f"[calib-pool] SAVED {len(items)} items -> {args.output} ({time.time() - t0:.1f}s)",
        flush=True,
    )


def _score_pool_features(
    items: list[dict[str, Any]],
    *,
    preview_model: str,
    qe4b_v1_adapter: Path | None,
    qe4b_v1_head: Path | None,
    qe4b_v2_adapter: Path | None,
    qe4b_v2_head: Path | None,
    qe_xlm_dir: Path | None,
    elite_tags: set[str],
    microbatch_seqs: int = 32,
) -> dict[str, Any]:
    """Compute all orthogonal features on a candidate pool in sequential VRAM-safe passes."""
    import sacrebleu
    from safetensors.torch import load_file

    t0 = time.time()
    # 1. Frozen Preview forward + reverse RT log-likelihood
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
        f"[sel32] Scoring {len(fwd_pairs):,} unique cands across {len(items)} items...", flush=True
    )
    model, tok = load_qwen35_4b(preview_model, device="cuda:0", grad_ckpt=False)
    f_ll, _ = batched_token_and_byte_ll(model, tok, fwd_pairs, microbatch_seqs=microbatch_seqs)
    b_ll, _ = batched_token_and_byte_ll(model, tok, rev_pairs, microbatch_seqs=microbatch_seqs)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[sel32] Preview f_prev + b_prev done ({time.time() - t0:.1f}s)", flush=True)

    def _run_qe4b(ad_dir: Path | None, hd_path: Path | None, label: str) -> list[float]:
        if ad_dir is None or hd_path is None or not ad_dir.exists() or not hd_path.exists():
            return [0.0] * len(q_tups)
        qt0 = time.time()
        qm, qtok = load_qwen35_4b(preview_model, device="cuda:0", grad_ckpt=False)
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
        texts = [format_qe4b_text(*t) for t in q_tups]
        vals = score_qe4b_all(lm, hd, qtok, texts, batch_size=48)
        del qm, hd
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[sel32] {label} done ({time.time() - qt0:.1f}s)", flush=True)
        return vals

    q4_v1 = _run_qe4b(qe4b_v1_adapter, qe4b_v1_head, "QE-4B-v1")
    q4_v2 = _run_qe4b(qe4b_v2_adapter, qe4b_v2_head, "QE-4B-v2")

    q_xlm = [0.0] * len(q_tups)
    if qe_xlm_dir is not None and qe_xlm_dir.exists():
        qt0 = time.time()
        enc_dir = qe_xlm_dir / "encoder" if (qe_xlm_dir / "encoder").exists() else qe_xlm_dir
        hd_p = qe_xlm_dir / "qe_head.pt"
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
        print(f"[sel32] QE-XLM-Large done ({time.time() - qt0:.1f}s)", flush=True)

    # Assemble per-item feature tensors
    out_rows: list[dict[str, Any]] = []
    for it in items:
        cands: list[str] = it["candidates"]
        k = len(cands)
        is_nah = it["tgt_lang"] == "nah"
        src, pf, sl, tl, var = (
            it["src"],
            it["prompt"],
            it["src_lang"],
            it["tgt_lang"],
            it["variant"],
        )
        srcs_t = list(it.get("sources") or ["unk:0"] * k)
        mtags = [s.split(":", 1)[0] for s in srcs_t]
        by_m: dict[str, list[int]] = {}
        for j, mt in enumerate(mtags):
            by_m.setdefault(mt, []).append(j)
        el_idxs = [j for j, mt in enumerate(mtags) if mt in elite_tags]

        norm_c = [to_inali_norm(c) if is_nah else c for c in cands]
        pcache: dict[tuple[str, str], float] = {}
        c_plain, c_bal, c_el = [], [], []
        for i in range(k):
            ci = norm_c[i]
            if not ci.strip():
                c_plain.append(0.0)
                c_bal.append(0.0)
                c_el.append(0.0)
                continue
            tot = 0.0
            for j in range(k):
                if i == j:
                    continue
                cj = norm_c[j]
                sv = pcache.get((ci, cj))
                if sv is None:
                    sv = sacrebleu.sentence_chrf(ci, [cj], word_order=2).score / 100.0
                    pcache[(ci, cj)] = sv
                tot += sv
            c_plain.append(tot / float(max(1, k - 1)))
            mm = [
                sum(pcache[(ci, norm_c[j])] for j in idxs if j != i)
                / float(len([j for j in idxs if j != i]))
                for idxs in by_m.values()
                if any(j != i for j in idxs)
            ]
            c_bal.append(sum(mm) / float(max(1, len(mm))))
            eo = [j for j in el_idxs if j != i]
            c_el.append(
                sum(pcache[(ci, norm_c[j])] for j in eo) / float(len(eo)) if eo else c_bal[-1]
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
        qv2 = [q4_v2[q_idx[(src, c, sl, tl, var)]] for c in cands]
        qxl = [q_xlm[q_idx[(src, c, sl, tl, var)]] for c in cands]
        ip = [_integrity_penalty(src, c, is_to_nah=is_nah) for c in cands]

        zf = _zscore_group(fv)
        zb = _zscore_group(bv)
        zcb = _zscore_group(c_bal)
        zcp = _zscore_group(c_plain)
        zq1 = _zscore_group(qv1)
        zqx = _zscore_group(qxl)
        q_cons = [0.5 * (zq1[i] + zqx[i]) - 0.25 * abs(zq1[i] - zqx[i]) for i in range(k)]

        # Exact directional incumbents (Astra Section 3.4!)
        if is_nah:
            inc = [0.55 * zf[i] + 0.30 * zcb[i] + 0.15 * zb[i] + ip[i] for i in range(k)]
        else:
            inc = [0.60 * zq1[i] + 0.40 * zcp[i] + ip[i] for i in range(k)]

        # Reference utility (ONLY used on internal calib pool, NEVER on dev/test fitting!)
        ref = it["tgt"]
        u_ref = []
        for c in cands:
            r_raw = sacrebleu.sentence_chrf(c, [ref], word_order=2).score / 100.0
            if is_nah:
                r_in = (
                    sacrebleu.sentence_chrf(
                        to_inali_norm(c), [to_inali_norm(ref)], word_order=2
                    ).score
                    / 100.0
                )
                u_ref.append(0.75 * r_raw + 0.25 * r_in)
            else:
                u_ref.append(r_raw)

        # Feature vector phi (10 features, index 0 = exact directional incumbent!)
        feats = [
            [
                inc[i],
                fv[i],
                bv[i],
                c_plain[i],
                c_bal[i],
                c_el[i],
                qv1[i],
                qv2[i],
                qxl[i],
                q_cons[i],
                ip[i],
            ]
            for i in range(k)
        ]
        out_rows.append(
            {
                "split": it["split"],
                "is_to_nah": is_nah,
                "greedy": it["greedy"],
                "tgt": ref,
                "candidates": cands,
                "features": feats,
                "utility": u_ref,
                "valid": [p > -2.5 for p in ip],
            }
        )
    return {
        "feature_names": [
            "incumbent",
            "f_prev",
            "b_prev",
            "c_plain",
            "c_bal",
            "c_elite",
            "q_4b_v1",
            "q_4b_v2",
            "q_xlm_l",
            "q_cons",
            "int_pen",
        ],
        "rows": out_rows,
    }


def _fit_lsq_selector(
    feats_list: list[np.ndarray],
    util_list: list[np.ndarray],
    lam: float,
) -> dict[str, Any]:
    """Astra Section 3.4: Nonnegative regularized residual stacking anchored on incumbent."""
    from scipy.optimize import lsq_linear

    xs = []
    ys = []
    for f_arr, u_arr in zip(feats_list, util_list, strict=True):
        xs.append(f_arr - f_arr.mean(axis=0, keepdims=True))
        ys.append(u_arr - u_arr.mean())
    X = np.vstack(xs)
    y = np.concatenate(ys)
    scale = np.clip(X.std(axis=0), 1e-6, None)
    X_s = X / scale
    f_dim = X_s.shape[1]

    inc = X_s[:, 0]
    prior = np.zeros(f_dim, dtype=np.float64)
    prior[0] = max(0.0, float((inc @ y) / (float(inc @ inc) + 1e-8)))

    n_tot = float(X_s.shape[0])
    X_n = X_s / math.sqrt(n_tot)
    y_n = y / math.sqrt(n_tot)
    X_aug = np.vstack([X_n, math.sqrt(lam) * np.eye(f_dim)])
    y_aug = np.concatenate([y_n, math.sqrt(lam) * prior])
    res = lsq_linear(X_aug, y_aug, bounds=(0.0, np.inf))
    return {"weights": res.x.tolist(), "scale": scale.tolist(), "lam": lam}


def _apply_lsq(f_arr: np.ndarray, valid: list[bool], fitted: dict[str, Any]) -> int:
    w = np.array(fitted["weights"], dtype=np.float64)
    sc = np.array(fitted["scale"], dtype=np.float64)
    xc = (f_arr - f_arr.mean(axis=0, keepdims=True)) / sc
    scores = xc @ w
    v_arr = np.array(valid, dtype=bool)
    if v_arr.any():
        scores = np.where(v_arr, scores, -1e9)
    return int(np.argmax(scores))


def run_score_and_fit(args: argparse.Namespace) -> None:
    elite = {t.strip() for t in args.elite_tags.split(",") if t.strip()}
    calib_items = json.loads(args.calib_pool.read_text(encoding="utf-8"))
    eval_items = json.loads(args.eval_pool.read_text(encoding="utf-8"))

    calib_data = _score_pool_features(
        calib_items,
        preview_model=args.preview_model,
        qe4b_v1_adapter=args.qe4b_v1_adapter,
        qe4b_v1_head=args.qe4b_v1_head,
        qe4b_v2_adapter=args.qe4b_v2_adapter,
        qe4b_v2_head=args.qe4b_v2_head,
        qe_xlm_dir=args.qe_xlm_dir,
        elite_tags=elite,
    )
    eval_data = _score_pool_features(
        eval_items,
        preview_model=args.preview_model,
        qe4b_v1_adapter=args.qe4b_v1_adapter,
        qe4b_v1_head=args.qe4b_v1_head,
        qe4b_v2_adapter=args.qe4b_v2_adapter,
        qe4b_v2_head=args.qe4b_v2_head,
        qe_xlm_dir=args.qe_xlm_dir,
        elite_tags=elite,
    )

    # Fit SEPARATE directional selectors STRICTLY on calib_data using 5-fold internal CV!
    fitted_by_dir: dict[str, dict[str, Any]] = {}
    for d_name, is_nah in (("to_nah", True), ("from_nah", False)):
        sub = [r for r in calib_data["rows"] if r["is_to_nah"] == is_nah]
        f_list = [np.array(r["features"], dtype=np.float64) for r in sub]
        u_list = [np.array(r["utility"], dtype=np.float64) for r in sub]
        v_list = [r["valid"] for r in sub]

        best_lam = 0.05
        best_cv = -1.0
        for lam in (0.001, 0.01, 0.05, 0.2, 1.0):
            oof_u = []
            for fold in range(5):
                tr_i = [i for i in range(len(sub)) if i % 5 != fold]
                va_i = [i for i in range(len(sub)) if i % 5 == fold]
                fit_f = _fit_lsq_selector([f_list[i] for i in tr_i], [u_list[i] for i in tr_i], lam)
                for i in va_i:
                    idx_p = _apply_lsq(f_list[i], v_list[i], fit_f)
                    oof_u.append(float(u_list[i][idx_p]))
            mean_u = sum(oof_u) / max(1, len(oof_u))
            print(
                f"[sel32:CV:{d_name}] lam={lam:5.3f} -> internal_OOF_util={mean_u:.4f}", flush=True
            )
            if mean_u > best_cv + 1e-4:
                best_cv = mean_u
                best_lam = lam
        final_fit = _fit_lsq_selector(f_list, u_list, best_lam)
        fitted_by_dir[d_name] = final_fit
        w_str = ", ".join(
            f"{fn}={w:.3f}"
            for fn, w in zip(calib_data["feature_names"], final_fit["weights"], strict=True)
            if w > 1e-4
        )
        print(f"[sel32:FITTED:{d_name}] lam={best_lam} | weights: {w_str}", flush=True)

    # Evaluate FROZEN selectors ONCE on eval_pool!
    sel_names = [
        "greedy",
        "c_plain_mbr",
        "c_bal",
        "f_prev",
        "q_4b_v1",
        "q_4b_v2",
        "q_xlm_l",
        "dir_incumbent",
        "sel_oof_fitted",
        "oracle",
    ]
    preds: dict[str, dict[str, list[str]]] = {}
    refs: dict[str, list[str]] = {}
    is_nah_sp: dict[str, bool] = {}

    for r in eval_data["rows"]:
        sp = r["split"]
        if sp not in preds:
            preds[sp] = {s: [] for s in sel_names}
            refs[sp] = []
            is_nah_sp[sp] = bool(r["is_to_nah"])
        refs[sp].append(r["tgt"])
        cands = r["candidates"]
        fa = np.array(r["features"], dtype=np.float64)
        u = np.array(r["utility"], dtype=np.float64)
        d_key = "to_nah" if r["is_to_nah"] else "from_nah"

        preds[sp]["greedy"].append(r["greedy"])
        preds[sp]["c_plain_mbr"].append(cands[int(np.argmax(fa[:, 3]))])
        preds[sp]["c_bal"].append(cands[int(np.argmax(fa[:, 4]))])
        preds[sp]["f_prev"].append(cands[int(np.argmax(fa[:, 1] + fa[:, 10]))])
        preds[sp]["q_4b_v1"].append(cands[int(np.argmax(fa[:, 6]))])
        preds[sp]["q_4b_v2"].append(cands[int(np.argmax(fa[:, 7]))])
        preds[sp]["q_xlm_l"].append(cands[int(np.argmax(fa[:, 8]))])
        preds[sp]["dir_incumbent"].append(cands[int(np.argmax(fa[:, 0]))])
        preds[sp]["sel_oof_fitted"].append(cands[_apply_lsq(fa, r["valid"], fitted_by_dir[d_key])])
        preds[sp]["oracle"].append(cands[int(np.argmax(u))])

    report: dict[str, Any] = {
        "feature_names": calib_data["feature_names"],
        "fitted_selectors": fitted_by_dir,
        "results": {},
        "per_split": {},
    }
    for sel in sel_names:
        to_r, to_i, fr_r = [], [], []
        am = 0.0
        for sp in sorted(preds):
            sc = score_predictions(preds[sp][sel], refs[sp], is_nah_target=is_nah_sp[sp])
            report["per_split"].setdefault(sp, {})[sel] = sc
            if is_nah_sp[sp]:
                to_r.append(float(sc["chrfpp"]))
                to_i.append(float(sc["chrfpp_inali"]))
                if sp == "americasnlp2021_dev_es_to_nah":
                    am = float(sc["chrf_wo0"])
            else:
                fr_r.append(float(sc["chrfpp"]))
        mt = sum(to_r) / max(1, len(to_r))
        mi = sum(to_i) / max(1, len(to_i))
        mf = sum(fr_r) / max(1, len(fr_r))
        ma = (mt + mf) / 2.0
        report["results"][sel] = {
            "all": round(ma, 2),
            "to_nah": round(mt, 2),
            "to_nah_inali": round(mi, 2),
            "from_nah": round(mf, 2),
            "amnlp_chrf": round(am, 2),
        }
        print(
            f"[SEL32:{sel:15s}] ALL={ma:.2f} | ->NAH={mt:.2f} (INALI={mi:.2f}) "
            f"| NAH->={mf:.2f} | AMNLP={am:.2f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sel32] ALL DONE -> {args.output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="SEL32_DIRECTIONAL_OOF Calibration & Reranking")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("gen-calib")
    pc.add_argument("--pivot-parquet", type=Path, required=True)
    pc.add_argument("--benchmarks", type=Path, required=True)
    pc.add_argument("--contrasts-key", type=Path, default=None)
    pc.add_argument("--exclude-jsonl", type=Path, default=None)
    pc.add_argument("--model-spec", action="append", required=True)
    pc.add_argument("--n-per-dir", type=int, default=600)
    pc.add_argument("--seed", type=int, default=9901)
    pc.add_argument("--output", type=Path, required=True)

    pf = sub.add_parser("score-and-fit")
    pf.add_argument("--calib-pool", type=Path, required=True)
    pf.add_argument("--eval-pool", type=Path, required=True)
    pf.add_argument("--preview-model", required=True)
    pf.add_argument("--qe4b-v1-adapter", type=Path, default=None)
    pf.add_argument("--qe4b-v1-head", type=Path, default=None)
    pf.add_argument("--qe4b-v2-adapter", type=Path, default=None)
    pf.add_argument("--qe4b-v2-head", type=Path, default=None)
    pf.add_argument("--qe-xlm-dir", type=Path, default=None)
    pf.add_argument(
        "--elite-tags",
        default="rl6a_s90,fork_fwd,rl7_s90,rl10_bt,fork_rev,btrl4_s300",
    )
    pf.add_argument("--output", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "gen-calib":
        run_gen_calib(args)
    else:
        run_score_and_fit(args)


if __name__ == "__main__":
    main()
