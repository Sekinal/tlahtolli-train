"""Wave-4 Combined Showcase: Tlahtolli-Synth-4B + SEL36 + OOF-Calibrated Tlahtolli-Judge-4B.

Strictly zero-dev-tuning evaluation:
  1. Uses `Tlahtolli-Synth-4B` (`vLLM`) to generate `K_synth = 4` fused candidates from MMR Top-4
     drafts on BOTH `calib_scored_16.jsonl` (1,200 non-dev internal items) and `dev_scored_32.jsonl`
     (2,100 zero-leakage dev items).
  2. Appends those 4 fused candidates to each item (`K -> K+4`) and re-scores the expanded pool
     with our exact frozen `SEL32_OOF` scorer (`f_prev, b_prev, QE-4B v1, QE-4B-v1.5, QE-XLM-L,
     C_plain, C_bal, C_elite, Q_cons, int_pen`).
  3. Runs our Antisymmetric `Tlahtolli-Judge-4B` (`C1`) Top-6 Tournament on BOTH `calib` and `dev`,
     calibrating separate directional regularization weights `lambda_to_nah` & `lambda_from_nah`
     **STRICTLY on `calib`** (ZERO dev tuning!) and applying them ONCE to `dev`!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from tlahtolli_train.cross_stage_selector_vllm import _render_no_think
from tlahtolli_train.eval_chrf import clean_generation, score_predictions
from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, load_qwen35_4b
from tlahtolli_train.sel32_directional_oof import _score_pool_features
from tlahtolli_train.tlahtolli_judge_4b import (
    format_judge_text,
    score_judge_all,
    solve_regularized_tournament,
)
from tlahtolli_train.tlahtolli_synth_4b import format_synth_prompt, select_mmr_drafts
from tlahtolli_train.wave4_score_bank import _apply_frozen_sel_scores


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _expand_with_synth(
    rows: list[dict[str, Any]],
    synth_model: str,
    *,
    k_synth: int = 4,
    seed: int = 4401,
) -> list[dict[str, Any]]:
    """Generate `k_synth` fused candidates (1 greedy + k-1 sampled) from MMR Top-4 via vLLM."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    prompts: list[str] = []
    for r in rows:
        mmr4 = select_mmr_drafts(
            r["candidates"], r["sel_scores"], is_to_nah=(r["tgt_lang"] == "nah"), n_select=4
        )
        prompts.append(format_synth_prompt(r["prompt"], mmr4))

    tok = AutoTokenizer.from_pretrained(synth_model)
    rendered = [_render_no_think(tok, pr) for pr in prompts]
    llm = LLM(
        model=synth_model,
        dtype="bfloat16",
        max_model_len=896,
        gpu_memory_utilization=0.86,
        enable_prefix_caching=True,
        language_model_only=True,
    )
    g_outs = llm.generate(rendered, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)
    s_outs = (
        llm.generate(
            rendered,
            SamplingParams(n=k_synth - 1, temperature=0.60, top_p=0.92, max_tokens=160, seed=seed),
            use_tqdm=False,
        )
        if k_synth > 1
        else None
    )
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    expanded: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        rec = dict(r)
        cands = list(r["candidates"])
        srcs = list(r.get("sources") or ["unk:0"] * len(cands))
        g_txt = clean_generation(g_outs[i].outputs[0].text if g_outs[i].outputs else "")
        rec["synth_greedy"] = g_txt
        cands.append(g_txt)
        srcs.append("synth4b:greedy")
        if s_outs is not None:
            for cand in s_outs[i].outputs:
                cands.append(clean_generation(cand.text))
                srcs.append("synth4b:samp")
        rec["candidates"] = cands
        rec["sources"] = srcs
        expanded.append(rec)
    print(
        f"[w4-showcase] Synth-4B expanded {len(rows)} rows (+{k_synth} fused cands) in "
        f"{time.time() - t0:.1f}s",
        flush=True,
    )
    return expanded


def _rescore_sel(
    rows: list[dict[str, Any]],
    *,
    sel_cfg: dict[str, Any],
    preview_model: str,
    qe4b_v1_adapter: Path,
    qe4b_v1_head: Path,
    qe4b_v15_adapter: Path,
    qe4b_v15_head: Path,
    qe_xlm_dir: Path,
) -> list[dict[str, Any]]:
    elite = {
        "rl11_mono",
        "fork_fwd",
        "fork_rev",
        "rl7_s90",
        "rl7_tri",
        "rl6a_fwd",
        "rl6b_rev",
        "bt_s300",
        "synth4b",
    }
    feat = _score_pool_features(
        rows,
        preview_model=preview_model,
        qe4b_v1_adapter=qe4b_v1_adapter,
        qe4b_v1_head=qe4b_v1_head,
        qe4b_v2_adapter=qe4b_v15_adapter,
        qe4b_v2_head=qe4b_v15_head,
        qe_xlm_dir=qe_xlm_dir,
        elite_tags=elite,
    )
    fitted = sel_cfg["fitted_selectors"]
    out: list[dict[str, Any]] = []
    for r, frow in zip(rows, feat["rows"], strict=True):
        is_nah = bool(frow["is_to_nah"])
        f_arr = np.array(frow["features"], dtype=np.float64)
        valid = [bool(v) for v in frow["valid"]]
        sc = _apply_frozen_sel_scores(
            f_arr, valid, fitted["to_nah"] if is_nah else fitted["from_nah"]
        )
        rec = dict(r)
        rec["sel_scores"] = sc
        rec["valid"] = valid
        out.append(rec)
    return out


def _score_judge_matrices(
    rows: list[dict[str, Any]],
    lm_body: Any,
    head: Any,
    tokenizer: Any,
    *,
    top_k: int = 6,
) -> list[tuple[list[str], np.ndarray, np.ndarray]]:
    """Compute Top-K survivors, standardized SEL prior, and antisymmetric pairwise `P` matrix."""
    texts: list[str] = []
    meta: list[tuple[list[str], np.ndarray, list[tuple[int, int, int, int]]]] = []
    for r in rows:
        uniq: dict[str, float] = {}
        for c, s in zip(r["candidates"], r["sel_scores"], strict=True):
            cc = c.strip()
            if cc and (cc not in uniq or s > uniq[cc]):
                uniq[cc] = float(s)
        surv = sorted(uniq.items(), key=lambda x: x[1], reverse=True)[:top_k]
        scands = [x[0] for x in surv]
        svals = np.array([x[1] for x in surv], dtype=np.float64)
        sd = max(0.05, float(svals.std()))
        s_std = (svals - float(svals.mean())) / sd
        prefs: list[tuple[int, int, int, int]] = []
        for i in range(len(scands)):
            for j in range(i + 1, len(scands)):
                i_ab = len(texts)
                texts.append(
                    format_judge_text(
                        r["src"], scands[i], scands[j], r["src_lang"], r["tgt_lang"], r["variant"]
                    )
                )
                i_ba = len(texts)
                texts.append(
                    format_judge_text(
                        r["src"], scands[j], scands[i], r["src_lang"], r["tgt_lang"], r["variant"]
                    )
                )
                prefs.append((i, j, i_ab, i_ba))
        meta.append((scands, s_std, prefs))

    g_all = score_judge_all(lm_body, head, tokenizer, texts, batch_size=16)
    mats: list[tuple[list[str], np.ndarray, np.ndarray]] = []
    for scands, s_std, prefs in meta:
        k = len(scands)
        p_mat = np.full((k, k), 0.5, dtype=np.float64)
        for i, j, i_ab, i_ba in prefs:
            d = 0.5 * (g_all[i_ab] - g_all[i_ba])
            p_ij = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, d))))
            p_mat[i, j] = p_ij
            p_mat[j, i] = 1.0 - p_ij
        mats.append((scands, s_std, p_mat))
    return mats


def _eval_preds_by_split(rows: list[dict[str, Any]], preds: list[str]) -> dict[str, float]:
    by_sp: dict[str, tuple[list[str], list[str], bool]] = {}
    for r, pr in zip(rows, preds, strict=True):
        sp = str(r.get("split") or ("to_nah" if r["tgt_lang"] == "nah" else "from_nah"))
        if sp not in by_sp:
            by_sp[sp] = ([], [], r["tgt_lang"] == "nah")
        by_sp[sp][0].append(pr)
        by_sp[sp][1].append(r["tgt"])
    to_r, to_i, fr_r = [], [], []
    am = 0.0
    for sp in sorted(by_sp):
        ps, rs, is_nah = by_sp[sp]
        sc = score_predictions(ps, rs, is_nah_target=is_nah)
        if is_nah:
            to_r.append(float(sc["chrfpp"]))
            to_i.append(float(sc["chrfpp_inali"]))
            if sp == "americasnlp2021_dev_es_to_nah":
                am = float(sc["chrf_wo0"])
        else:
            fr_r.append(float(sc["chrfpp"]))
    mt = sum(to_r) / max(1, len(to_r)) if to_r else 0.0
    mi = sum(to_i) / max(1, len(to_i)) if to_i else 0.0
    mf = sum(fr_r) / max(1, len(fr_r)) if fr_r else 0.0
    return {
        "all": round((mt + mf) / 2.0, 2),
        "to_nah": round(mt, 2),
        "to_nah_inali": round(mi, 2),
        "from_nah": round(mf, 2),
        "amnlp_chrf": round(am, 2),
    }


def main() -> None:
    from safetensors.torch import load_file

    p = argparse.ArgumentParser(description="Wave-4 Combined Synth + SEL36 + OOF Judge Showcase")
    p.add_argument("--calib-jsonl", type=Path, required=True)
    p.add_argument("--dev-jsonl", type=Path, required=True)
    p.add_argument("--synth-model", required=True)
    p.add_argument("--selector-json", type=Path, required=True)
    p.add_argument("--preview-model", required=True)
    p.add_argument("--qe4b-v1-adapter", type=Path, required=True)
    p.add_argument("--qe4b-v1-head", type=Path, required=True)
    p.add_argument("--qe4b-v15-adapter", type=Path, required=True)
    p.add_argument("--qe4b-v15-head", type=Path, required=True)
    p.add_argument("--qe-xlm-dir", type=Path, required=True)
    p.add_argument("--judge-adapter", type=Path, required=True)
    p.add_argument("--judge-head", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--stage", choices=["expand", "score-judge", "all"], default="all")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    calib_exp_p = args.work_dir / "calib_exp.jsonl"
    dev_exp_p = args.work_dir / "dev_exp.jsonl"

    if args.stage in ("expand", "all"):
        calib_base = _load_jsonl(args.calib_jsonl)
        dev_base = _load_jsonl(args.dev_jsonl)
        calib_exp = _expand_with_synth(calib_base, args.synth_model, k_synth=4, seed=4401)
        dev_exp = _expand_with_synth(dev_base, args.synth_model, k_synth=4, seed=4402)
        calib_exp_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in calib_exp) + "\n",
            encoding="utf-8",
        )
        dev_exp_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_exp) + "\n",
            encoding="utf-8",
        )
        print(f"[w4-showcase] Stage expand done in {(time.time() - t0) / 60:.1f}m", flush=True)
        if args.stage == "expand":
            return

    sel_cfg = json.loads(args.selector_json.read_text(encoding="utf-8"))
    calib_base = _load_jsonl(args.calib_jsonl)
    dev_base = _load_jsonl(args.dev_jsonl)
    calib_exp = _load_jsonl(calib_exp_p)
    dev_exp = _load_jsonl(dev_exp_p)

    # 2. Re-score expanded pools with frozen SEL32_OOF
    calib_s = _rescore_sel(
        calib_exp,
        sel_cfg=sel_cfg,
        preview_model=args.preview_model,
        qe4b_v1_adapter=args.qe4b_v1_adapter,
        qe4b_v1_head=args.qe4b_v1_head,
        qe4b_v15_adapter=args.qe4b_v15_adapter,
        qe4b_v15_head=args.qe4b_v15_head,
        qe_xlm_dir=args.qe_xlm_dir,
    )
    dev_s = _rescore_sel(
        dev_exp,
        sel_cfg=sel_cfg,
        preview_model=args.preview_model,
        qe4b_v1_adapter=args.qe4b_v1_adapter,
        qe4b_v1_head=args.qe4b_v1_head,
        qe4b_v15_adapter=args.qe4b_v15_adapter,
        qe4b_v15_head=args.qe4b_v15_head,
        qe_xlm_dir=args.qe_xlm_dir,
    )

    # 3. Load Champion Tlahtolli-Judge-4B (C1) and score Top-6 matrices on BOTH base & expanded!
    jm, jtok = load_qwen35_4b(args.preview_model, device="cuda:0", grad_ckpt=False)
    apply_4b_rslora(jm, r=32, alpha=64.0)
    sd = load_file(str(args.judge_adapter / "adapter_4b.safetensors"), device="cuda:0")
    jm.load_state_dict(sd, strict=False)
    lm_body = getattr(jm, "model", jm)
    if hasattr(lm_body, "language_model"):
        lm_body = lm_body.language_model
    dm = int(jm.get_input_embeddings().weight.shape[1])
    head = nn.Sequential(
        nn.LayerNorm(dm),
        nn.Linear(dm, 512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 1),
    ).to("cuda:0")
    head.load_state_dict(torch.load(args.judge_head, map_location="cuda:0"))

    calib_mats_base = _score_judge_matrices(calib_base, lm_body, head, jtok, top_k=6)
    dev_mats_base = _score_judge_matrices(dev_base, lm_body, head, jtok, top_k=6)
    calib_mats_exp = _score_judge_matrices(calib_s, lm_body, head, jtok, top_k=6)
    dev_mats_exp = _score_judge_matrices(dev_s, lm_body, head, jtok, top_k=6)

    lam_grid = (0.15, 0.40, 0.80, 1.50, 3.00, 6.00)

    def _calibrate_and_apply(
        c_rows: list[dict[str, Any]],
        c_mats: list[tuple[list[str], np.ndarray, np.ndarray]],
        d_rows: list[dict[str, Any]],
        d_mats: list[tuple[list[str], np.ndarray, np.ndarray]],
    ) -> dict[str, Any]:
        # Fit directional lambda STRICTLY on internal calib pool!
        best_lam = {"to_nah": 1.0, "from_nah": 1.0}
        for is_nah, dkey in ((True, "to_nah"), (False, "from_nah")):
            best_sc = -1.0
            for lam in lam_grid:
                ps, rs = [], []
                for r, (scands, s_std, p_mat) in zip(c_rows, c_mats, strict=True):
                    if (r["tgt_lang"] == "nah") != is_nah:
                        continue
                    v = solve_regularized_tournament(p_mat, s_std, lam)
                    ps.append(scands[int(np.argmax(v))])
                    rs.append(r["tgt"])
                sc = float(score_predictions(ps, rs, is_nah_target=is_nah)["chrfpp"])
                if sc > best_sc:
                    best_sc = sc
                    best_lam[dkey] = lam

        # Apply frozen OOF directional lambda ONCE to dev!
        dev_preds: list[str] = []
        for r, (scands, s_std, p_mat) in zip(d_rows, d_mats, strict=True):
            lam = best_lam["to_nah"] if r["tgt_lang"] == "nah" else best_lam["from_nah"]
            v = solve_regularized_tournament(p_mat, s_std, lam)
            dev_preds.append(scands[int(np.argmax(v))])
        return {
            "calib_selected_lambda": best_lam,
            "dev_metrics": _eval_preds_by_split(d_rows, dev_preds),
        }

    report: dict[str, Any] = {
        "synth_greedy_dev": _eval_preds_by_split(dev_s, [r["synth_greedy"] for r in dev_s]),
        "sel32_base_dev": _eval_preds_by_split(dev_base, [m[0][0] for m in dev_mats_base]),
        "sel36_plus_synth_dev": _eval_preds_by_split(dev_s, [m[0][0] for m in dev_mats_exp]),
        "sel32_plus_judge_oof": _calibrate_and_apply(
            calib_base, calib_mats_base, dev_base, dev_mats_base
        ),
        "sel36_synth_plus_judge_oof": _calibrate_and_apply(
            calib_s, calib_mats_exp, dev_s, dev_mats_exp
        ),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[w4-showcase] FINAL REPORT:\n{json.dumps(report, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
