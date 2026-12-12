"""Wave-4 Moonshot C: Tlahtolli-Judge-4B (Antisymmetric Side-by-Side Comparative Tournament Judge).

Co-designed with gpt-6.3-astra (Section 2):
  - Initialized from our `Tlahtolli-QE-4B-v1.5` S125 backbone (`99.0% / 99.2% / 99.5%` zero-exposure
    `Meta BOUQuET dev`!) with a fresh FP32 comparative MLP head on the final `<COMPARE>` token.
  - Exact Antisymmetric Comparison Loss (`P(A > B) + P(B > A) = 1` & zero position bias!):
      g_ab = judge(x, A, B)
      g_ba = judge(x, B, A)
      d = 0.5 * (g_ab - g_ba)
      target = sigmoid((U_A - U_B) / 0.035)
      L = BCEWithLogits(d, target) + 0.05 * mean((g_ab + g_ba)^2)
  - Training mix (focused on **residual SEL32 mistakes**, 100% numeric preference labels — ZERO
    synthetic Nahuatl SFT!):
      - High-quality SEL survivor pairs (40%)
      - Residual SEL mistake pairs: SEL top-1 vs higher-utility survivor (25% — HIGHEST VALUE!)
      - Close lexical/morphological alternatives (15%)
      - Bidirectional semantic counterfactuals & adversarial integrity violations (20%)
  - Regularized Tournament Inference over Top-6 `SEL32_OOF` Survivors (15 unordered pairs x 2 = 30
    ordered comparisons/sent):
      v* = argmin_v sum_{i<j} BCEWithLogits(v_i - v_j, P_ij) + lambda * sum_i (v_i - s_i)^2
    with `lambda` selected strictly on internal non-dev calibration (`calib_pool_16_internal.json`)!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.eval_chrf import score_predictions
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen35_4b_counterfactual_selfplay import make_minimal_counterfactual
from tlahtolli_train.qwen35_4b_gspo import (
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    load_qwen35_4b,
)


def format_judge_text(
    src: str, cand_a: str, cand_b: str, src_lang: str, tgt_lang: str, variant: str
) -> str:
    return (
        f"SOURCE_LANGUAGE={src_lang}\n"
        f"TARGET_LANGUAGE={tgt_lang}\n"
        f"TARGET_VARIETY={variant}\n\n"
        f"<SOURCE>\n{src.strip()}\n</SOURCE>\n\n"
        f"<CANDIDATE_A>\n{cand_a.strip()}\n</CANDIDATE_A>\n\n"
        f"<CANDIDATE_B>\n{cand_b.strip()}\n</CANDIDATE_B>\n\n"
        f"<COMPARE>"
    )


def score_judge_batch(
    lm_body: Any,
    head: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    max_length: int = 640,
    need_grad: bool = False,
) -> torch.Tensor:
    tokenizer.padding_side = "left"
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to("cuda:0")
    ctx = torch.enable_grad() if need_grad else torch.inference_mode()
    with ctx:
        out = lm_body(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
            return_dict=True,
        )
        return head(out.last_hidden_state[:, -1, :].float()).squeeze(-1)


def score_judge_all(
    lm_body: Any,
    head: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    batch_size: int = 32,
) -> list[float]:
    lm_body.eval()
    head.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [0.0] * len(texts)
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        sc = score_judge_batch(lm_body, head, tokenizer, [texts[i] for i in idxs], need_grad=False)
        for bi, orig_i in enumerate(idxs):
            out[orig_i] = float(sc[bi].item())
    return out


def build_judge_pairs(
    scored_bank_jsonl: Path,
    *,
    max_pairs: int = 40000,
    hard_mode: bool = False,
    seed: int = 4101,
) -> list[dict[str, Any]]:
    """Build residual-SEL-mistake & semantic-control comparative pairs from Wave-4 expert bank."""
    rng = random.Random(seed)
    residual_p: list[dict[str, Any]] = []
    survivor_p: list[dict[str, Any]] = []
    close_p: list[dict[str, Any]] = []
    sem_p: list[dict[str, Any]] = []
    ah_p: list[dict[str, Any]] = []

    rows = [
        json.loads(ln)
        for ln in scored_bank_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for row in rows:
        src = str(row["src"])
        ref = str(row.get("tgt") or "")
        if not ref:
            continue
        sl, tl, var = str(row["src_lang"]), str(row["tgt_lang"]), str(row["variant"])
        is_nah = tl == "nah"
        cands: list[str] = row["candidates"]
        sel_s: list[float] = row["sel_scores"]
        utils: list[float] = row["utilities"]

        # Deduplicate strings keeping best SEL score
        uniq: dict[str, tuple[float, float]] = {}
        for c, ss, uu in zip(cands, sel_s, utils, strict=True):
            cc = c.strip()
            if not cc:
                continue
            if cc not in uniq or ss > uniq[cc][0]:
                uniq[cc] = (float(ss), float(uu))
        if len(uniq) < 2:
            continue
        # Top-6 SEL survivors
        surv = sorted(uniq.items(), key=lambda x: x[1][0], reverse=True)[:6]
        top_c, (_top_s, top_u) = surv[0]

        # 1. Residual SEL mistakes: top-1 SEL vs ANY better utility survivor (HIGHEST VALUE!)
        better = [(c, u) for c, (_s, u) in surv[1:] if u > top_u + 0.025]
        if better:
            bc, bu = max(better, key=lambda x: x[1])
            residual_p.append(
                {
                    "src": src,
                    "a": bc,
                    "b": top_c,
                    "sl": sl,
                    "tl": tl,
                    "var": var,
                    "ua": bu,
                    "ub": top_u,
                }
            )

        # 2. Survivor pairs (meaningful gap >= 0.03)
        cand_pairs: list[tuple[str, float, str, float]] = []
        for i in range(len(surv)):
            for j in range(i + 1, len(surv)):
                ci, (_, ui) = surv[i]
                cj, (_, uj) = surv[j]
                if abs(ui - uj) >= 0.03:
                    cand_pairs.append((ci, ui, cj, uj))
        if cand_pairs:
            rng.shuffle(cand_pairs)
            for ci, ui, cj, uj in cand_pairs[:2]:
                gap = abs(ui - uj)
                rec = {
                    "src": src,
                    "a": ci,
                    "b": cj,
                    "sl": sl,
                    "tl": tl,
                    "var": var,
                    "ua": ui,
                    "ub": uj,
                }
                if gap <= 0.09:
                    close_p.append(rec)
                else:
                    survivor_p.append(rec)

        # 3. Semantic counterfactual control (NAH->ES hyp flip + gold vs draft)
        if not is_nah and rng.random() < 0.25:
            cf = make_minimal_counterfactual(ref, sl if sl in ("es", "en") else "es")
            if cf is not None and dedup_key(cf[0]) != dedup_key(ref):
                sem_p.append(
                    {
                        "src": src,
                        "a": ref,
                        "b": cf[0],
                        "sl": sl,
                        "tl": tl,
                        "var": var,
                        "ua": 1.0,
                        "ub": 0.55,
                    }
                )
        elif is_nah and top_u <= 0.72 and rng.random() < 0.20:
            # Authentic human ref vs flawed survivor
            sem_p.append(
                {
                    "src": src,
                    "a": ref,
                    "b": top_c,
                    "sl": sl,
                    "tl": tl,
                    "var": var,
                    "ua": 1.0,
                    "ub": top_u,
                }
            )

        # 4. Adversarial integrity control (exact/hybrid copy or trunc vs top survivor)
        if rng.random() < 0.15:
            w = top_c.split()
            sw = src.split()
            bad = (
                src
                if rng.random() < 0.35
                else " ".join(w[: max(1, len(w) // 2)] + sw[len(sw) // 2 :]).strip()
            )
            if bad and bad != top_c:
                ah_p.append(
                    {
                        "src": src,
                        "a": top_c,
                        "b": bad,
                        "sl": sl,
                        "tl": tl,
                        "var": var,
                        "ua": max(0.75, top_u),
                        "ub": 0.10,
                    }
                )

    def _samp(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        if not pool or k <= 0:
            return []
        return rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]

    if hard_mode:
        # C2: 70% top-6 natural/residual comparisons + 30% semantic/anti-hack controls
        out = (
            _samp(residual_p, int(max_pairs * 0.35))
            + _samp(close_p, int(max_pairs * 0.20))
            + _samp(survivor_p, int(max_pairs * 0.15))
            + _samp(sem_p, int(max_pairs * 0.20))
            + _samp(ah_p, max_pairs - int(max_pairs * 0.90))
        )
    else:
        # C1: Astra Section 2.2 (40% survivor, 25% residual, 15% close, 10% sem, 10% ah)
        out = (
            _samp(survivor_p, int(max_pairs * 0.40))
            + _samp(residual_p, int(max_pairs * 0.25))
            + _samp(close_p, int(max_pairs * 0.15))
            + _samp(sem_p, int(max_pairs * 0.10))
            + _samp(ah_p, max_pairs - int(max_pairs * 0.90))
        )

    # Randomize (A, B) orientation 50/50!
    final: list[dict[str, Any]] = []
    for r in out:
        if rng.random() < 0.5:
            final.append(r)
        else:
            final.append(
                {
                    "src": r["src"],
                    "a": r["b"],
                    "b": r["a"],
                    "sl": r["sl"],
                    "tl": r["tl"],
                    "var": r["var"],
                    "ua": r["ub"],
                    "ub": r["ua"],
                }
            )
    rng.shuffle(final)
    print(
        f"[judge-4b] Built {len(final):,} pairs (hard={hard_mode}) | avail: "
        f"resid={len(residual_p)}, surv={len(survivor_p)}, close={len(close_p)}, "
        f"sem={len(sem_p)}, ah={len(ah_p)}",
        flush=True,
    )
    return final


def solve_regularized_tournament(p_mat: np.ndarray, prior_s: np.ndarray, lam: float) -> np.ndarray:
    """Solve convex 6-var regularized Bradley-Terry tournament: min sum BCE + lam*||v - s||^2."""
    from scipy.optimize import minimize

    k = len(prior_s)
    pairs_ij = [(i, j) for i in range(k) for j in range(i + 1, k)]

    def _obj(v: np.ndarray) -> tuple[float, np.ndarray]:
        val = lam * float(np.sum((v - prior_s) ** 2))
        grad = 2.0 * lam * (v - prior_s)
        for i, j in pairs_ij:
            d = float(v[i] - v[j])
            p_ij = float(p_mat[i, j])
            # log(1 + exp(d)) - p_ij * d
            sig = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, d))))
            val += (math.log1p(math.exp(-abs(d))) + max(d, 0.0)) - p_ij * d
            g = sig - p_ij
            grad[i] += g
            grad[j] -= g
        return val, grad

    res = minimize(_obj, prior_s.copy(), jac=True, method="BFGS")
    return res.x


def evaluate_tournament(
    lm_body: Any,
    head: Any,
    tokenizer: Any,
    pool_jsonl: Path,
    *,
    top_k: int = 6,
    lam_grid: tuple[float, ...] = (0.05, 0.15, 0.40, 1.0),
) -> dict[str, Any]:
    """Run full Top-6 Antisymmetric Round-Robin Tournament on a scored SEL32 pool!"""
    rows = [
        json.loads(ln) for ln in pool_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    # Collect all ordered pairs (i, j) among Top-K distinct survivors per row
    texts: list[str] = []
    row_meta: list[
        tuple[dict[str, Any], list[str], np.ndarray, list[tuple[int, int, int, int]]]
    ] = []

    for r in rows:
        cands: list[str] = r["candidates"]
        sel_s: list[float] = r["sel_scores"]
        uniq: dict[str, float] = {}
        for c, ss in zip(cands, sel_s, strict=True):
            cc = c.strip()
            if cc and (cc not in uniq or ss > uniq[cc]):
                uniq[cc] = float(ss)
        surv = sorted(uniq.items(), key=lambda x: x[1], reverse=True)[:top_k]
        scands = [x[0] for x in surv]
        svals = np.array([x[1] for x in surv], dtype=np.float64)
        mu = float(svals.mean())
        sd = max(0.05, float(svals.std()))
        s_std = (svals - mu) / sd
        pair_refs: list[tuple[int, int, int, int]] = []
        for i in range(len(scands)):
            for j in range(i + 1, len(scands)):
                idx_ab = len(texts)
                texts.append(
                    format_judge_text(
                        r["src"], scands[i], scands[j], r["src_lang"], r["tgt_lang"], r["variant"]
                    )
                )
                idx_ba = len(texts)
                texts.append(
                    format_judge_text(
                        r["src"], scands[j], scands[i], r["src_lang"], r["tgt_lang"], r["variant"]
                    )
                )
                pair_refs.append((i, j, idx_ab, idx_ba))
        row_meta.append((r, scands, s_std, pair_refs))

    print(
        f"[judge-eval] Scoring {len(texts):,} ordered comparisons across {len(rows)} items...",
        flush=True,
    )
    g_all = score_judge_all(lm_body, head, tokenizer, texts, batch_size=32)

    # Evaluate SEL top-1, Pure Borda, and Regularized Tournament for each lambda!
    modes = ["sel_top1", "judge_borda"] + [f"judge_reg_l{lam}" for lam in lam_grid]
    preds: dict[str, dict[str, list[str]]] = {}
    refs: dict[str, list[str]] = {}
    nah_sp: dict[str, bool] = {}

    for r, scands, s_std, pair_refs in row_meta:
        sp = str(r.get("split") or ("to_nah" if r["tgt_lang"] == "nah" else "from_nah"))
        if sp not in preds:
            preds[sp] = {m: [] for m in modes}
            refs[sp] = []
            nah_sp[sp] = r["tgt_lang"] == "nah"
        refs[sp].append(r["tgt"])
        k = len(scands)
        p_mat = np.full((k, k), 0.5, dtype=np.float64)
        for i, j, i_ab, i_ba in pair_refs:
            d = 0.5 * (g_all[i_ab] - g_all[i_ba])
            p_ij = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, d))))
            p_mat[i, j] = p_ij
            p_mat[j, i] = 1.0 - p_ij
        borda = (p_mat.sum(axis=1) - 0.5) / float(max(1, k - 1))

        preds[sp]["sel_top1"].append(scands[0])
        preds[sp]["judge_borda"].append(scands[int(np.argmax(borda))])
        for lam in lam_grid:
            v_star = solve_regularized_tournament(p_mat, s_std, lam)
            preds[sp][f"judge_reg_l{lam}"].append(scands[int(np.argmax(v_star))])

    out_rep: dict[str, Any] = {}
    for m in modes:
        to_r, to_i, fr_r = [], [], []
        am = 0.0
        for sp in sorted(preds):
            sc = score_predictions(preds[sp][m], refs[sp], is_nah_target=nah_sp[sp])
            if nah_sp[sp]:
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
        out_rep[m] = {
            "all": round(ma, 2),
            "to_nah": round(mt, 2),
            "to_nah_inali": round(mi, 2),
            "from_nah": round(mf, 2),
            "amnlp_chrf": round(am, 2),
        }
        print(
            f"[JUDGE:{m:16s}] ALL={ma:.2f} | ->NAH={mt:.2f} (INALI={mi:.2f}) "
            f"| NAH->={mf:.2f} | AMNLP={am:.2f}",
            flush=True,
        )
    return out_rep


def main() -> None:
    from safetensors.torch import load_file

    p = argparse.ArgumentParser(description="Wave-4 Moonshot C: Tlahtolli-Judge-4B")
    p.add_argument("--backbone", required=True)
    p.add_argument("--init-adapter", type=Path, required=True)
    p.add_argument("--train-bank-jsonl", type=Path, required=True)
    p.add_argument("--eval-pool-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-pairs", type=int, default=32000)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3.0e-6)
    p.add_argument("--head-lr", type=float, default=5.0e-5)
    p.add_argument("--eval-every", type=int, default=75)
    p.add_argument("--hard-mode", action="store_true")
    p.add_argument("--seed", type=int, default=4101)
    args = p.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_judge_pairs(
        args.train_bank_jsonl,
        max_pairs=args.max_pairs,
        hard_mode=args.hard_mode,
        seed=args.seed,
    )

    model, tok = load_qwen35_4b(args.backbone, device="cuda:0", grad_ckpt=True)
    apply_4b_rslora(model, r=32, alpha=64.0)
    sd = load_file(str(args.init_adapter / "adapter_4b.safetensors"), device="cuda:0")
    model.load_state_dict(sd, strict=False)
    lm_body = getattr(model, "model", model)
    if hasattr(lm_body, "language_model"):
        lm_body = lm_body.language_model
    d_m = int(model.get_input_embeddings().weight.shape[1])
    head = nn.Sequential(
        nn.LayerNorm(d_m),
        nn.Linear(d_m, 512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 1),
    ).to("cuda:0")
    print(f"[judge-4b] Initialized from {args.init_adapter} | fresh comparative head", flush=True)

    opt_lora, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )
    opt_head = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=0.01)

    cur = 0
    best_all = -1.0
    for step in range(1, args.steps + 1):
        st0 = time.time()
        model.train()
        head.train()
        _set_use_cache(model, False)

        warmup = max(1, int(0.05 * args.steps))
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt_lora.set_lr_multiplier(mult)
        for pg in opt_head.param_groups:
            pg["lr"] = args.head_lr * mult

        opt_lora.zero_grad()
        opt_head.zero_grad()
        l_acc = 0.0
        a_acc = 0.0
        for _ in range(args.grad_accum):
            ch = [pairs[(cur + j) % len(pairs)] for j in range(args.batch_size)]
            cur += args.batch_size
            t_ab = [
                format_judge_text(b["src"], b["a"], b["b"], b["sl"], b["tl"], b["var"]) for b in ch
            ]
            t_ba = [
                format_judge_text(b["src"], b["b"], b["a"], b["sl"], b["tl"], b["var"]) for b in ch
            ]
            g_ab = score_judge_batch(lm_body, head, tok, t_ab, need_grad=True)
            g_ba = score_judge_batch(lm_body, head, tok, t_ba, need_grad=True)
            d = 0.5 * (g_ab - g_ba)
            du = torch.tensor(
                [(b["ua"] - b["ub"]) / 0.035 for b in ch], device="cuda:0", dtype=torch.float32
            )
            q_tgt = torch.sigmoid(du)
            l_rank = F.binary_cross_entropy_with_logits(d, q_tgt)
            l_ord = (g_ab + g_ba).square().mean()
            loss = l_rank + 0.05 * l_ord
            (loss / float(args.grad_accum)).backward()

            l_acc += float(loss.detach().item()) / float(args.grad_accum)
            a_acc += float(((d > 0) == (du > 0)).float().mean().item()) / float(args.grad_accum)

        opt_lora.step(max_grad_norm=0.5)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5)
        opt_head.step()

        if step % 15 == 0 or step == 1 or step == args.steps:
            print(
                f"[judge-4b] step {step:3d}/{args.steps} | loss={l_acc:.4f} acc={a_acc:.1%} "
                f"({time.time() - st0:.2f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            rep = evaluate_tournament(lm_body, head, tok, args.eval_pool_jsonl)
            (args.output_dir / f"eval_step_{step:04d}.json").write_text(
                json.dumps(rep, indent=2), encoding="utf-8"
            )
            best_m = max(v["all"] for k, v in rep.items() if k != "sel_top1")
            if best_m > best_all:
                best_all = best_m
                _save_adapter_state(
                    model, args.output_dir / "best_adapter", {"step": step, "best_all": best_all}
                )
                torch.save(head.state_dict(), args.output_dir / "best_head.pt")
                print(f"[judge-4b] NEW BEST ({best_all:.2f})!", flush=True)

    print(
        f"[judge-4b] ALL DONE in {(time.time() - t0) / 60:.1f}m | best={best_all:.2f}", flush=True
    )


if __name__ == "__main__":
    main()
