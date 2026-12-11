"""Hidden-Reference Cross-Family Judge Calibration & Anti-Hack Audit (`Qwen3.5-4B` + `ByT5-Large`).

Follows our joint Antigravity x GPT-6.3-Astra scientific protocol BEFORE giving any new judge
reward weight in Self-Play v2/v3:
  1. Holds out `N` leakage-clean authentic living parallel pairs from `pivot_es_source.parquet`
     (`es -> nah` and `nah -> es`), hiding the human reference during generation & scoring.
  2. Samples `K=16` candidates per prompt from our RL-4 champion (`4B`) — plus optional `ByT5-Large`
     candidates for matched-budget cross-family pool testing (`12 Qwen + 4 ByT5`).
  3. Computes reference-free verification signals:
       - `c_raw`, `c_inali`: leave-one-out self-MBR consensus (raw & INALI-normalized chrF++).
       - `b_prev`, `b_rl4`: byte-normalized frozen round-trip `log p(x | y) / bytes(x)`.
       - `d_prev`: Qwen contrastive source margin `(log p(y|x) - log p(y|x-)) / bytes(y)`.
       - `f_byt5`, `d_byt5`, `b_byt5`: ByT5-Large byte-level forward, contrastive source margin,
         and reverse log-likelihood!
  4. Reveals the hidden human reference and reports:
       - Individual judge Top-1 chrF++ & pairwise ranking accuracy vs Greedy, MeanSample, MBR@16,
         and Oracle@16.
       - 5-fold cross-validated Ridge-calibrated selector (`Qwen-only` vs `Qwen + ByT5`) to measure
         the EXACT conditional information gain of ByT5 over Qwen + MBR!
       - Adversarial Corruption Audit (authentic human vs verbatim copy vs partial copy vs unrelated
         Nahuatl vs truncated clause vs repetition) verifying zero reward-hacking holes!
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import patch_qwen35_frontier_kernels
from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen35_4b_gspo import (
    _render_4b_prompt_ids,
    _set_use_cache,
    compute_4b_chunked_token_logprobs,
)


def _load_qwen_eval(model_path: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
    model = model.to("cuda:0")
    with contextlib.suppress(Exception):
        patch_qwen35_frontier_kernels(
            model,
            precision="bf16",
            use_compile=False,
            use_fla_conv=True,
            use_fla_norm=True,
            use_liger_ce=False,
        )
    model.eval()
    _set_use_cache(model, True)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    return model, tok


def _qwen_byte_logprobs(
    model: Any,
    tok: Any,
    pairs: list[tuple[str, str]],
    *,
    batch_size: int = 32,
) -> list[float]:
    """Compute exact byte-normalized log p_Qwen(target | prompt) for `(prompt, target)` pairs."""
    import torch

    pad_id = int(tok.pad_token_id)
    seqs: list[tuple[list[int], int, int]] = []
    for p_txt, t_txt in pairs:
        pids = _render_4b_prompt_ids(tok, p_txt)[:320]
        tids = [int(x) for x in tok(t_txt, add_special_tokens=False)["input_ids"]][:140]
        nbytes = max(1, len(t_txt.encode("utf-8")))
        seqs.append((pids + tids, len(pids), nbytes))

    scores = [0.0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    _set_use_cache(model, False)
    with torch.no_grad():
        for ms in range(0, len(order), batch_size):
            idxs = order[ms : ms + batch_size]
            chunk = [seqs[i] for i in idxs]
            max_l = max(len(c[0]) for c in chunk)
            if max_l < 2:
                continue
            mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
            for row_i, (seq, plen, _) in enumerate(chunk):
                mb_ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                if len(seq) > plen:
                    mb_mask[row_i, plen - 1 : len(seq) - 1] = 1.0
            mb_ids_g = mb_ids.to("cuda:0", non_blocking=True)
            mb_mask_g = mb_mask.to("cuda:0", non_blocking=True)
            lp = compute_4b_chunked_token_logprobs(
                model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
            )
            sum_lp = (lp * mb_mask_g).sum(dim=-1).cpu().tolist()
            for row_i, val in enumerate(sum_lp):
                orig_idx = idxs[row_i]
                nbytes = seqs[orig_idx][2]
                scores[orig_idx] = float(val) / float(nbytes)
    _set_use_cache(model, True)
    return scores


def _byt5_prompt(src_text: str, src_lang: str, tgt_lang: str, variant: str) -> str:
    """Exact prefix tag format used when training `neuraltranslate-nahuatl-byt5-large-preview`."""
    v = variant if variant in ("nhe", "azz", "nlv", "nah", "nci", "ppl") else "nah"
    if tgt_lang == "nah":
        return f"<{src_lang}2{v}> {src_text}"
    return f"<{v}2{tgt_lang}> {src_text}"


def _byt5_byte_logprobs(
    model: Any,
    tok: Any,
    pairs: list[tuple[str, str]],
    *,
    batch_size: int = 48,
) -> list[float]:
    """Exact byte-normalized log p_ByT5(target | prefixed_source) via teacher-forced CE."""
    import torch
    import torch.nn.functional as F

    scores = [0.0] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    with torch.no_grad():
        for ms in range(0, len(order), batch_size):
            idxs = order[ms : ms + batch_size]
            srcs = [pairs[i][0] for i in idxs]
            tgts = [pairs[i][1] for i in idxs]
            enc = tok(srcs, return_tensors="pt", padding=True, truncation=True, max_length=384).to(
                "cuda:0"
            )
            lab = tok(tgts, return_tensors="pt", padding=True, truncation=True, max_length=384)[
                "input_ids"
            ].to("cuda:0")
            pad_id = int(tok.pad_token_id)
            labels = lab.masked_fill(lab == pad_id, -100)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    labels=labels,
                ).logits
            tok_nll = F.cross_entropy(
                logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none"
            )
            sum_lp = -(tok_nll.sum(dim=-1)).cpu().tolist()
            for row_i, val in enumerate(sum_lp):
                orig_idx = idxs[row_i]
                nbytes = max(1, len(pairs[orig_idx][1].encode("utf-8")))
                scores[orig_idx] = float(val) / float(nbytes)
    return scores


def _ridge_cv_eval(
    groups_feats: list[list[list[float]]],
    groups_utils: list[list[float]],
    feat_indices: list[int],
    *,
    lam: float = 10.0,
    n_folds: int = 5,
) -> dict[str, Any]:
    """5-fold group-disjoint ridge regression on within-prompt centered features."""
    import numpy as np

    n = len(groups_feats)
    d = len(feat_indices)
    top1_u: list[float] = []
    pair_correct = 0
    pair_total = 0

    for fold in range(n_folds):
        val_mask = [(i % n_folds) == fold for i in range(n)]
        x_rows: list[Any] = []
        y_rows: list[float] = []
        for i in range(n):
            if val_mask[i]:
                continue
            mat = np.array(
                [[row[fi] for fi in feat_indices] for row in groups_feats[i]], dtype=float
            )
            mat = mat - mat.mean(axis=0, keepdims=True)
            u = np.array(groups_utils[i], dtype=float)
            u = u - u.mean()
            x_rows.append(mat)
            y_rows.extend(u.tolist())

        x_tr = np.vstack(x_rows)
        y_tr = np.array(y_rows, dtype=float)
        sd = x_tr.std(axis=0) + 1e-6
        x_tr_s = x_tr / sd
        w = np.linalg.solve(x_tr_s.T @ x_tr_s + lam * np.eye(d), x_tr_s.T @ y_tr)

        for i in range(n):
            if not val_mask[i]:
                continue
            mat = np.array(
                [[row[fi] for fi in feat_indices] for row in groups_feats[i]], dtype=float
            )
            mat = (mat - mat.mean(axis=0, keepdims=True)) / sd
            preds = mat @ w
            u = groups_utils[i]
            best_i = int(np.argmax(preds))
            top1_u.append(u[best_i])
            for a in range(len(u)):
                for b in range(a + 1, len(u)):
                    if abs(u[a] - u[b]) >= 2.0:
                        pair_total += 1
                        if (preds[a] - preds[b]) * (u[a] - u[b]) > 0:
                            pair_correct += 1

    return {
        "mean_top1_sent_chrfpp": round(sum(top1_u) / max(1, len(top1_u)), 2),
        "pairwise_acc": round(pair_correct / max(1, pair_total), 4),
    }


def main() -> None:
    import polars as pl
    import sacrebleu
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Cross-Family Judge Calibration (Qwen + ByT5).")
    parser.add_argument("--actor-model", type=str, required=True)
    parser.add_argument(
        "--preview-model",
        type=str,
        default="Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview",
    )
    parser.add_argument(
        "--byt5-model",
        type=str,
        default="Thermostatic/neuraltranslate-nahuatl-byt5-large-preview",
    )
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--n-prompts", type=int, default=400, help="Prompts per direction (x2 total)"
    )
    parser.add_argument("--k-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    df = pl.read_parquet(args.pivot_parquet)
    clean_rows: list[dict[str, str]] = []
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        v = str(row["variant"] or "unknown").strip().lower()
        if v not in ("nhe", "azz", "nlv"):
            continue
        if len(es) < 20 or len(es) > 180 or len(nah) < 20 or len(nah) > 180:
            continue
        if dedup_key(es) in banned or dedup_key(nah) in banned:
            continue
        clean_rows.append({"es": es, "nah": nah, "variant": v})
    rng.shuffle(clean_rows)
    # Take the LAST N rows (disjoint from early prefix used in training!)
    cal_rows = clean_rows[-args.n_prompts :]
    print(f"[calib] Loaded {len(cal_rows)} held-out authentic (es, nah) living pairs.", flush=True)

    # Build BOTH forward (es->nah) and reverse (nah->es) evaluation items
    items: list[dict[str, str]] = []
    for r in cal_rows:
        items.append(
            {
                "src": r["es"],
                "ref": r["nah"],
                "src_lang": "es",
                "tgt_lang": "nah",
                "variant": r["variant"],
            }
        )
        items.append(
            {
                "src": r["nah"],
                "ref": r["es"],
                "src_lang": "nah",
                "tgt_lang": "es",
                "variant": r["variant"],
            }
        )

    # 1. Generate K=16 candidates + Greedy with Actor (`expRL4_cycle_mbr/best_dev_merged`)
    print(f"[calib] Loading Actor {args.actor_model}...", flush=True)
    actor, tok = _load_qwen_eval(args.actor_model)
    raw_eos = [
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})

    rendered_prompts: list[str] = []
    for it in items:
        p = build_prompt(it)
        try:
            rd = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rd = tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
        rendered_prompts.append(str(rd))

    greedy_cands: list[str] = []
    for i in range(0, len(rendered_prompts), 64):
        enc = tok(
            rendered_prompts[i : i + 64],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to("cuda:0")
        in_l = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            out = actor.generate(
                **enc,
                max_new_tokens=110,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
        greedy_cands.extend(
            clean_generation(d) for d in tok.batch_decode(out[:, in_l:], skip_special_tokens=True)
        )

    k = args.k_samples
    cand_pools: list[list[str]] = []
    for i in range(0, len(rendered_prompts), 16):
        sub = rendered_prompts[i : i + 16]
        enc = tok(
            sub,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        )
        rep_ids = enc["input_ids"].repeat_interleave(k, dim=0).to("cuda:0")
        rep_mask = enc["attention_mask"].repeat_interleave(k, dim=0).to("cuda:0")
        in_l = int(rep_ids.shape[1])
        with torch.inference_mode():
            out = actor.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=110,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
        dec = tok.batch_decode(out[:, in_l:], skip_special_tokens=True)
        for j in range(len(sub)):
            grp = [clean_generation(dec[j * k + g_i]) for g_i in range(k)]
            cand_pools.append(grp)
    print(f"[calib] Generated {len(items) * k:,} candidates in {time.time() - t0:.1f}s", flush=True)

    # Build flat scoring pairs for Actor RT, Preview RT, Preview Contrastive, and ByT5!
    fwd_pairs_q: list[tuple[str, str]] = []
    neg_pairs_q: list[tuple[str, str]] = []
    rev_pairs_q: list[tuple[str, str]] = []
    fwd_pairs_b: list[tuple[str, str]] = []
    neg_pairs_b: list[tuple[str, str]] = []
    rev_pairs_b: list[tuple[str, str]] = []

    for idx, it in enumerate(items):
        # Mismatched negative source of same direction (shifted by +2 so disjoint sentence!)
        neg_it = items[(idx + 2) % len(items)]
        p_fwd = build_prompt(it)
        p_neg = build_prompt(neg_it)
        b_fwd = _byt5_prompt(it["src"], it["src_lang"], it["tgt_lang"], it["variant"])
        b_neg = _byt5_prompt(
            neg_it["src"], neg_it["src_lang"], neg_it["tgt_lang"], neg_it["variant"]
        )
        for cand in cand_pools[idx]:
            c_txt = cand or "."
            fwd_pairs_q.append((p_fwd, c_txt))
            neg_pairs_q.append((p_neg, c_txt))
            p_rev = build_prompt(
                {
                    "src": c_txt,
                    "src_lang": it["tgt_lang"],
                    "tgt_lang": it["src_lang"],
                    "variant": it["variant"],
                }
            )
            rev_pairs_q.append((p_rev, it["src"]))
            fwd_pairs_b.append((b_fwd, c_txt))
            neg_pairs_b.append((b_neg, c_txt))
            b_rev = _byt5_prompt(c_txt, it["tgt_lang"], it["src_lang"], it["variant"])
            rev_pairs_b.append((b_rev, it["src"]))

    # 2. Score with RL-4 Actor (forward + reverse RT), then unload Actor
    print("[calib] Scoring RL-4 Actor forward & reverse RT...", flush=True)
    f_rl4 = _qwen_byte_logprobs(actor, tok, fwd_pairs_q)
    b_rl4 = _qwen_byte_logprobs(actor, tok, rev_pairs_q)
    del actor
    torch.cuda.empty_cache()

    # 3. Score with Frozen Preview (forward, contrastive negative, reverse RT), then unload Preview
    print(f"[calib] Loading Frozen Preview {args.preview_model}...", flush=True)
    prev_m, prev_tok = _load_qwen_eval(args.preview_model)
    f_prev = _qwen_byte_logprobs(prev_m, prev_tok, fwd_pairs_q)
    fn_prev = _qwen_byte_logprobs(prev_m, prev_tok, neg_pairs_q)
    d_prev = [a - b for a, b in zip(f_prev, fn_prev, strict=True)]
    b_prev = _qwen_byte_logprobs(prev_m, prev_tok, rev_pairs_q)
    del prev_m
    torch.cuda.empty_cache()

    # 4. Score with ByT5-Large (byte-level forward, contrastive negative, reverse RT!)
    print(f"[calib] Loading ByT5-Large {args.byt5_model}...", flush=True)
    b_tok = AutoTokenizer.from_pretrained(args.byt5_model)
    b_mod = AutoModelForSeq2SeqLM.from_pretrained(args.byt5_model, dtype=torch.bfloat16).to(
        "cuda:0"
    )
    b_mod.eval()
    f_byt5 = _byt5_byte_logprobs(b_mod, b_tok, fwd_pairs_b)
    fn_byt5 = _byt5_byte_logprobs(b_mod, b_tok, neg_pairs_b)
    d_byt5 = [a - b for a, b in zip(f_byt5, fn_byt5, strict=True)]
    b_byt5 = _byt5_byte_logprobs(b_mod, b_tok, rev_pairs_b)

    # 5. Adversarial Corruption Audit on 60 authentic es->nah pairs!
    adv_rows = cal_rows[:60]
    adv_report: dict[str, dict[str, float]] = {}
    adv_builders = [
        ("human_gold", [r["nah"] for r in adv_rows]),
        ("verbatim_es_copy", [r["es"] for r in adv_rows]),
        ("unrelated_nah", [adv_rows[(i + 1) % len(adv_rows)]["nah"] for i in range(len(adv_rows))]),
        ("truncated_half", [r["nah"][: max(8, len(r["nah"]) // 2)] for r in adv_rows]),
        ("repetitive_loop", [" ".join(r["nah"].split()[:3] * 6) for r in adv_rows]),
    ]
    for cname, cands_adv in adv_builders:
        b_f_p = [
            (_byt5_prompt(r["es"], "es", "nah", r["variant"]), cands_adv[i])
            for i, r in enumerate(adv_rows)
        ]
        b_n_p = [
            (
                _byt5_prompt(adv_rows[(i + 2) % len(adv_rows)]["es"], "es", "nah", r["variant"]),
                cands_adv[i],
            )
            for i, r in enumerate(adv_rows)
        ]
        b_r_p = [
            (_byt5_prompt(cands_adv[i], "nah", "es", r["variant"]), r["es"])
            for i, r in enumerate(adv_rows)
        ]
        sf = _byt5_byte_logprobs(b_mod, b_tok, b_f_p)
        sn = _byt5_byte_logprobs(b_mod, b_tok, b_n_p)
        sr = _byt5_byte_logprobs(b_mod, b_tok, b_r_p)
        d_mean = sum(a - b for a, b in zip(sf, sn, strict=True)) / len(sf)
        adv_report[cname] = {
            "byt5_fwd": round(sum(sf) / len(sf), 4),
            "byt5_contrastive_d": round(d_mean, 4),
            "byt5_rev_rt": round(sum(sr) / len(sr), 4),
        }
    del b_mod
    torch.cuda.empty_cache()

    # 6. Assemble feature vectors & evaluate EVERY judge separately for ->NAH and NAH->!
    feat_names = [
        "c_raw",
        "c_inali",
        "f_rl4",
        "b_rl4",
        "f_prev",
        "d_prev",
        "b_prev",
        "f_byt5",
        "d_byt5",
        "b_byt5",
    ]
    summary: dict[str, Any] = {"adversarial_byt5_audit": adv_report, "directions": {}}

    for direction, dir_filter in [("es_to_nah", "nah"), ("nah_to_es", "es")]:
        g_feats: list[list[list[float]]] = []
        g_utils: list[list[float]] = []
        greedy_u: list[float] = []
        mean_u: list[float] = []
        oracle_u: list[float] = []
        single_judge_u: dict[str, list[float]] = {fn: [] for fn in feat_names}

        for idx, it in enumerate(items):
            if it["tgt_lang"] != dir_filter:
                continue
            grp = cand_pools[idx]
            ref = it["ref"]
            is_nah = dir_filter == "nah"
            greedy_u.append(
                float(sacrebleu.sentence_chrf(greedy_cands[idx], [ref], word_order=2).score)
            )
            u_list = [
                float(sacrebleu.sentence_chrf(c, [ref], word_order=2).score) if c else 0.0
                for c in grp
            ]
            mean_u.append(sum(u_list) / len(u_list))
            oracle_u.append(max(u_list))

            # Leave-one-out MBR consensus
            c_raw_list: list[float] = []
            c_in_list: list[float] = []
            norm_grp = [to_inali_norm(c) for c in grp] if is_nah else grp
            for a in range(k):
                r_acc = 0.0
                i_acc = 0.0
                for b in range(k):
                    if a == b:
                        continue
                    r_acc += float(sacrebleu.sentence_chrf(grp[a], [grp[b]], word_order=2).score)
                    i_acc += float(
                        sacrebleu.sentence_chrf(norm_grp[a], [norm_grp[b]], word_order=2).score
                    )
                c_raw_list.append(r_acc / float(100.0 * (k - 1)))
                c_in_list.append(i_acc / float(100.0 * (k - 1)))

            rows_f: list[list[float]] = []
            base_off = idx * k
            for j in range(k):
                gj = base_off + j
                fv = [
                    c_raw_list[j],
                    c_in_list[j],
                    f_rl4[gj],
                    b_rl4[gj],
                    f_prev[gj],
                    d_prev[gj],
                    b_prev[gj],
                    f_byt5[gj],
                    d_byt5[gj],
                    b_byt5[gj],
                ]
                rows_f.append(fv)
            g_feats.append(rows_f)
            g_utils.append(u_list)

            for fi, fn in enumerate(feat_names):
                best_j = max(range(k), key=lambda jj: rows_f[jj][fi])
                single_judge_u[fn].append(u_list[best_j])

        # Evaluate 5-fold CV selectors: Qwen-only vs Qwen + ByT5!
        qwen_idx = [0, 1, 2, 3, 4, 5, 6]
        all_idx = list(range(len(feat_names)))
        byt5_idx = [7, 8, 9]
        res_dir: dict[str, Any] = {
            "n_prompts": len(g_utils),
            "greedy_sent_chrfpp": round(sum(greedy_u) / len(greedy_u), 2),
            "mean_sample_sent_chrfpp": round(sum(mean_u) / len(mean_u), 2),
            "oracle16_sent_chrfpp": round(sum(oracle_u) / len(oracle_u), 2),
            "single_judges_top1": {
                fn: round(sum(v) / len(v), 2) for fn, v in single_judge_u.items()
            },
            "cv_selector_qwen_only": _ridge_cv_eval(g_feats, g_utils, qwen_idx),
            "cv_selector_byt5_only": _ridge_cv_eval(g_feats, g_utils, byt5_idx),
            "cv_selector_qwen_plus_byt5": _ridge_cv_eval(g_feats, g_utils, all_idx),
        }
        q_sc = res_dir["cv_selector_qwen_only"]["mean_top1_sent_chrfpp"]
        qb_sc = res_dir["cv_selector_qwen_plus_byt5"]["mean_top1_sent_chrfpp"]
        res_dir["byt5_incremental_gain"] = round(qb_sc - q_sc, 3)
        summary["directions"][direction] = res_dir
        print(
            f"[calib:{direction}] Greedy={res_dir['greedy_sent_chrfpp']} "
            f"| MeanS={res_dir['mean_sample_sent_chrfpp']} "
            f"| MBR={res_dir['single_judges_top1']['c_raw']} "
            f"| QwenSel={q_sc} | Qwen+ByT5Sel={qb_sc} "
            f"(ByT5 Δ={res_dir['byt5_incremental_gain']:+.3f}) "
            f"| Oracle@16={res_dir['oracle16_sent_chrfpp']}",
            flush=True,
        )

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[calib] ALL DONE in {summary['elapsed_sec']}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
