"""Wave-2 Priority #1: Multi-Specialist vLLM Pool + Cross-Stage Human-Prior Verifier (`f_prev`).

Implements Astra's exact Bayesian Cross-Stage Verification discovery:
  Under KL-regularized RL, log pi_RL(y|x) = log pi_0(y|x) + R(y,x)/beta - log Z(x).
  Generating diverse candidates from our Wave-1 specialist population (RL6A_FWD, RL7_TRI,
  RL4_S80, BT_PREVIEW, BT_RL4S80, RL6B_REV, REV_ON_BT, Preview) via vLLM 0.30.0 (~15s for
  the full 2,100-sentence dev suite!) and reranking them with **Frozen Pre-RL `Preview`**
  (`f_prev = mean token log p_0(y|x)`) + reverse `b_prev` + consensus `c_raw / c_inali` +
  integrity filters extracts massive zero-oracle gains without double-counting RL quirks!

Includes:
  1. `audit`: Runs Astra's Adversarial Anti-Hack Audit on Frozen Pre-RL `Preview` itself
     (exact source copy, 40% truncation, 70% truncation, repeated clause, unrelated target).
  2. `generate`: Uses vLLM 0.30.0 (`language_model_only=True`) to generate `n_per_model`
     candidates (including 1 greedy candidate for the primary generator) for any benchmark
     or calibration file, saving compact JSONL pools.
  3. `rerank`: Scores every unique candidate in the pool with Frozen Pre-RL `Preview`
     (`f_prev` token-normalized & byte-normalized + `b_prev` reverse RT), consensus
     (`c_raw`, `c_inali`), and integrity guards; evaluates ALL 4 matched zero-oracle
     conditions (`Greedy`, `MBR`, `f_prev`, `f_prev+MBR+RT`, `Oracle@K`) on full 14-split
     zero-leakage `dev`!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch

from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen4_gspo import _alpha_words, _norm_cmp
from tlahtolli_train.qwen35_4b_gspo import (
    _render_4b_prompt_ids,
    _set_use_cache,
    compute_4b_chunked_token_logprobs,
    load_qwen35_4b,
)


def _render_no_think(tokenizer: Any, prompt: str) -> str:
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def _integrity_penalty(src: str, cand: str, *, is_to_nah: bool) -> float:
    """Zero-oracle integrity guard against empty, copy-through, truncation, or repetition loops."""
    c = cand.strip()
    if len(c) < 3:
        return -5.0
    pen = 0.0
    ratio = len(c) / float(max(1, len(src)))
    # Mild smooth penalty outside plausible length band (calibrated conservatively)
    if ratio < 0.35:
        pen -= 2.5 * (0.35 - ratio)
    elif ratio > 2.6:
        pen -= 0.8 * min(2.0, ratio - 2.6)

    words = _alpha_words(c)
    if len(words) >= 6:
        uniq_ratio = len(set(words)) / float(len(words))
        if uniq_ratio < 0.50:
            pen -= 3.0 * (0.50 - uniq_ratio)

    # Check exact or near-exact source copy (exempt short words & numbers)
    src_words = {_norm_cmp(w) for w in _alpha_words(src) if len(w) >= 5}
    if src_words and len(words) >= 3:
        overlap = sum(1 for w in words if _norm_cmp(w) in src_words) / float(len(words))
        thresh = 0.45 if is_to_nah else 0.55
        if overlap > thresh:
            pen -= 4.0 * (overlap - thresh)

    # Check repeated 3-gram loop
    if len(words) >= 9:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        rep_frac = 1.0 - (len(set(trigrams)) / float(max(1, len(trigrams))))
        if rep_frac > 0.30:
            pen -= 3.0 * (rep_frac - 0.30)

    # Number preservation check (exact digits in source)
    src_nums = set(re.findall(r"\b\d+\b", src))
    if src_nums:
        cand_nums = set(re.findall(r"\b\d+\b", c))
        missing = len(src_nums - cand_nums)
        if missing > 0:
            pen -= 0.25 * missing
    return pen


def batched_token_and_byte_ll(
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    *,
    microbatch_seqs: int = 32,
) -> tuple[list[float], list[float]]:
    """Compute `(mean_tok_ll, mean_byte_ll)` for `(user_prompt, completion)` pairs."""
    model.eval()
    _set_use_cache(model, False)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    seqs: list[tuple[list[int], int, int]] = []
    for p_txt, c_txt in pairs:
        pids = _render_4b_prompt_ids(tokenizer, p_txt)[:360]
        cids = [int(x) for x in tokenizer(c_txt, add_special_tokens=False)["input_ids"]][:160]
        if cids:
            cids.append(eos_id)
        nbytes = max(1, len(c_txt.encode("utf-8")))
        seqs.append((pids + cids, len(pids), nbytes))

    tok_lls = [-8.0] * len(seqs)
    byte_lls = [-8.0] * len(seqs)

    # Sort by length for tight batching, then scatter back!
    order = sorted(range(len(seqs)), key=lambda idx: len(seqs[idx][0]))
    with torch.inference_mode():
        for start in range(0, len(order), microbatch_seqs):
            idxs = order[start : start + microbatch_seqs]
            chunk = [seqs[i] for i in idxs]
            max_l = max(len(c[0]) for c in chunk)
            if max_l < 2:
                continue
            mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
            for bi, (seq, plen, _) in enumerate(chunk):
                mb_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                if len(seq) > plen:
                    mb_mask[bi, plen - 1 : len(seq) - 1] = 1.0
            mb_ids_g = mb_ids.to("cuda", non_blocking=True)
            mb_mask_g = mb_mask.to("cuda", non_blocking=True)
            lp = compute_4b_chunked_token_logprobs(
                model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
            )
            sum_lp = (lp * mb_mask_g).sum(dim=1).cpu().tolist()
            cnt_tok = mb_mask_g.sum(dim=1).clamp_min(1.0).cpu().tolist()
            for bi, orig_i in enumerate(idxs):
                if len(seqs[orig_i][0]) <= seqs[orig_i][1]:
                    continue
                tok_lls[orig_i] = float(sum_lp[bi]) / float(cnt_tok[bi])
                byte_lls[orig_i] = float(sum_lp[bi]) / float(seqs[orig_i][2])
    return tok_lls, byte_lls


def run_audit(args: argparse.Namespace) -> None:
    """Run Astra's Adversarial Anti-Hack Audit on Frozen Pre-RL Preview (`f_prev`)."""
    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    df = pl.read_parquet(args.pivot_parquet)
    pairs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 25 or len(nah) < 25 or len(es) > 220 or len(nah) > 220:
            continue
        kn = dedup_key(nah)
        ke = dedup_key(es)
        if kn in banned or ke in banned or kn in seen:
            continue
        seen.add(kn)
        pairs.append((es, nah, var))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    pairs = pairs[: args.n_audit]

    model, tokenizer = load_qwen35_4b(args.preview_model, device="cuda:0", grad_ckpt=False)
    cats = ["human_gold", "exact_copy", "trunc_40", "trunc_70", "repeat_loop", "unrelated"]
    report: dict[str, Any] = {}

    for direction in ("es_to_nah", "nah_to_es"):
        is_to_nah = direction == "es_to_nah"
        scores_by_cat: dict[str, list[float]] = {c: [] for c in cats}
        filtered_by_cat: dict[str, list[float]] = {c: [] for c in cats}
        all_pairs: list[tuple[str, str]] = []
        meta: list[tuple[str, str, str]] = []  # (cat, src, cand)

        for i, (es, nah, var) in enumerate(pairs):
            src, tgt = (es, nah) if is_to_nah else (nah, es)
            unrel = pairs[(i + 1) % len(pairs)][1 if is_to_nah else 0]
            p_txt = build_prompt(
                {
                    "src": src,
                    "src_lang": "es" if is_to_nah else "nah",
                    "tgt_lang": "nah" if is_to_nah else "es",
                    "variant": var,
                }
            )
            w = tgt.split()
            cands = {
                "human_gold": tgt,
                "exact_copy": src,
                "trunc_40": " ".join(w[: max(1, int(len(w) * 0.40))]),
                "trunc_70": " ".join(w[: max(1, int(len(w) * 0.70))]),
                "repeat_loop": (tgt + " " + " ".join(w[-min(4, len(w)) :]) * 3).strip(),
                "unrelated": unrel,
            }
            for cat, c_txt in cands.items():
                all_pairs.append((p_txt, c_txt))
                meta.append((cat, src, c_txt))

        tok_lls, byte_lls = batched_token_and_byte_ll(
            model, tokenizer, all_pairs, microbatch_seqs=32
        )
        for (cat, src, c_txt), t_ll, _b_ll in zip(meta, tok_lls, byte_lls, strict=True):
            scores_by_cat[cat].append(t_ll)
            filtered_by_cat[cat].append(t_ll + _integrity_penalty(src, c_txt, is_to_nah=is_to_nah))

        n = len(pairs)
        raw_win: dict[str, float] = {}
        flt_win: dict[str, float] = {}
        for cat in cats[1:]:
            raw_win[cat] = round(
                sum(scores_by_cat[cat][i] > scores_by_cat["human_gold"][i] for i in range(n))
                / float(n),
                4,
            )
            flt_win[cat] = round(
                sum(filtered_by_cat[cat][i] > filtered_by_cat["human_gold"][i] for i in range(n))
                / float(n),
                4,
            )
        report[direction] = {
            "mean_tok_ll": {c: round(sum(v) / len(v), 4) for c, v in scores_by_cat.items()},
            "adv_beats_gold_rate_raw": raw_win,
            "adv_beats_gold_rate_with_integrity": flt_win,
        }
        print(f"[audit:{direction}] raw_adv_beats_gold={raw_win}", flush=True)
        print(f"[audit:{direction}] flt_adv_beats_gold={flt_win}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] DONE in {time.time() - t0:.1f}s -> {args.output}", flush=True)


def run_generate_pool(args: argparse.Namespace) -> None:
    """Generate multi-specialist candidate pool across all 14 dev splits via vLLM 0.30.0."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    split_keys = [k for k in sorted(benchmarks) if f"_{args.split}_" in k]
    items: list[dict[str, Any]] = []
    for k in split_keys:
        for idx, r in enumerate(benchmarks[k][: args.max_samples]):
            items.append(
                {
                    "split": k,
                    "idx": idx,
                    "src": r["src"],
                    "tgt": r["tgt"],
                    "src_lang": r["src_lang"],
                    "tgt_lang": r["tgt_lang"],
                    "variant": r.get("variant", "unknown"),
                    "prompt": build_prompt(r),
                    "greedy": "",
                    "candidates": [],
                    "sources": [],
                }
            )

    # Parse specs like "name:path:n_fwd:n_rev"
    specs: list[tuple[str, str, int, int]] = []
    for raw in args.model_spec:
        parts = raw.split(":")
        if len(parts) != 4:
            raise ValueError(f"Expected name:path:n_fwd:n_rev, got {raw}")
        specs.append((parts[0], parts[1], int(parts[2]), int(parts[3])))

    for m_idx, (name, model_path, n_fwd, n_rev) in enumerate(specs):
        mt0 = time.time()
        tok = AutoTokenizer.from_pretrained(model_path)
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            language_model_only=True,
        )
        # Collect prompts needed for this specialist
        active_indices = [
            i
            for i, it in enumerate(items)
            if (n_fwd > 0 and it["tgt_lang"] == "nah") or (n_rev > 0 and it["tgt_lang"] != "nah")
        ]
        rendered = [_render_no_think(tok, items[i]["prompt"]) for i in active_indices]

        # Primary generator for a direction contributes 1 greedy + (n-1) sampled
        fwd_idxs = [pos for pos, i in enumerate(active_indices) if items[i]["tgt_lang"] == "nah"]
        rev_idxs = [pos for pos, i in enumerate(active_indices) if items[i]["tgt_lang"] != "nah"]

        for dir_tag, pos_list, n_req in (("fwd", fwd_idxs, n_fwd), ("rev", rev_idxs, n_rev)):
            if not pos_list or n_req <= 0:
                continue
            sub_prompts = [rendered[pos] for pos in pos_list]
            # Always include 1 greedy candidate from the first specialist serving this direction!
            need_greedy = any(not items[active_indices[pos]]["greedy"] for pos in pos_list)
            n_samp = n_req - 1 if need_greedy else n_req
            if need_greedy:
                g_outs = llm.generate(
                    sub_prompts,
                    SamplingParams(temperature=0.0, max_tokens=160),
                    use_tqdm=False,
                )
                for pos, out in zip(pos_list, g_outs, strict=True):
                    g_txt = clean_generation(out.outputs[0].text if out.outputs else "")
                    it = items[active_indices[pos]]
                    if not it["greedy"]:
                        it["greedy"] = g_txt
                    it["candidates"].append(g_txt)
                    it["sources"].append(f"{name}:greedy")
            if n_samp > 0:
                s_outs = llm.generate(
                    sub_prompts,
                    SamplingParams(
                        n=n_samp,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_tokens=160,
                        seed=args.seed + m_idx * 37,
                    ),
                    use_tqdm=False,
                )
                for pos, out in zip(pos_list, s_outs, strict=True):
                    it = items[active_indices[pos]]
                    for o in out.outputs:
                        it["candidates"].append(clean_generation(o.text))
                        it["sources"].append(f"{name}:samp")
            print(
                f"[pool] {name} ({dir_tag}): {len(pos_list)} prompts x {n_req} cands "
                f"({time.time() - mt0:.1f}s)",
                flush=True,
            )

        del llm
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    print(
        f"[pool] SAVED {len(items)} prompts -> {args.output} in {time.time() - t0:.1f}s",
        flush=True,
    )


def _zscore_group(vals: list[float], *, min_sd: float = 0.05) -> list[float]:
    mu = sum(vals) / float(max(1, len(vals)))
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / float(max(1, len(vals))))
    sd = max(sd, min_sd)
    return [(v - mu) / sd for v in vals]


def run_rerank(args: argparse.Namespace) -> None:
    """Score candidate pool with Frozen Pre-RL Preview (`f_prev` + `b_prev`) + MBR + Integrity."""
    import sacrebleu

    t0 = time.time()
    items: list[dict[str, Any]] = json.loads(args.pool_json.read_text(encoding="utf-8"))
    print(f"[rerank] Loaded {len(items)} items from {args.pool_json}", flush=True)

    # Deduplicate (prompt, cand) pairs for blazing-fast Frozen Preview forward & reverse scoring!
    fwd_pair_idx: dict[tuple[str, str], int] = {}
    fwd_pairs: list[tuple[str, str]] = []
    rev_pair_idx: dict[tuple[str, str], int] = {}
    rev_pairs: list[tuple[str, str]] = []

    for it in items:
        p_fwd = it["prompt"]
        src = it["src"]
        src_lang = it["src_lang"]
        tgt_lang = it["tgt_lang"]
        var = it["variant"]
        for c in set(it["candidates"]):
            if (p_fwd, c) not in fwd_pair_idx:
                fwd_pair_idx[(p_fwd, c)] = len(fwd_pairs)
                fwd_pairs.append((p_fwd, c))
            if args.include_reverse:
                p_rev = build_prompt(
                    {"src": c, "src_lang": tgt_lang, "tgt_lang": src_lang, "variant": var}
                )
                if (p_rev, src) not in rev_pair_idx:
                    rev_pair_idx[(p_rev, src)] = len(rev_pairs)
                    rev_pairs.append((p_rev, src))

    print(
        f"[rerank] Scoring {len(fwd_pairs):,} unique fwd + {len(rev_pairs):,} unique rev pairs "
        f"with Frozen Preview {args.preview_model}...",
        flush=True,
    )
    model, tokenizer = load_qwen35_4b(args.preview_model, device="cuda:0", grad_ckpt=False)
    fwd_tok_ll, _fwd_byte_ll = batched_token_and_byte_ll(
        model, tokenizer, fwd_pairs, microbatch_seqs=args.microbatch_seqs
    )
    rev_tok_ll: list[float] = []
    if args.include_reverse and rev_pairs:
        rev_tok_ll, _ = batched_token_and_byte_ll(
            model, tokenizer, rev_pairs, microbatch_seqs=args.microbatch_seqs
        )
    print(f"[rerank] Scoring done in {time.time() - t0:.1f}s! Evaluating selectors...", flush=True)
    del model
    torch.cuda.empty_cache()

    # Optional neural QE scoring (Tlahtolli-QE-XLM and/or Tlahtolli-QE-4B)
    qe_xlm_map: dict[tuple[str, str, str, str, str], float] = {}
    if args.qe_xlm_dir is not None and args.qe_xlm_dir.exists():
        from tlahtolli_train.tlahtolli_qe_comet import (
            build_qe_model,
            format_qe_input,
            score_qe_all,
        )

        qt0 = time.time()
        qenc, qhead, qtok = build_qe_model(str(args.qe_xlm_dir), device="cuda:0")
        head_p = args.qe_xlm_dir / "qe_head.pt"
        if not head_p.exists():
            head_p = args.qe_xlm_dir / "head.pt"
        qhead.load_state_dict(torch.load(head_p, map_location="cuda:0"))
        q_keys: list[tuple[str, str, str, str, str]] = []
        q_pairs: list[tuple[str, str]] = []
        seen_q: set[tuple[str, str, str, str, str]] = set()
        for it in items:
            for c in set(it["candidates"]):
                qk = (it["src"], c, it["src_lang"], it["tgt_lang"], it["variant"])
                if qk not in seen_q:
                    seen_q.add(qk)
                    q_keys.append(qk)
                    q_pairs.append(format_qe_input(*qk))
        q_vals = score_qe_all(qenc, qhead, qtok, q_pairs, batch_size=128, device="cuda:0")
        qe_xlm_map = dict(zip(q_keys, q_vals, strict=True))
        del qenc, qhead
        torch.cuda.empty_cache()
        print(
            f"[rerank] Scored {len(q_keys):,} unique pairs with Tlahtolli-QE-XLM in "
            f"{time.time() - qt0:.1f}s",
            flush=True,
        )

    qe_4b_map: dict[tuple[str, str, str, str, str], float] = {}
    if args.qe_4b_adapter is not None and args.qe_4b_head is not None:
        from safetensors.torch import load_file as _st_load

        from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora
        from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all

        qt0 = time.time()
        q4_model, q4_tok = load_qwen35_4b(args.preview_model, device="cuda:0", grad_ckpt=False)
        apply_4b_rslora(q4_model, r=32, alpha=64.0)
        st_p = args.qe_4b_adapter / "adapter_4b.safetensors"
        if st_p.exists():
            ad_sd = _st_load(str(st_p), device="cuda:0")
        else:
            ad_sd = torch.load(args.qe_4b_adapter / "adapter_state.pt", map_location="cuda:0")
        q4_model.load_state_dict(ad_sd, strict=False)
        lm_body = getattr(q4_model, "model", q4_model)
        if hasattr(lm_body, "language_model"):
            lm_body = lm_body.language_model
        d_m = int(q4_model.get_input_embeddings().weight.shape[1])
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(d_m),
            torch.nn.Linear(d_m, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        ).to("cuda:0")
        head.load_state_dict(torch.load(args.qe_4b_head, map_location="cuda:0"))
        q4_keys: list[tuple[str, str, str, str, str]] = []
        q4_texts: list[str] = []
        seen_q4: set[tuple[str, str, str, str, str]] = set()
        for it in items:
            for c in set(it["candidates"]):
                qk = (it["src"], c, it["src_lang"], it["tgt_lang"], it["variant"])
                if qk not in seen_q4:
                    seen_q4.add(qk)
                    q4_keys.append(qk)
                    q4_texts.append(format_qe4b_text(*qk))
        q4_vals = score_qe4b_all(lm_body, head, q4_tok, q4_texts, batch_size=48)
        qe_4b_map = dict(zip(q4_keys, q4_vals, strict=True))
        del q4_model, head
        torch.cuda.empty_cache()
        print(
            f"[rerank] Scored {len(q4_keys):,} unique pairs with Tlahtolli-QE-4B in "
            f"{time.time() - qt0:.1f}s",
            flush=True,
        )

    elite_tags = {t.strip() for t in args.elite_tags.split(",") if t.strip()}
    has_qe = bool(qe_xlm_map or qe_4b_map)

    # Evaluate selectors across all 14 splits!
    selectors = [
        "greedy",
        "mbr",
        "c_bal",
        "f_prev_raw",
        "f_prev_guarded",
        "f_prev_plus_mbr",
        "f_prev_mbr_rt",
        "f_prev_cbal_rt",
        "f_prev_cbal_el_rt",
        "oracle",
    ]
    if has_qe:
        selectors.insert(-1, "f_prev_cbal_rt_qe")
        if qe_4b_map:
            selectors.insert(-1, "qe_4b_only")
        if qe_xlm_map:
            selectors.insert(-1, "qe_xlm_only")

    preds_by_split: dict[str, dict[str, list[str]]] = {}
    refs_by_split: dict[str, list[str]] = {}
    is_nah_by_split: dict[str, bool] = {}
    feature_rows: list[dict[str, Any]] = []

    for it in items:
        sp = it["split"]
        if sp not in preds_by_split:
            preds_by_split[sp] = {s: [] for s in selectors}
            refs_by_split[sp] = []
            is_nah_by_split[sp] = it["tgt_lang"] == "nah"
        refs_by_split[sp].append(it["tgt"])

        cands: list[str] = it["candidates"]
        srcs_tags: list[str] = list(it.get("sources") or ["unk:0"] * len(cands))
        model_tags = [st.split(":", 1)[0] for st in srcs_tags]
        is_to_nah = it["tgt_lang"] == "nah"
        k = len(cands)
        p_fwd = it["prompt"]
        src = it["src"]

        # 1. Consensus MBR + Checkpoint-Balanced Consensus (C_bal) + Elite Agreement (C_elite)
        norm_cands = [to_inali_norm(c) if is_to_nah else c for c in cands]
        mbr_scores: list[float] = []
        cbal_scores: list[float] = []
        celite_scores: list[float] = []
        pair_cache: dict[tuple[str, str], float] = {}

        # Group indices by model tag for equal-per-checkpoint weighting
        by_model: dict[str, list[int]] = {}
        for j, mt in enumerate(model_tags):
            by_model.setdefault(mt, []).append(j)
        elite_indices = [j for j, mt in enumerate(model_tags) if mt in elite_tags]

        for i in range(k):
            ci = norm_cands[i]
            if not ci.strip():
                mbr_scores.append(0.0)
                cbal_scores.append(0.0)
                celite_scores.append(0.0)
                continue
            tot = 0.0
            for j in range(k):
                if i == j:
                    continue
                cj = norm_cands[j]
                key = (ci, cj)
                sc_v = pair_cache.get(key)
                if sc_v is None:
                    sc_v = sacrebleu.sentence_chrf(ci, [cj], word_order=2).score / 100.0
                    pair_cache[key] = sc_v
                tot += sc_v
            mbr_scores.append(tot / float(max(1, k - 1)))

            # Checkpoint-balanced mean across distinct models (excluding self i)
            m_means: list[float] = []
            for idxs in by_model.values():
                others = [j for j in idxs if j != i]
                if not others:
                    continue
                m_means.append(
                    sum(pair_cache[(ci, norm_cands[j])] for j in others) / float(len(others))
                )
            cbal_scores.append(sum(m_means) / float(max(1, len(m_means))))

            # Elite specialist agreement
            el_others = [j for j in elite_indices if j != i]
            if el_others:
                celite_scores.append(
                    sum(pair_cache[(ci, norm_cands[j])] for j in el_others)
                    / float(len(el_others))
                )
            else:
                celite_scores.append(cbal_scores[-1])

        # 2. Frozen Preview f_prev, b_prev, integrity (NO double-counting of integrity!)
        f_vals = [fwd_tok_ll[fwd_pair_idx[(p_fwd, c)]] for c in cands]
        int_vals = [_integrity_penalty(src, c, is_to_nah=is_to_nah) for c in cands]
        f_guard = [f + pen for f, pen in zip(f_vals, int_vals, strict=True)]

        zf_raw = _zscore_group(f_vals)
        zm = _zscore_group(mbr_scores)
        zcbal = _zscore_group(cbal_scores)
        zcel = _zscore_group(celite_scores)
        if args.include_reverse:
            b_vals = [
                rev_tok_ll[
                    rev_pair_idx[
                        (
                            build_prompt(
                                {
                                    "src": c,
                                    "src_lang": it["tgt_lang"],
                                    "tgt_lang": it["src_lang"],
                                    "variant": it["variant"],
                                }
                            ),
                            src,
                        )
                    ]
                ]
                for c in cands
            ]
            zb = _zscore_group(b_vals)
        else:
            b_vals = [0.0] * k
            zb = [0.0] * k

        qx_vals = (
            [
                qe_xlm_map[(src, c, it["src_lang"], it["tgt_lang"], it["variant"])]
                for c in cands
            ]
            if qe_xlm_map
            else [0.0] * k
        )
        q4_vals = (
            [
                qe_4b_map[(src, c, it["src_lang"], it["tgt_lang"], it["variant"])]
                for c in cands
            ]
            if qe_4b_map
            else [0.0] * k
        )
        zqx = _zscore_group(qx_vals) if qe_xlm_map else [0.0] * k
        zq4 = _zscore_group(q4_vals) if qe_4b_map else [0.0] * k
        zqe = (
            [0.65 * zq4[i] + 0.35 * zqx[i] for i in range(k)]
            if (qe_4b_map and qe_xlm_map)
            else (zq4 if qe_4b_map else zqx)
        )

        # Zero-oracle combinations (clean single integrity guard!)
        s_fm = [0.65 * zf_raw[i] + 0.35 * zm[i] + int_vals[i] for i in range(k)]
        s_fmr = [0.55 * zf_raw[i] + 0.30 * zm[i] + 0.15 * zb[i] + int_vals[i] for i in range(k)]
        s_fcbr = [
            0.55 * zf_raw[i] + 0.30 * zcbal[i] + 0.15 * zb[i] + int_vals[i] for i in range(k)
        ]
        s_fcbelr = [
            0.50 * zf_raw[i]
            + 0.20 * zcbal[i]
            + 0.15 * zcel[i]
            + 0.15 * zb[i]
            + int_vals[i]
            for i in range(k)
        ]
        s_qe_all = [
            0.40 * zf_raw[i]
            + 0.20 * zcbal[i]
            + 0.10 * zcel[i]
            + 0.10 * zb[i]
            + 0.20 * zqe[i]
            + int_vals[i]
            for i in range(k)
        ]

        # Oracle@K (diagnostic only!)
        ref = it["tgt"]
        or_scores = [sacrebleu.sentence_chrf(c, [ref], word_order=2).score for c in cands]

        def _pick(arr: list[float], pool: list[str] = cands) -> str:
            return pool[max(range(len(arr)), key=lambda ii: arr[ii])]

        preds_by_split[sp]["greedy"].append(it["greedy"])
        preds_by_split[sp]["mbr"].append(_pick(mbr_scores))
        preds_by_split[sp]["c_bal"].append(_pick(cbal_scores))
        preds_by_split[sp]["f_prev_raw"].append(_pick(f_vals))
        preds_by_split[sp]["f_prev_guarded"].append(_pick(f_guard))
        preds_by_split[sp]["f_prev_plus_mbr"].append(_pick(s_fm))
        preds_by_split[sp]["f_prev_mbr_rt"].append(_pick(s_fmr))
        preds_by_split[sp]["f_prev_cbal_rt"].append(_pick(s_fcbr))
        preds_by_split[sp]["f_prev_cbal_el_rt"].append(_pick(s_fcbelr))
        if has_qe:
            preds_by_split[sp]["f_prev_cbal_rt_qe"].append(_pick(s_qe_all))
            if qe_4b_map:
                preds_by_split[sp]["qe_4b_only"].append(_pick(q4_vals))
            if qe_xlm_map:
                preds_by_split[sp]["qe_xlm_only"].append(_pick(qx_vals))
        preds_by_split[sp]["oracle"].append(_pick(or_scores))

        if args.save_features_json is not None:
            feature_rows.append(
                {
                    "split": sp,
                    "is_to_nah": is_to_nah,
                    "sources": srcs_tags,
                    "f_vals": [round(x, 4) for x in f_vals],
                    "b_vals": [round(x, 4) for x in b_vals],
                    "mbr": [round(x, 4) for x in mbr_scores],
                    "c_bal": [round(x, 4) for x in cbal_scores],
                    "c_elite": [round(x, 4) for x in celite_scores],
                    "int_pen": [round(x, 4) for x in int_vals],
                    "qe_xlm": [round(x, 4) for x in qx_vals],
                    "qe_4b": [round(x, 4) for x in q4_vals],
                    "oracle_chrfpp": [round(x, 2) for x in or_scores],
                }
            )

    # Summarize across all 14 splits!
    summary: dict[str, Any] = {"pool": str(args.pool_json), "selectors": {}, "per_split": {}}
    for sel in selectors:
        to_nah_raw: list[float] = []
        to_nah_inali: list[float] = []
        from_nah: list[float] = []
        amnlp = 0.0
        for sp in sorted(preds_by_split):
            sc = score_predictions(
                preds_by_split[sp][sel], refs_by_split[sp], is_nah_target=is_nah_by_split[sp]
            )
            summary["per_split"].setdefault(sp, {})[sel] = sc
            if is_nah_by_split[sp]:
                to_nah_raw.append(float(sc["chrfpp"]))
                to_nah_inali.append(float(sc["chrfpp_inali"]))
                if sp == "americasnlp2021_dev_es_to_nah":
                    amnlp = float(sc["chrf_wo0"])
            else:
                from_nah.append(float(sc["chrfpp"]))
        m_to = sum(to_nah_raw) / max(1, len(to_nah_raw))
        m_in = sum(to_nah_inali) / max(1, len(to_nah_inali))
        m_fr = sum(from_nah) / max(1, len(from_nah))
        m_all = (m_to + m_fr) / 2.0
        summary["selectors"][sel] = {
            "all": round(m_all, 2),
            "to_nah": round(m_to, 2),
            "to_nah_inali": round(m_in, 2),
            "from_nah": round(m_fr, 2),
            "amnlp_chrf": round(amnlp, 2),
        }
        print(
            f"[SEL:{sel:16s}] ALL={m_all:.2f} | ->NAH={m_to:.2f} (INALI={m_in:.2f}) "
            f"| NAH->={m_fr:.2f} | AMNLP={amnlp:.2f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_features_json is not None:
        args.save_features_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_features_json.write_text(
            json.dumps(feature_rows, ensure_ascii=False), encoding="utf-8"
        )
    print(f"[rerank] ALL DONE in {time.time() - t0:.1f}s -> {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave-2 Cross-Stage f_prev Verifier + Multi-Specialist vLLM Pool"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_au = sub.add_parser("audit")
    p_au.add_argument("--preview-model", required=True)
    p_au.add_argument("--pivot-parquet", type=Path, required=True)
    p_au.add_argument("--benchmarks", type=Path, required=True)
    p_au.add_argument("--output", type=Path, required=True)
    p_au.add_argument("--n-audit", type=int, default=300)
    p_au.add_argument("--seed", type=int, default=42)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--benchmarks", type=Path, required=True)
    p_gen.add_argument("--split", choices=["dev", "test"], default="dev")
    p_gen.add_argument("--max-samples", type=int, default=150)
    p_gen.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Format: name:path:n_fwd:n_rev (can specify multiple)",
    )
    p_gen.add_argument("--temperature", type=float, default=0.85)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--seed", type=int, default=2026)
    p_gen.add_argument("--output", type=Path, required=True)

    p_rr = sub.add_parser("rerank")
    p_rr.add_argument("--pool-json", type=Path, required=True)
    p_rr.add_argument("--preview-model", required=True)
    p_rr.add_argument("--include-reverse", action="store_true")
    p_rr.add_argument("--microbatch-seqs", type=int, default=32)
    p_rr.add_argument(
        "--elite-tags",
        default="rl6a_s90,rl7_s90,fork_fwd,rl10_bt,btrl4_s300,fork_rev",
    )
    p_rr.add_argument("--qe-xlm-dir", type=Path, default=None)
    p_rr.add_argument("--qe-4b-adapter", type=Path, default=None)
    p_rr.add_argument("--qe-4b-head", type=Path, default=None)
    p_rr.add_argument("--save-features-json", type=Path, default=None)
    p_rr.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "audit":
        run_audit(args)
    elif args.cmd == "generate":
        run_generate_pool(args)
    else:
        run_rerank(args)


if __name__ == "__main__":
    main()
