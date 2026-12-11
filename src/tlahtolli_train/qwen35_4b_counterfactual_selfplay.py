"""Moonshot #3: Counterfactual Semantic Self-Play RL for Qwen3.5-4B.

Creates minimal, 100%-high-confidence semantic counterfactual pairs `(x, x')` strictly on
Spanish/English inputs (ZERO synthetic Nahuatl SFT targets!):
  1. Number perturbation (`dos <-> tres`, `tres <-> cuatro`, `cinco <-> diez`, `two <-> three`, ...)
  2. Explicit polarity / negation flip (`no <verb>` / `nunca` / `sin` <-> affirmative)
  3. Temporal anchor flip (`ayer <-> mañana`, `antes <-> después`, `yesterday <-> tomorrow`)
  4. Participant / pronoun flip (`yo <-> tú`, `nosotros <-> ellos`, `mi <-> tu`, `I <-> you`)

For each counterfactual pair `(x, x')`, samples `G=8` Nahuatl rollouts `y_i ~ pi(·|x)` and
`y'_j ~ pi(·|x')`, and computes **Reciprocal Counterfactual Discrimination** using the frozen
base reverse translator `s_ref(src | y) = (1/|src|) log p_ref(src | y)`:
  - `R_cf(y_i | x, x') = s_ref(x | y_i) - s_ref(x' | y_i)` (reconstructs `x` better than `x'`!)
  - `R_cf(y'_j | x', x) = s_ref(x' | y'_j) - s_ref(x | y'_j)`
Combined with `RL-4` Self-Play Cycle-MBR (`0.70 R_RL4 + 0.30 Z(R_cf)`) + `30%` gold living
anchors, forcing exact polysynthetic person/object prefixes, negation (`ahmo/amo/ax`), tense,
and Nahuatl numerals — because ANY generic or sloppy translation scores `0` on `R_cf`!
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import torch

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, evaluate_suite
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen4_gspo import (
    RLPromptItem,
    build_zero_leakage_rl_pool,
    compute_dr_grpo_advantages,
)
from tlahtolli_train.qwen35_4b_frontier_rl import (
    compute_cispo_loss,
    compute_morph_mbr_group_rewards,
)
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _rebalance_to_nah,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)
from tlahtolli_train.qwen35_4b_selfplay_v2 import (
    _batched_ref_byte_ll,
    _zscore_list,
)


@dataclass(frozen=True, slots=True)
class CounterfactualPair:
    src_a: str
    src_b: str
    src_lang: str
    variant: str
    contrast_type: str


_ES_SWAPS: list[tuple[str, str, str]] = [
    # Numbers
    (r"\bdos\b", "tres", "num"),
    (r"\btres\b", "cuatro", "num"),
    (r"\bcuatro\b", "cinco", "num"),
    (r"\bcinco\b", "dos", "num"),
    (r"\bdiez\b", "tres", "num"),
    (r"\buno\b", "dos", "num"),
    (r"\buna\b", "dos", "num"),
    # Temporal
    (r"\bayer\b", "mañana", "time"),
    (r"\bmañana\b", "ayer", "time"),
    (r"\bhoy\b", "ayer", "time"),
    (r"\bantes\b", "después", "time"),
    (r"\bdespués\b", "antes", "time"),
    (r"\bnoche\b", "día", "time"),
    # Polarity / negation
    (r"\bno\s+(?=[a-záéíóúñ]{3,})", "", "neg"),
    (r"\bnunca\b", "siempre", "neg"),
    (r"\bsiempre\b", "nunca", "neg"),
    (r"\bsin\b", "con", "neg"),
    # Participants / possessives
    (r"\bnosotros\b", "ellos", "person"),
    (r"\bellos\b", "nosotros", "person"),
    (r"\bmi\b", "su", "person"),
    (r"\btu\b", "mi", "person"),
    (r"\bgrande\b", "pequeño", "adj"),
    (r"\bpequeño\b", "grande", "adj"),
    (r"\bmucho\b", "poco", "quant"),
    (r"\bmuchos\b", "pocos", "quant"),
]

_EN_SWAPS: list[tuple[str, str, str]] = [
    (r"\btwo\b", "three", "num"),
    (r"\bthree\b", "four", "num"),
    (r"\bfour\b", "five", "num"),
    (r"\bfive\b", "two", "num"),
    (r"\byesterday\b", "tomorrow", "time"),
    (r"\btomorrow\b", "yesterday", "time"),
    (r"\btoday\b", "yesterday", "time"),
    (r"\bbefore\b", "after", "time"),
    (r"\bafter\b", "before", "time"),
    (r"\bnever\b", "always", "neg"),
    (r"\balways\b", "never", "neg"),
    (r"\bwithout\b", "with", "neg"),
    (r"\bnot\s+(?=[a-z]{3,})", "", "neg"),
    (r"\bwe\b", "they", "person"),
    (r"\bthey\b", "we", "person"),
    (r"\bmy\b", "their", "person"),
    (r"\bbig\b", "small", "adj"),
    (r"\bsmall\b", "big", "adj"),
]


def make_minimal_counterfactual(src: str, src_lang: str) -> tuple[str, str] | None:
    """Create one deterministic minimal semantic counterfactual on Spanish or English source."""
    swaps = _ES_SWAPS if src_lang == "es" else _EN_SWAPS
    for pat, repl, ctype in swaps:
        m = re.search(pat, src, flags=re.IGNORECASE)
        if not m:
            continue
        matched = m.group(0)
        rep_txt = repl[0].upper() + repl[1:] if repl and matched[0].isupper() else repl
        cf = src[: m.start()] + rep_txt + src[m.end() :]
        cf = re.sub(r"\s{2,}", " ", cf).strip()
        if cf and cf.lower() != src.lower() and len(cf) >= 8:
            return cf, ctype
    return None


def build_counterfactual_pool(
    pivot_parquet: Path,
    triples_parquet: Path | None,
    benchmarks_path: Path,
    *,
    max_pairs: int = 12000,
    seed: int = 7301,
) -> list[CounterfactualPair]:
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    pairs: list[CounterfactualPair] = []
    seen: set[str] = set()
    piv_df = pl.read_parquet(pivot_parquet)
    for row in piv_df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 12 or len(es) > 220 or var not in {"nhe", "azz", "nlv", "nhw", "nch", "ncj"}:
            continue
        k = dedup_key(es)
        if k in banned or k in seen:
            continue
        res = make_minimal_counterfactual(es, "es")
        if res is None:
            continue
        cf, ctype = res
        if dedup_key(cf) in banned:
            continue
        seen.add(k)
        pairs.append(CounterfactualPair(es, cf, "es", var, ctype))

    if triples_parquet is not None and triples_parquet.exists():
        tr_df = pl.read_parquet(triples_parquet)
        for row in tr_df.iter_rows(named=True):
            en = str(row.get("en_text") or "").strip()
            var = str(row.get("variant") or "unknown").strip().lower()
            if len(en) < 12 or len(en) > 220 or var not in {"nhe", "azz", "nlv", "nhw", "nch"}:
                continue
            k = dedup_key(en)
            if k in banned or k in seen:
                continue
            res = make_minimal_counterfactual(en, "en")
            if res is None:
                continue
            cf, ctype = res
            if dedup_key(cf) in banned:
                continue
            seen.add(k)
            pairs.append(CounterfactualPair(en, cf, "en", var, ctype))

    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Moonshot #3: Counterfactual Semantic Self-Play RL for Qwen3.5-4B"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--triples-parquet", type=Path, default=None)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=80)
    parser.add_argument("--cf-pairs-per-step", type=int, default=6)
    parser.add_argument("--gold-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--cf-weight", type=float, default=0.35)
    parser.add_argument("--microbatch-seqs", type=int, default=16)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--r", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=3.5e-6)
    parser.add_argument("--beta-kl", type=float, default=0.025)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7301)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "counterfactual_rl_metrics.jsonl"

    cf_pool = build_counterfactual_pool(
        args.pivot_parquet, args.triples_parquet, args.benchmarks, seed=args.seed
    )
    gold_all = build_zero_leakage_rl_pool(args.sft_parquet, None, args.benchmarks, seed=args.seed)
    gold_pool = [
        x
        for x in _rebalance_to_nah(gold_all, to_nah_ratio=1.0, seed=args.seed)
        if x.tgt_lang == "nah"
    ]
    print(
        f"[cf-rl] cf_pairs={len(cf_pool):,} | gold_to_nah={len(gold_pool):,} | "
        f"cf_w={args.cf_weight}",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=True)
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(f"[cf-rl] Loaded {args.model} | rsLoRA={stats}", flush=True)

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )
    pad_id = int(tokenizer.pad_token_id)
    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
    eos_set = set(eos_ids)

    benchmarks_data: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    dev_keys = [k for k in sorted(benchmarks_data) if "_dev_" in k]

    best_to_nah = -1.0
    cf_cur = 0
    g_cur = 0
    g = args.group_size

    for step in range(1, args.total_steps + 1):
        st0 = time.time()
        b_cf = [cf_pool[(cf_cur + j) % len(cf_pool)] for j in range(args.cf_pairs_per_step)]
        cf_cur += args.cf_pairs_per_step
        b_gold: list[RLPromptItem] = [
            gold_pool[(g_cur + j) % len(gold_pool)] for j in range(args.gold_per_step)
        ]
        g_cur += args.gold_per_step

        # Build unified prompt list: [gold..., cf_0_A, cf_0_B, cf_1_A, cf_1_B, ...]
        prompt_texts: list[str] = [it.prompt_text for it in b_gold]
        for cp in b_cf:
            prompt_texts.append(
                build_prompt(
                    {
                        "src": cp.src_a,
                        "src_lang": cp.src_lang,
                        "tgt_lang": "nah",
                        "variant": cp.variant,
                    }
                )
            )
            prompt_texts.append(
                build_prompt(
                    {
                        "src": cp.src_b,
                        "src_lang": cp.src_lang,
                        "tgt_lang": "nah",
                        "variant": cp.variant,
                    }
                )
            )

        prompt_id_lists = [_render_4b_prompt_ids(tokenizer, pt)[:360] for pt in prompt_texts]
        max_p = max(len(x) for x in prompt_id_lists)
        bsz = len(prompt_texts)

        in_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
        in_mask = torch.zeros((bsz, max_p), dtype=torch.long)
        for i, seq in enumerate(prompt_id_lists):
            ln = len(seq)
            in_ids[i, max_p - ln :] = torch.tensor(seq, dtype=torch.long)
            in_mask[i, max_p - ln :] = 1

        rep_ids = in_ids.repeat_interleave(g, dim=0).to("cuda", non_blocking=True)
        rep_mask = in_mask.repeat_interleave(g, dim=0).to("cuda", non_blocking=True)
        model.eval()
        _set_use_cache(model, True)
        with torch.inference_mode():
            gen = model.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.90,
                top_p=0.95,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
        comp_block = gen[:, max_p:].cpu()
        t_gen = time.time() - st0

        # Decode groups
        group_ids: list[list[list[int]]] = []
        group_txts: list[list[str]] = []
        for p_idx in range(bsz):
            g_id_list: list[list[int]] = []
            g_txt_list: list[str] = []
            for j in range(g):
                raw_toks = [int(t) for t in comp_block[p_idx * g + j].tolist()]
                trimmed: list[int] = []
                for tok_id in raw_toks:
                    trimmed.append(tok_id)
                    if tok_id in eos_set:
                        break
                g_id_list.append(trimmed)
                g_txt_list.append(
                    clean_generation(tokenizer.decode(trimmed, skip_special_tokens=True))
                )
            group_ids.append(g_id_list)
            group_txts.append(g_txt_list)

        kept: list[tuple[list[int], int, float]] = []
        cf_margins_step: list[float] = []
        all_r: list[float] = []

        # 1. Score gold anchors
        for i, item in enumerate(b_gold):
            rdicts = compute_morph_mbr_group_rewards(
                group_txts[i], item=item, use_mbr_bonus=True
            )
            rewards = [float(d["reward"]) for d in rdicts]
            all_r.extend(rewards)
            advs, _ = compute_dr_grpo_advantages(rewards, group_size=g)
            if max(abs(a) for a in advs) >= 1e-4:
                for tok_ids, adv in zip(group_ids[i], advs, strict=True):
                    kept.append((prompt_id_lists[i] + tok_ids, len(prompt_id_lists[i]), adv))

        # 2. Score Counterfactual pairs (A vs B) via frozen-base Reciprocal Discrimination!
        n_g = len(b_gold)
        import sacrebleu

        def _self_mbr(cands: list[str]) -> list[float]:
            n_c = len(cands)
            if n_c <= 1:
                return [0.0] * n_c
            out_m: list[float] = []
            for ii, ci in enumerate(cands):
                if not ci.strip():
                    out_m.append(0.0)
                    continue
                tot = sum(
                    sacrebleu.sentence_chrf(ci, [cands[jj]], word_order=2).score / 100.0
                    for jj in range(n_c)
                    if jj != ii
                )
                out_m.append(tot / float(n_c - 1))
            return out_m

        for pair_i, cp in enumerate(b_cf):
            idx_a = n_g + 2 * pair_i
            idx_b = n_g + 2 * pair_i + 1
            txts_a = group_txts[idx_a]
            txts_b = group_txts[idx_b]

            # Frozen reverse byte-normalized LL for all 4 (x, y) pairs
            rev_prompts_a = [
                build_prompt(
                    {"src": y, "src_lang": "nah", "tgt_lang": cp.src_lang, "variant": cp.variant}
                )
                for y in txts_a
            ]
            rev_prompts_b = [
                build_prompt(
                    {"src": y, "src_lang": "nah", "tgt_lang": cp.src_lang, "variant": cp.variant}
                )
                for y in txts_b
            ]
            s_aa = _batched_ref_byte_ll(
                model,
                tokenizer,
                [(p, cp.src_a) for p in rev_prompts_a],
                pad_id=pad_id,
                microbatch_seqs=args.microbatch_seqs,
            )
            s_ba = _batched_ref_byte_ll(
                model,
                tokenizer,
                [(p, cp.src_b) for p in rev_prompts_a],
                pad_id=pad_id,
                microbatch_seqs=args.microbatch_seqs,
            )
            s_bb = _batched_ref_byte_ll(
                model,
                tokenizer,
                [(p, cp.src_b) for p in rev_prompts_b],
                pad_id=pad_id,
                microbatch_seqs=args.microbatch_seqs,
            )
            s_ab = _batched_ref_byte_ll(
                model,
                tokenizer,
                [(p, cp.src_a) for p in rev_prompts_b],
                pad_id=pad_id,
                microbatch_seqs=args.microbatch_seqs,
            )

            # Counterfactual discrimination margin for each candidate!
            cf_a = [a - b for a, b in zip(s_aa, s_ba, strict=True)]
            cf_b = [b - a for b, a in zip(s_bb, s_ab, strict=True)]
            cf_margins_step.extend(cf_a)
            cf_margins_step.extend(cf_b)

            # Combine with RL-4 base reward (55% RT + 45% Self-MBR) + cf_weight * Z(cf_margin)
            for idx_side, txts_s, rt_s, cf_s in (
                (idx_a, txts_a, s_aa, cf_a),
                (idx_b, txts_b, s_bb, cf_b),
            ):
                mbr_s = _self_mbr(txts_s)
                z_rt = _zscore_list(rt_s)
                z_mbr = _zscore_list(mbr_s)
                z_cf = _zscore_list(cf_s)
                r_side = [
                    (1.0 - args.cf_weight) * (0.55 * z_rt[k] + 0.45 * z_mbr[k])
                    + args.cf_weight * z_cf[k]
                    for k in range(g)
                ]
                all_r.extend(r_side)
                advs, _ = compute_dr_grpo_advantages(r_side, group_size=g)
                if max(abs(a) for a in advs) >= 1e-4:
                    for tok_ids, adv in zip(group_ids[idx_side], advs, strict=True):
                        kept.append(
                            (
                                prompt_id_lists[idx_side] + tok_ids,
                                len(prompt_id_lists[idx_side]),
                                adv,
                            )
                        )

        if not kept:
            continue

        # Precompute old & frozen ref logprobs, then run CISPO update
        mb_sz = args.microbatch_seqs
        mb_cache: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []
        model.eval()
        _set_use_cache(model, False)
        for s in range(0, len(kept), mb_sz):
            ch = kept[s : s + mb_sz]
            max_l = max(len(c[0]) for c in ch)
            mb_ids = torch.full((len(ch), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(ch), max_l - 1), dtype=torch.float32)
            mb_adv = torch.tensor([c[2] for c in ch], dtype=torch.float32)
            for i, (seq, plen, _) in enumerate(ch):
                mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
            mb_ids_g = mb_ids.to("cuda", non_blocking=True)
            mb_mask_g = mb_mask.to("cuda", non_blocking=True)
            with torch.inference_mode():
                old_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                ).cpu()
                with disable_4b_rslora(model):
                    ref_lp = compute_4b_chunked_token_logprobs(
                        model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                    ).cpu()
            mb_cache.append((mb_ids, mb_mask, mb_adv, old_lp, ref_lp))

        lr_mult = lr_schedule_multiplier(
            step - 1, args.total_steps, schedule="cosine", warmup_frac=0.06, min_ratio=0.10
        )
        opt.set_lr_multiplier(lr_mult)
        total_n = float(len(kept))
        kl_acc = 0.0
        clip_acc = 0.0
        gnorm = 0.0

        for ep in range(args.ppo_epochs):
            model.train()
            _set_use_cache(model, False)
            opt.zero_grad()
            ep_kl = 0.0
            ep_clip = 0.0
            for mb_ids, mb_mask, mb_adv, old_lp, ref_lp in mb_cache:
                w = float(mb_ids.shape[0]) / total_n
                mb_ids_g = mb_ids.to("cuda", non_blocking=True)
                mb_mask_g = mb_mask.to("cuda", non_blocking=True)
                cur_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=True
                )
                loss, st = compute_cispo_loss(
                    cur_lp,
                    old_lp.to("cuda", non_blocking=True),
                    ref_lp.to("cuda", non_blocking=True),
                    mb_mask_g,
                    mb_adv.to("cuda", non_blocking=True),
                    eps_low=0.15,
                    eps_high=0.28,
                    beta_kl=args.beta_kl,
                )
                (loss * w).backward()
                ep_kl += st["kl_mean"] * w
                ep_clip += st["clip_frac"] * w
            gnorm = float(opt.step(max_grad_norm=1.0))
            if ep == args.ppo_epochs - 1:
                kl_acc, clip_acc = ep_kl, ep_clip
        del mb_cache

        mean_cf = sum(cf_margins_step) / max(1, len(cf_margins_step))
        dt = time.time() - st0
        rec = {
            "step": step,
            "cf_margin": round(mean_cf, 4),
            "kl": round(kl_acc, 4),
            "clip": round(clip_acc, 3),
            "gnorm": round(gnorm, 3),
            "gen_s": round(t_gen, 1),
            "step_s": round(dt, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == 1 or step == args.total_steps:
            print(
                f"[cf-rl] step {step:3d}/{args.total_steps} | cf_margin={mean_cf:+.4f} "
                f"kl={kl_acc:.4f} clip={clip_acc:.1%} gn={gnorm:.3f} ({dt:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            _save_adapter_state(model, args.output_dir / f"step_{step:04d}_adapter", rec)
            model.eval()
            _set_use_cache(model, True)
            dev_summary = evaluate_suite(
                model,
                tokenizer,
                benchmarks_data,
                bench_keys=dev_keys,
                max_samples=args.dev_samples,
                batch_size=64,
                max_new_tokens=160,
            )
            dev_summary["model"] = f"{args.model}@cfrl-step{step}"
            (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                json.dumps(dev_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            cur_to_nah = float(dev_summary["mean_chrfpp_to_nah"])
            am = dev_summary["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
            print(
                f"[cf-rl] FULL DEV step {step}: ALL={dev_summary['mean_chrfpp_all']} | "
                f"->NAH={cur_to_nah} (INALI={dev_summary['mean_chrfpp_to_nah_inali']}) | "
                f"NAH->={dev_summary['mean_chrfpp_from_nah']} | AMNLP={am}",
                flush=True,
            )
            if cur_to_nah > best_to_nah:
                best_to_nah = cur_to_nah
                _save_adapter_state(model, args.output_dir / "best_dev_adapter", rec)
                _export_merged_copy(
                    model, tokenizer, args.model, args.output_dir / "best_dev_merged"
                )
                print(f"[cf-rl] NEW BEST ->NAH ({cur_to_nah})!", flush=True)

    print(f"[cf-rl] DONE in {(time.time() - t0) / 60:.1f}m | best_to_nah={best_to_nah}", flush=True)


if __name__ == "__main__":
    main()
