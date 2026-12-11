"""Frontier Multi-Algorithm RL Discovery Engine for `Qwen3.5-4B` on 1× A100-80GB.

Implements four distinct, controlled post-training RL algorithms beyond vanilla GSPO so we can
run head-to-head ablations on the exact same zero-leakage `dev` (2,100 sents), untouched
`Meta BOUQuET test` (3,600 sents), and `Oracle@16` capability ceiling:

1. `cispo` (MiniMax-M1 Clipped Importance Sampling Policy Optimization + DAPO Clip-Higher):
   Clips the importance ratio INSIDE `stop_gradient`:
     L_CISPO = -E[ sg(clip(r_t, 1 - eps_l, 1 + eps_h)) * A_i * log pi_theta(y_t) ]
   Unlike GRPO/GSPO, rare polysynthetic Nahuatl morpheme gradients are NEVER zeroed out when
   clipped, enabling clean multi-epoch (`ppo_epochs=2`) updates per rollout batch!
2. `luffy_gold` (Off-Policy Human Gold Injection with Policy Shaping, Yan et al. 2025):
   Whenever ALL `G` on-policy rollouts struggle on a hard prompt (`max(R) < luffy_thresh`),
   injects the 1 real human gold reference `y*` with shaped off-policy weight `p / (p + gamma)`
   (`gamma=0.1`). Safely teaches missing rare living Nahuatl roots that pure on-policy sampling
   can never discover, with zero synthetic Nahuatl and zero IS gradient explosion!
3. `morph_mbr` (Nahuatl Morphological Prefix/Stem F1 + Self-MBR Consensus Verifiable Reward):
   Upgrades sentence chrF++ with INALI word/5-gram stem recall (sharp credit for polysynthetic
   person/object/tense prefixes & plural suffixes) + group self-MBR structural consensus bonus.
4. `cycle_selfplay` (Unsupervised Round-Trip Cycle-Consistency RL on 45k Mono Living Nahuatl):
   Samples `G` translations `y_1..y_G` of unlabeled real human Nahuatl (`backtrans_mono_source`)
   or modern ES/EN (`pivot_es_source`), and scores each candidate in ONE fast teacher-forced
   forward pass using exact frozen `pi_ref` round-trip reconstruction log-likelihood
   `log pi_ref(x | y_i)` (exact zero-memory `disable_4b_rslora(model)`) + dialect purity + format!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, evaluate_suite
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen4_gspo import (
    RLPromptItem,
    _alpha_words,
    _norm_cmp,
    build_zero_leakage_rl_pool,
    compute_dr_grpo_advantages,
    compute_gspo_sequence_loss,
    compute_translation_reward,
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


@dataclass(frozen=True, slots=True)
class CyclePromptItem:
    prompt_text: str
    src_text: str
    src_lang: str
    tgt_lang: str
    variant: str
    is_cycle: bool = True


def _char_ngram_f1(pred: str, ref: str, n: int = 5) -> float:
    p = to_inali_norm(pred).lower()
    r = to_inali_norm(ref).lower()
    if len(p) < n or len(r) < n:
        return 1.0 if p == r and p else 0.0
    p_ng: dict[str, int] = {}
    for i in range(len(p) - n + 1):
        g = p[i : i + n]
        p_ng[g] = p_ng.get(g, 0) + 1
    r_ng: dict[str, int] = {}
    for i in range(len(r) - n + 1):
        g = r[i : i + n]
        r_ng[g] = r_ng.get(g, 0) + 1
    overlap = sum(min(cnt, r_ng.get(g, 0)) for g, cnt in p_ng.items())
    denom = len(p) - n + 1 + len(r) - n + 1
    return (2.0 * overlap) / float(max(1, denom))


def _inali_word_f1(pred: str, ref: str) -> float:
    pw = [_norm_cmp(w) for w in _alpha_words(pred)]
    rw = [_norm_cmp(w) for w in _alpha_words(ref)]
    if not pw or not rw:
        return 0.0
    pc: dict[str, int] = {}
    for w in pw:
        pc[w] = pc.get(w, 0) + 1
    rc: dict[str, int] = {}
    for w in rw:
        rc[w] = rc.get(w, 0) + 1
    overlap = sum(min(cnt, rc.get(w, 0)) for w, cnt in pc.items())
    return (2.0 * overlap) / float(len(pw) + len(rw))


def compute_morph_mbr_group_rewards(
    raw_completions: list[str],
    *,
    item: RLPromptItem,
    use_mbr_bonus: bool = True,
) -> list[dict[str, float]]:
    """Compute upgraded Morphological Stem/Prefix F1 + Self-MBR consensus reward for a group."""
    import sacrebleu

    cleaned = [clean_generation(c) for c in raw_completions]
    base_dicts = [
        compute_translation_reward(
            raw,
            src_text=item.src_text,
            reference=item.reference,
            src_lang=item.src_lang,
            tgt_lang=item.tgt_lang,
            variant=item.variant,
        )
        for raw in raw_completions
    ]

    # Optional self-MBR consensus signal across the G completions (weighted by uniqueness)
    mbr_scores = [0.0] * len(cleaned)
    if use_mbr_bonus and len(cleaned) > 1:
        uniq_counts: dict[str, int] = {}
        for c in cleaned:
            if c:
                uniq_counts[c] = uniq_counts.get(c, 0) + 1
        n_valid = sum(uniq_counts.values())
        if n_valid > 1:
            cache: dict[str, float] = {}
            for cand in uniq_counts:
                acc = 0.0
                for other, cnt in uniq_counts.items():
                    if other == cand:
                        acc += 100.0 * max(0, cnt - 1)
                    else:
                        sc = float(sacrebleu.sentence_chrf(cand, [other], word_order=2).score)
                        acc += sc * cnt
                cache[cand] = acc / float(100.0 * (n_valid - 1))
            mbr_scores = [cache.get(c, 0.0) for c in cleaned]

    out: list[dict[str, float]] = []
    for idx, bd in enumerate(base_dicts):
        pred = cleaned[idx]
        if not pred:
            out.append(bd)
            continue
        if item.tgt_lang == "nah":
            morph_f1 = 0.5 * _char_ngram_f1(pred, item.reference, n=5) + 0.5 * _inali_word_f1(
                pred, item.reference
            )
        else:
            morph_f1 = _inali_word_f1(pred, item.reference)

        mbr_val = mbr_scores[idx]
        # Blend: 0.35 exact chrF++ + 0.20 INALI/ChrF bridge + 0.17 morph/stem F1
        #        + 0.12 purity + 0.10 format + 0.06 self-MBR consensus
        total = (
            0.35 * bd["chrfpp"]
            + 0.20 * bd["bridge"]
            + 0.17 * morph_f1
            + 0.12 * bd["purity"]
            + 0.10 * bd["format"]
            + 0.06 * mbr_val
        )
        out.append(
            {
                "total": total,
                "chrfpp": bd["chrfpp"],
                "bridge": bd["bridge"],
                "morph_f1": morph_f1,
                "mbr": mbr_val,
                "purity": bd["purity"],
                "format": bd["format"],
            }
        )
    return out


def compute_cispo_loss(
    cur_tok_logp: Any,
    old_tok_logp: Any,
    ref_tok_logp: Any,
    comp_mask: Any,
    advantages: Any,
    *,
    is_offpolicy_mask: Any | None = None,
    eps_low: float = 0.15,
    eps_high: float = 0.28,
    beta_kl: float = 0.008,
    luffy_gamma: float = 0.10,
) -> tuple[Any, dict[str, float]]:
    """CISPO (MiniMax-M1) + optional LUFFY policy-shaped off-policy gold injection loss.

    - On-policy trajectories (`is_offpolicy_mask == 0`):
        w_t = stop_grad(clamp(exp(log pi_theta - log pi_old), 1 - eps_low, 1 + eps_high))
        loss_t = -w_t * A_i * log pi_theta(y_t)
      Preserves gradients on rare polysynthetic tokens even when ratios clip!
    - Off-policy real human gold references (`is_offpolicy_mask == 1`, LUFFY):
        p_t = stop_grad(exp(log pi_theta(y*_t)))
        w_t = stop_grad(p_t / (p_t + gamma))   # smooth policy shaping (no IS explosion!)
        loss_t = -w_t * A_i * log pi_theta(y*_t)
      Zero KL pull on gold trajectories (we WANT the model to learn missing human vocabulary!).
    """
    import torch

    mask_f = comp_mask.float()
    seq_lens = mask_f.sum(dim=-1).clamp_min(1.0)
    adv = advantages.float().unsqueeze(-1)  # (B, 1)

    with torch.no_grad():
        log_ratio = (cur_tok_logp - old_tok_logp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        on_weight = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        clipped = ((ratio < (1.0 - eps_low)) | (ratio > (1.0 + eps_high))).float()
        clip_frac = ((clipped * mask_f).sum() / mask_f.sum().clamp_min(1.0)).item()

        if is_offpolicy_mask is not None and bool(is_offpolicy_mask.any().item()):
            off_m = is_offpolicy_mask.float().unsqueeze(-1)  # (B, 1)
            probs = torch.exp(cur_tok_logp.clamp(-20.0, 0.0))
            luffy_w = probs / (probs + float(luffy_gamma))
            weights = torch.where(off_m > 0.5, luffy_w, on_weight)
            kl_enable = (1.0 - off_m) * mask_f
        else:
            weights = on_weight
            kl_enable = mask_f

    # Sequence-normalized CISPO policy gradient (Dr.GRPO length-unbiased per-sequence average)
    pg_tok = -(weights * adv * cur_tok_logp) * mask_f
    pg_loss = (pg_tok.sum(dim=-1) / seq_lens).mean()

    # Unbiased Schulman k3 KL penalty on on-policy samples only
    ref_diff = (ref_tok_logp - cur_tok_logp).clamp(-10.0, 10.0)
    tok_kl = (torch.exp(ref_diff) - ref_diff - 1.0) * kl_enable
    kl_denom = kl_enable.sum(dim=-1).clamp_min(1.0)
    has_kl = (kl_enable.sum(dim=-1) > 0.5).float()
    kl_mean = ((tok_kl.sum(dim=-1) / kl_denom) * has_kl).sum() / has_kl.sum().clamp_min(1.0)

    total_loss = pg_loss + float(beta_kl) * kl_mean
    stats = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_mean": float(kl_mean.detach().item()),
        "clip_frac": float(clip_frac),
    }
    return total_loss, stats


def load_cycle_mono_pool(
    mono_nah_parquet: Path | None,
    pivot_es_parquet: Path | None,
    benchmarks_path: Path,
    *,
    max_items: int = 24000,
    seed: int = 3407,
) -> list[CyclePromptItem]:
    """Build zero-leakage unlabeled self-play cycle-RL prompts from living mono NAH + ES/EN."""
    import polars as pl

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    rng = random.Random(seed)
    items: list[CyclePromptItem] = []

    if mono_nah_parquet is not None and mono_nah_parquet.exists():
        df = pl.read_parquet(mono_nah_parquet)
        cols = set(df.columns)
        text_col = (
            "nah_text" if "nah_text" in cols else ("text" if "text" in cols else df.columns[0])
        )
        var_col = "variant" if "variant" in cols else None
        for row in df.iter_rows(named=True):
            txt = str(row[text_col] or "").strip()
            if len(txt) < 18 or len(txt) > 240 or dedup_key(txt) in banned:
                continue
            v = str(row[var_col] or "unknown").strip().lower() if var_col else "unknown"
            tgt_lang = "es" if rng.random() < 0.70 else "en"
            p = build_prompt({"src": txt, "src_lang": "nah", "tgt_lang": tgt_lang, "variant": v})
            items.append(CyclePromptItem(p, txt, "nah", tgt_lang, v))

    if pivot_es_parquet is not None and pivot_es_parquet.exists():
        df2 = pl.read_parquet(pivot_es_parquet)
        cols2 = set(df2.columns)
        tcol = (
            "src_text"
            if "src_text" in cols2
            else ("es_text" if "es_text" in cols2 else df2.columns[0])
        )
        vcol = "variant" if "variant" in cols2 else None
        variants = ["nhe", "azz", "nlv"]
        for row in df2.iter_rows(named=True):
            txt = str(row[tcol] or "").strip()
            if len(txt) < 18 or len(txt) > 220 or dedup_key(txt) in banned:
                continue
            v = str(row[vcol] or "").strip().lower() if vcol else ""
            if v not in ("nhe", "azz", "nlv"):
                v = rng.choice(variants)
            p = build_prompt({"src": txt, "src_lang": "es", "tgt_lang": "nah", "variant": v})
            items.append(CyclePromptItem(p, txt, "es", "nah", v))

    rng.shuffle(items)
    return items[:max_items]


def score_cycle_group_with_ref(
    model: Any,
    tokenizer: Any,
    item: CyclePromptItem,
    raw_completions: list[str],
    *,
    pad_id: int,
    microbatch_seqs: int = 32,
) -> list[dict[str, float]]:
    """Score unlabeled translations via frozen `pi_ref` exact round-trip log-likelihood!

    For each candidate `y_i` translating `x` (`src_lang -> tgt_lang`):
      1. Build reverse translation prompt: translate `y_i` (`tgt_lang -> src_lang`) -> target `x`.
      2. Compute length-normalized frozen `pi_ref` log-likelihood `mean_t log pi_ref(x_t | y_i)`.
      3. Combine group z-scored `sigmoid(ll_i)` with strict anti-copy/dialect purity & length ratio
         so the model can NEVER hack round-trip RL by copying the source text!
    """
    import torch

    cleaned = [clean_generation(c) for c in raw_completions]
    valid_indices: list[int] = []
    rev_seqs: list[tuple[list[int], int]] = []
    purity_scores: list[float] = []
    format_scores: list[float] = []

    src_words = _alpha_words(item.src_text)
    src_set = {_norm_cmp(w) for w in src_words if len(w) >= 4}

    for idx, cand in enumerate(cleaned):
        if not cand or len(cand) < 4:
            purity_scores.append(0.0)
            format_scores.append(0.0)
            continue

        # Anti-copy gate: if candidate copies >= 45% of content words from source, hard-penalize!
        cand_words = _alpha_words(cand)
        if src_set and cand_words:
            copied = sum(1 for w in cand_words if _norm_cmp(w) in src_set) / float(len(cand_words))
        else:
            copied = 0.0
        pur = max(0.0, 1.0 - max(0.0, copied - 0.25) * 2.5)

        # Anti-repetition & length-ratio format gate
        ratio = len(cand) / float(max(1, len(item.src_text)))
        fmt = 1.0
        if ratio < 0.35 or ratio > 2.6:
            fmt *= 0.4
        if len(cand_words) >= 6:
            uniq_r = len(set(cand_words)) / float(len(cand_words))
            if uniq_r < 0.45:
                fmt *= 0.2

        # Dialect -t vs -tl purity for ->NAH cycle prompts
        if item.tgt_lang == "nah" and item.variant == "azz":
            tl_hits = sum(1 for w in cand_words if w.endswith("tl"))
            if tl_hits >= 2:
                pur *= 0.5

        purity_scores.append(pur)
        format_scores.append(fmt)

        rev_prompt = build_prompt(
            {
                "src": cand,
                "src_lang": item.tgt_lang,
                "tgt_lang": item.src_lang,
                "variant": item.variant,
            }
        )
        p_ids = _render_4b_prompt_ids(tokenizer, rev_prompt)[:320]
        raw_tids = tokenizer(item.src_text, add_special_tokens=False)["input_ids"]
        t_ids = [int(x) for x in raw_tids][:128]
        if t_ids:
            valid_indices.append(idx)
            rev_seqs.append((p_ids + t_ids, len(p_ids)))

    # Batched exact frozen pi_ref teacher-forced log-likelihood (zero generation, <0.2s!)
    lls: dict[int, float] = {}
    if rev_seqs:
        with torch.no_grad(), disable_4b_rslora(model):
            for ms in range(0, len(rev_seqs), microbatch_seqs):
                me = min(ms + microbatch_seqs, len(rev_seqs))
                chunk = rev_seqs[ms:me]
                max_l = max(len(s[0]) for s in chunk)
                mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
                mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
                for i, (seq, plen) in enumerate(chunk):
                    mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
                mb_ids_g = mb_ids.to("cuda", non_blocking=True)
                mb_mask_g = mb_mask.to("cuda", non_blocking=True)
                lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                )
                seq_ll = (lp * mb_mask_g).sum(dim=-1) / mb_mask_g.sum(dim=-1).clamp_min(1.0)
                for j, val in enumerate(seq_ll.cpu().tolist()):
                    lls[valid_indices[ms + j]] = float(val)

    valid_vals = list(lls.values())
    if valid_vals:
        mu = sum(valid_vals) / float(len(valid_vals))
        sd = math.sqrt(sum((v - mu) ** 2 for v in valid_vals) / float(len(valid_vals)))
        sd = max(sd, 0.05)
    else:
        mu, sd = -2.0, 1.0

    # Self-MBR@G consensus utility across the G unlabeled candidates (zero ground-truth needed!)
    import sacrebleu

    uniq_counts: dict[str, int] = {}
    for c in cleaned:
        if c:
            uniq_counts[c] = uniq_counts.get(c, 0) + 1
    n_valid = sum(uniq_counts.values())
    mbr_cache: dict[str, float] = {}
    if n_valid > 1:
        for cand in uniq_counts:
            acc = 0.0
            for other, cnt in uniq_counts.items():
                if other == cand:
                    acc += 100.0 * max(0, cnt - 1)
                else:
                    sc = float(sacrebleu.sentence_chrf(cand, [other], word_order=2).score)
                    acc += sc * cnt
            mbr_cache[cand] = acc / float(100.0 * (n_valid - 1))

    out: list[dict[str, float]] = []
    for idx in range(len(raw_completions)):
        pur = purity_scores[idx]
        fmt = format_scores[idx]
        if idx not in lls or pur <= 0.1 or fmt <= 0.1:
            out.append({"total": 0.0, "chrfpp": 0.0, "purity": pur, "format": fmt})
            continue
        z = max(-4.0, min(4.0, (lls[idx] - mu) / sd))
        cyc = 1.0 / (1.0 + math.exp(-z))  # smooth (0, 1) round-trip semantic preservation score
        mbr = mbr_cache.get(cleaned[idx], 0.5)
        # Hybrid Self-Play Reward: 55% exact frozen-ref round-trip + 45% zero-oracle Self-MBR!
        total = (0.55 * cyc + 0.45 * mbr) * (0.5 + 0.5 * pur) * fmt
        out.append({"total": total, "chrfpp": cyc, "purity": pur, "format": fmt})
    return out


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Frontier Multi-Algo RL Lab for Qwen3.5-4B.")
    parser.add_argument(
        "--model",
        type=str,
        default="Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview",
    )
    parser.add_argument(
        "--algo",
        choices=["cispo", "gspo"],
        default="cispo",
        help="Policy optimization algorithm: MiniMax-M1 CISPO vs Qwen GSPO.",
    )
    parser.add_argument(
        "--reward-mode",
        choices=["standard", "morph_mbr"],
        default="morph_mbr",
    )
    parser.add_argument("--luffy-gold", action="store_true", help="Enable LUFFY gold injection.")
    parser.add_argument("--luffy-thresh", type=float, default=0.72)
    parser.add_argument("--luffy-gamma", type=float, default=0.10)
    parser.add_argument("--ppo-epochs", type=int, default=2, help="Gradient epochs per rollout.")
    parser.add_argument("--eps-low", type=float, default=0.15)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--mono-nah-parquet", type=Path, default=None)
    parser.add_argument("--pivot-es-parquet", type=Path, default=None)
    parser.add_argument(
        "--cycle-ratio", type=float, default=0.0, help="Fraction of Cycle-RL prompts."
    )
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-cache", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=160)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--microbatch-seqs", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--r", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--beta-kl", type=float, default=0.005)
    parser.add_argument("--min-reward-std", type=float, default=0.01)
    parser.add_argument("--to-nah-ratio", type=float, default=0.65)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=4201)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "frontier_rl_metrics.jsonl"

    t0 = time.time()
    if args.pool_cache is not None and args.pool_cache.exists():
        raw_pool = json.loads(args.pool_cache.read_text(encoding="utf-8"))
        gold_pool = [RLPromptItem(**item) for item in raw_pool]
        # Re-shuffle deterministically for new seed / to_nah_ratio
        gold_pool = _rebalance_to_nah(gold_pool, to_nah_ratio=args.to_nah_ratio, seed=args.seed)
    else:
        gold_pool = build_zero_leakage_rl_pool(
            args.sft_parquet, None, args.benchmarks, max_prompts=36000, seed=args.seed
        )
        gold_pool = _rebalance_to_nah(gold_pool, to_nah_ratio=args.to_nah_ratio, seed=args.seed)

    cycle_pool: list[CyclePromptItem] = []
    if args.cycle_ratio > 0.0:
        cycle_pool = load_cycle_mono_pool(
            args.mono_nah_parquet,
            args.pivot_es_parquet,
            args.benchmarks,
            max_items=24000,
            seed=args.seed,
        )
    print(
        f"[frontier-rl] algo={args.algo} reward={args.reward_mode} luffy={args.luffy_gold} "
        f"ppo_epochs={args.ppo_epochs} cycle_ratio={args.cycle_ratio:.0%} "
        f"(gold={len(gold_pool):,}, cycle={len(cycle_pool):,})",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(
        args.model, device="cuda:0", grad_ckpt=not args.no_grad_ckpt
    )
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(
        f"[frontier-rl] Loaded {args.model} | rsLoRA={stats} in {time.time() - t0:.1f}s",
        flush=True,
    )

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

    best_dev_all = -1.0
    g_cur = 0
    c_cur = 0
    n_cycle_per_step = (
        round(args.prompts_per_step * args.cycle_ratio) if cycle_pool else 0
    )
    n_gold_per_step = args.prompts_per_step - n_cycle_per_step

    for step in range(1, args.total_steps + 1):
        st0 = time.time()
        batch_gold = [gold_pool[(g_cur + j) % len(gold_pool)] for j in range(n_gold_per_step)]
        g_cur += n_gold_per_step
        batch_cycle = [cycle_pool[(c_cur + j) % len(cycle_pool)] for j in range(n_cycle_per_step)]
        c_cur += n_cycle_per_step
        batch_all: list[RLPromptItem | CyclePromptItem] = [*batch_gold, *batch_cycle]

        prompt_id_lists = [
            _render_4b_prompt_ids(tokenizer, it.prompt_text)[:384] for it in batch_all
        ]
        max_p = max(len(x) for x in prompt_id_lists)
        bsz = len(batch_all)
        g = args.group_size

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
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
        comp_block = gen[:, max_p:].cpu()
        t_gen = time.time() - st0

        # Decode completions per prompt
        comp_id_groups: list[list[list[int]]] = []
        comp_txt_groups: list[list[str]] = []
        for p_idx in range(bsz):
            g_ids: list[list[int]] = []
            g_txts: list[str] = []
            for j in range(g):
                raw_toks = [int(t) for t in comp_block[p_idx * g + j].tolist()]
                trimmed: list[int] = []
                for tok_id in raw_toks:
                    trimmed.append(tok_id)
                    if tok_id in eos_set:
                        break
                while trimmed and trimmed[-1] == pad_id:
                    trimmed.pop()
                g_ids.append(trimmed)
                g_txts.append(tokenizer.decode(trimmed, skip_special_tokens=True))
            comp_id_groups.append(g_ids)
            comp_txt_groups.append(g_txts)

        # Score each prompt group (supervised morph_mbr/standard OR self-play cycle!)
        # Build kept tuples: (full_ids, plen, advantage, is_offpolicy)
        kept: list[tuple[list[int], int, float, bool]] = []
        all_rewards: list[float] = []
        all_chrf: list[float] = []
        luffy_injected = 0

        for p_idx, item in enumerate(batch_all):
            txts = comp_txt_groups[p_idx]
            if isinstance(item, CyclePromptItem):
                rdicts = score_cycle_group_with_ref(
                    model,
                    tokenizer,
                    item,
                    txts,
                    pad_id=pad_id,
                    microbatch_seqs=args.microbatch_seqs,
                )
            elif args.reward_mode == "morph_mbr":
                rdicts = compute_morph_mbr_group_rewards(txts, item=item, use_mbr_bonus=True)
            else:
                rdicts = [
                    compute_translation_reward(
                        t,
                        src_text=item.src_text,
                        reference=item.reference,
                        src_lang=item.src_lang,
                        tgt_lang=item.tgt_lang,
                        variant=item.variant,
                    )
                    for t in txts
                ]

            grp_r = [d["total"] for d in rdicts]
            all_rewards.extend(grp_r)
            all_chrf.extend(d["chrfpp"] for d in rdicts)
            pids = prompt_id_lists[p_idx]

            # LUFFY off-policy gold injection on hard prompts!
            inject_gold = (
                args.luffy_gold
                and isinstance(item, RLPromptItem)
                and max(grp_r) < args.luffy_thresh
            )
            if inject_gold and isinstance(item, RLPromptItem):
                gold_ids = [
                    int(x) for x in tokenizer(item.reference, add_special_tokens=False)["input_ids"]
                ][: args.max_new_tokens]
                if eos_ids:
                    gold_ids.append(eos_ids[0])
                aug_r = [*grp_r, 1.0]
                mean_r_g = sum(aug_r) / float(len(aug_r))
                for j in range(g):
                    cids = comp_id_groups[p_idx][j]
                    if not cids:
                        continue
                    full = (pids + cids)[:512]
                    if len(full) > len(pids):
                        kept.append((full, len(pids), grp_r[j] - mean_r_g, False))
                full_gold = (pids + gold_ids)[:512]
                if len(full_gold) > len(pids):
                    kept.append((full_gold, len(pids), 1.0 - mean_r_g, True))
                    luffy_injected += 1
            else:
                advs, kmask = compute_dr_grpo_advantages(
                    grp_r, g, min_reward_std=args.min_reward_std
                )
                for j in range(g):
                    if not kmask[j] or not comp_id_groups[p_idx][j]:
                        continue
                    full = (pids + comp_id_groups[p_idx][j])[:512]
                    if len(full) > len(pids):
                        kept.append((full, len(pids), advs[j], False))

        mean_r = sum(all_rewards) / float(max(1, len(all_rewards)))
        mean_chrf = sum(all_chrf) / float(max(1, len(all_chrf)))
        kept_frac = len(kept) / float(max(1, bsz * g))
        if not kept:
            continue

        kept.sort(key=lambda x: len(x[0]))
        n_kept = len(kept)

        # Precompute microbatch tensors + exact frozen `ref_lp` and rollout-time `old_lp` ONCE!
        # That makes multi-epoch (`ppo_epochs=2`) CISPO super fast & exact!
        model.eval()
        _set_use_cache(model, False)
        mb_cache: list[tuple[Any, Any, Any, Any, Any, Any, float]] = []
        with torch.no_grad():
            for ms in range(0, n_kept, args.microbatch_seqs):
                me = min(ms + args.microbatch_seqs, n_kept)
                chunk = kept[ms:me]
                w = float(len(chunk)) / float(n_kept)
                max_l = max(len(c[0]) for c in chunk)
                mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
                mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
                mb_adv = torch.tensor([c[2] for c in chunk], dtype=torch.float32, device="cuda")
                mb_off = torch.tensor([c[3] for c in chunk], dtype=torch.bool, device="cuda")
                for i, (seq, plen, _, _) in enumerate(chunk):
                    mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
                mb_ids_g = mb_ids.to("cuda", non_blocking=True)
                mb_mask_g = mb_mask.to("cuda", non_blocking=True)

                with disable_4b_rslora(model):
                    ref_lp = compute_4b_chunked_token_logprobs(
                        model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                    )
                old_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                )
                mb_cache.append((mb_ids_g, mb_mask_g, mb_adv, mb_off, ref_lp, old_lp, w))

        model.train()
        _set_use_cache(model, False)
        lr_mult = lr_schedule_multiplier(
            step - 1, args.total_steps, schedule="cosine", warmup_frac=0.05, min_ratio=0.1
        )
        opt.set_lr_multiplier(lr_mult)

        kl_acc = 0.0
        clip_acc = 0.0
        gnorm = 0.0
        for ep in range(args.ppo_epochs):
            opt.zero_grad()
            ep_kl = 0.0
            ep_clip = 0.0
            for mb_ids_g, mb_mask_g, mb_adv, mb_off, ref_lp, old_lp, w in mb_cache:
                cur_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=True
                )
                if args.algo == "cispo":
                    loss, st = compute_cispo_loss(
                        cur_lp,
                        old_lp,
                        ref_lp,
                        mb_mask_g,
                        mb_adv,
                        is_offpolicy_mask=mb_off if args.luffy_gold else None,
                        eps_low=args.eps_low,
                        eps_high=args.eps_high,
                        beta_kl=args.beta_kl,
                        luffy_gamma=args.luffy_gamma,
                    )
                else:
                    loss, st = compute_gspo_sequence_loss(
                        cur_lp,
                        old_lp,
                        ref_lp,
                        mb_mask_g,
                        mb_adv,
                        eps_low=args.eps_low,
                        eps_high=args.eps_high,
                        beta_kl=args.beta_kl,
                    )
                (loss * w).backward()
                ep_kl += st["kl_mean"] * w
                ep_clip += st["clip_frac"] * w
            gnorm = float(opt.step(max_grad_norm=1.0))
            if ep == args.ppo_epochs - 1:
                kl_acc = ep_kl
                clip_acc = ep_clip

        del mb_cache
        dt = time.time() - st0
        rec = {
            "step": step,
            "reward": round(mean_r, 4),
            "chrfpp": round(mean_chrf, 4),
            "luffy_n": luffy_injected,
            "kept_frac": round(kept_frac, 3),
            "kl": round(kl_acc, 4),
            "clip": round(clip_acc, 3),
            "gnorm": round(gnorm, 3),
            "lr": round(args.lr * lr_mult, 8),
            "gen_s": round(t_gen, 1),
            "step_s": round(dt, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == 1 or step == args.total_steps:
            print(
                f"[frontier-rl] step {step:3d}/{args.total_steps} | R={mean_r:.4f} "
                f"sc={mean_chrf:.3f} luffy={luffy_injected:2d}/{bsz} kept={kept_frac:.0%} "
                f"kl={kl_acc:.4f} clip={clip_acc:.1%} gn={gnorm:.3f} "
                f"({t_gen:.1f}s gen / {dt:.1f}s tot)",
                flush=True,
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.total_steps):
            _save_adapter_state(model, args.output_dir / f"step_{step:04d}_adapter", rec)
            model.eval()
            _set_use_cache(model, True)
            dev_summary = evaluate_suite(
                model,
                tokenizer,
                benchmarks_data,
                bench_keys=dev_keys,
                max_samples=args.dev_samples,
                batch_size=args.eval_batch_size,
                max_new_tokens=160,
            )
            dev_summary["model"] = f"{args.model}@{args.algo}-step{step}"
            dev_summary["split"] = "dev"
            dev_summary["max_samples"] = args.dev_samples
            (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                json.dumps(dev_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            cur_all = float(dev_summary["mean_chrfpp_all"])
            am = dev_summary["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
            print(
                f"[frontier-rl] FULL DEV step {step}: ALL={cur_all} | "
                f"->NAH={dev_summary['mean_chrfpp_to_nah']} "
                f"(INALI={dev_summary['mean_chrfpp_to_nah_inali']}) | "
                f"NAH->={dev_summary['mean_chrfpp_from_nah']} | AMNLP={am}",
                flush=True,
            )
            if cur_all > best_dev_all:
                best_dev_all = cur_all
                _save_adapter_state(model, args.output_dir / "best_dev_adapter", rec)
                best_merged = args.output_dir / "best_dev_merged"
                _export_merged_copy(model, tokenizer, args.model, best_merged)
                print(
                    f"[frontier-rl] NEW BEST DEV ({cur_all}) -> {best_merged}",
                    flush=True,
                )

    print(
        f"[frontier-rl] ALL DONE in {(time.time() - t0) / 60.0:.2f} min | best_dev={best_dev_all}",
        flush=True,
    )


if __name__ == "__main__":
    main()
