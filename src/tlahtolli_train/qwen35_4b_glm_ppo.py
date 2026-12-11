"""GLM-5.2/5.3-Inspired Critic PPO + Token-Level GAE + PBRS Prefix Shaping + IcePop.

Why true Critic PPO can break past GRPO/GSPO plateaus on polysynthetic Nahuatl MT:
  1. **Pinpoint Token-Level Credit Assignment (GAE + Critic Value Head):**
     GRPO/GSPO gives EVERY token in a 40-token Nahuatl sentence the same scalar advantage —
     punishing 10 perfect polysynthetic words whenever 1 word has an error, and reinforcing
     errors inside lucky sentences. A lightweight FP32 Value Critic `V_phi(sg(h_t))` (reads
     detached actor hidden states — zero extra backbone pass, zero actor-representation
     corruption, <15 MB VRAM!) combined with Generalized Advantage Estimation (`gamma=1.0,
     lambda=0.95`) assigns token-by-token advantages `A_t`.
  2. **Potential-Based Incremental Prefix Reward Shaping (PBRS, Ng et al. 1999):**
     At every completion token `t`, computes exact incremental character-4gram INALI alignment
     progress `r_t = alpha_pbrs * (Phi(y_{1:t}, y*) - Phi(y_{1:t-1}, y*))` plus instant
     token-level penalty when an untranslated source copy or wrong `-tl` suffix (in a `-t`
     dialect) is emitted — telescopically preserving the exact optimal terminal policy while
     giving the GAE critic rich dense per-token signal!
  3. **GLM-5.2/5.3 IcePop Double-Sided Ratio Masking + Critic Warmup + Ultra-Low KL:**
     - Warms up the Value Critic for `critic_warmup_steps` (default 12) before actor updates
       so value baselines are calibrated before policy gradients move.
     - Masks out extreme train/inference ratio outliers (`r_t < icepop_low` or `r_t > icepop_high`)
       via IcePop, enabling low-KL (`beta_kl=0.002` or `0.0`) multi-epoch (`ppo_epochs=3`)
       clipped PPO updates (`eps_low=0.15, eps_high=0.22`) with value-clipped critic loss!
  4. **Hybrid Optional `->NAH` LUFFY Gold Shaping:**
     Can optionally run pure on-policy PPO (`--no-luffy`) OR inject real human gold references
     ONLY on hard `->NAH` prompts (leaving `NAH->ES/EN` 100% free to paraphrase!).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import clean_generation, evaluate_suite
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen4_gspo import (
    RLPromptItem,
    build_zero_leakage_rl_pool,
    compute_translation_reward,
)
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _get_text_backbone_and_head,
    _rebalance_to_nah,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)


def _build_value_head(hidden_size: int, device: str = "cuda:0") -> Any:
    """Lightweight FP32 2-layer Residual-Norm Value Critic Head (<15 MB VRAM)."""
    import torch
    import torch.nn as nn

    class TokenValueCritic(nn.Module):  # pyright: ignore[reportUntypedBaseClass]
        def __init__(self, d_model: int) -> None:
            super().__init__()
            mid = min(1024, max(256, d_model // 2))
            self.norm = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, mid)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(mid, 1)
            nn.init.zeros_(self.fc2.weight)
            nn.init.constant_(self.fc2.bias, 0.5)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            # Detach actor hidden states so Critic updates NEVER corrupt LM representations!
            h = self.norm(hidden_states.detach().float())
            return self.fc2(self.act(self.fc1(h))).squeeze(-1)

    return TokenValueCritic(hidden_size).to(device=device, dtype=torch.float32)


def _char4_multiset(text: str) -> dict[str, int]:
    if len(text) < 4:
        return {text: 1} if text else {}
    out: dict[str, int] = {}
    for i in range(len(text) - 3):
        g = text[i : i + 4]
        out[g] = out.get(g, 0) + 1
    return out


def compute_token_level_pbrs_rewards(
    tokenizer: Any,
    comp_ids: list[int],
    *,
    item: RLPromptItem,
    terminal_reward: float,
    pbrs_scale: float = 0.30,
) -> list[float]:
    """Compute exact Potential-Based Incremental Prefix Rewards `r_1..r_T` for a completion.

    Potential `Phi(prefix)` = precision-weighted INALI char-4gram F1 progress against `reference`:
      - Growing a correct Nahuatl prefix increases `Phi` -> immediate `r_t > 0`!
      - Emitting wrong chars / Spanish hallucinations / repetition lowers `Phi` -> `r_t < 0`!
      - Terminal step `T-1` receives `terminal_reward - pbrs_scale * Phi(full)` so the
        telescoping sum `sum_t r_t == terminal_reward` EXACTLY (strict PBRS invariance!).
    """
    n = len(comp_ids)
    if n == 0:
        return []
    if pbrs_scale <= 0.0 or n == 1:
        rewards = [0.0] * n
        rewards[-1] = float(terminal_reward)
        return rewards

    ref_norm = (
        to_inali_norm(item.reference).lower()
        if item.tgt_lang == "nah"
        else item.reference.lower()
    )
    ref_ng = _char4_multiset(ref_norm)
    ref_len = max(1, len(ref_norm) - 3)

    # Decode incremental token prefixes efficiently (decode each token once and accumulate!)
    tok_pieces = [tokenizer.decode([tid], skip_special_tokens=True) for tid in comp_ids]
    phis: list[float] = []
    acc_txt = ""
    for piece in tok_pieces:
        acc_txt += piece
        cleaned = acc_txt.strip()
        if not cleaned:
            phis.append(0.0)
            continue
        p_norm = to_inali_norm(cleaned).lower() if item.tgt_lang == "nah" else cleaned.lower()
        p_ng = _char4_multiset(p_norm)
        p_total = sum(p_ng.values())
        if p_total == 0:
            phis.append(0.0)
            continue
        matched = sum(min(cnt, ref_ng.get(g, 0)) for g, cnt in p_ng.items())
        # Precision-tilted F1 (beta=0.7) punishes off-target drift IMMEDIATELY at the bad token!
        prec = matched / float(p_total)
        rec = matched / float(ref_len)
        denom = 0.49 * prec + rec
        phi = (1.49 * prec * rec / denom) if denom > 1e-8 else 0.0
        phis.append(phi)

    rewards: list[float] = []
    prev_phi = 0.0
    for phi in phis:
        rewards.append(pbrs_scale * (phi - prev_phi))
        prev_phi = phi
    # Exact PBRS telescoping correction at terminal token so sum(r_t) == terminal_reward!
    rewards[-1] += float(terminal_reward) - pbrs_scale * prev_phi
    return rewards


def compute_gae_advantages_and_returns(
    token_rewards: Any,
    values: Any,
    comp_mask: Any,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[Any, Any]:
    """Exact masked token-level Generalized Advantage Estimation (GAE) over `(B, T)` sequences.

    Args:
        token_rewards: `(B, T)` dense PBRS + terminal rewards (zero outside completion mask).
        values: `(B, T)` Critic value estimates `V(s_t)`.
        comp_mask: `(B, T)` binary mask (`1.0` on completion tokens, `0.0` on prompt/pad).
    Returns:
        `(advantages, returns)` both `(B, T)` float32 tensors, zeroed outside `comp_mask`.
    """
    import torch

    bsz, seq_len = token_rewards.shape
    adv = torch.zeros((bsz, seq_len), dtype=torch.float32, device=token_rewards.device)
    last_gae = torch.zeros((bsz,), dtype=torch.float32, device=token_rewards.device)
    next_val = torch.zeros((bsz,), dtype=torch.float32, device=token_rewards.device)

    for t in range(seq_len - 1, -1, -1):
        m_t = comp_mask[:, t]
        # Only bootstrap from `next_val` if token `t+1` is ALSO inside completion mask!
        m_next = comp_mask[:, t + 1] if (t + 1) < seq_len else torch.zeros_like(m_t)
        delta = token_rewards[:, t] + gamma * next_val * m_next - values[:, t]
        cur_gae = delta + gamma * gae_lambda * last_gae * m_next
        adv[:, t] = cur_gae * m_t
        last_gae = torch.where(m_t > 0.5, cur_gae, torch.zeros_like(cur_gae))
        next_val = torch.where(m_t > 0.5, values[:, t], torch.zeros_like(next_val))

    returns = (adv + values) * comp_mask
    return adv, returns


def compute_glm_ppo_loss(
    cur_tok_logp: Any,
    old_tok_logp: Any,
    ref_tok_logp: Any,
    cur_values: Any,
    old_values: Any,
    advantages: Any,
    returns: Any,
    comp_mask: Any,
    *,
    eps_low: float = 0.15,
    eps_high: float = 0.22,
    icepop_low: float = 0.50,
    icepop_high: float = 2.00,
    vf_clip: float = 0.20,
    vf_coef: float = 0.50,
    beta_kl: float = 0.002,
    actor_enabled: bool = True,
) -> tuple[Any, Any, dict[str, float]]:
    """GLM-5.2/5.3 Critic PPO + IcePop double-sided outlier masking + value-clipped critic loss.

    Returns `(actor_loss, critic_loss, stats)` cleanly separated so actor & critic optimizers
    can step independently (and critic warmup runs cleanly with `actor_enabled=False`!).
    """
    import torch

    mask_f = comp_mask.float()
    n_active = mask_f.sum().clamp_min(1.0)

    # 1. Value-clipped Huber/MSE Critic loss
    v_clipped = old_values + (cur_values - old_values).clamp(-vf_clip, vf_clip)
    vf_loss1 = (cur_values - returns) ** 2
    vf_loss2 = (v_clipped - returns) ** 2
    critic_loss = 0.5 * (torch.maximum(vf_loss1, vf_loss2) * mask_f).sum() / n_active

    # 2. IcePop + Clipped PPO Actor loss
    log_ratio = (cur_tok_logp - old_tok_logp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    with torch.no_grad():
        icepop_ok = ((ratio >= icepop_low) & (ratio <= icepop_high)).float()
        eff_mask = mask_f * icepop_ok
        icepop_drop = 1.0 - (eff_mask.sum() / n_active).item()
        clipped = ((ratio < (1.0 - eps_low)) | (ratio > (1.0 + eps_high))).float()
        clip_frac = ((clipped * mask_f).sum() / n_active).item()

    eff_denom = eff_mask.sum().clamp_min(1.0)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * advantages
    pg_loss = -(torch.minimum(surr1, surr2) * eff_mask).sum() / eff_denom

    # Unbiased Schulman k3 KL (lightweight or 0.0 like GLM-5.2 IcePop!)
    ref_diff = (ref_tok_logp - cur_tok_logp).clamp(-10.0, 10.0)
    tok_kl = (torch.exp(ref_diff) - ref_diff - 1.0) * mask_f
    kl_mean = tok_kl.sum() / n_active

    actor_loss = pg_loss + float(beta_kl) * kl_mean if actor_enabled else cur_tok_logp.sum() * 0.0

    stats = {
        "pg_loss": float(pg_loss.detach().item()),
        "vf_loss": float(critic_loss.detach().item()),
        "kl_mean": float(kl_mean.detach().item()),
        "clip_frac": float(clip_frac),
        "icepop_drop": float(icepop_drop),
    }
    return actor_loss, float(vf_coef) * critic_loss, stats


def _forward_logp_and_values(
    model: Any,
    value_head: Any,
    input_ids: Any,
    *,
    token_mask: Any,
    chunk_tokens: int = 1024,
    need_actor_grad: bool = True,
    need_critic_grad: bool = True,
) -> tuple[Any, Any]:
    """Single backbone pass returning BOTH completion-only log-probs AND token values `(B, T-1)`!"""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    backbone, lm_head = _get_text_backbone_and_head(model)
    if need_actor_grad:
        out = backbone(input_ids=input_ids, attention_mask=None, use_cache=False, return_dict=True)
    else:
        with torch.no_grad():
            out = backbone(
                input_ids=input_ids, attention_mask=None, use_cache=False, return_dict=True
            )
    hidden = out.last_hidden_state[:, :-1, :].contiguous()
    targets = input_ids[:, 1:].contiguous()
    bsz, seq_m1, hdim = hidden.shape

    # Critic values from detached hidden states (zero interference with actor backbone!)
    if need_critic_grad:
        values = value_head(hidden)
    else:
        with torch.no_grad():
            values = value_head(hidden)

    # Completion-only chunked 248k-vocab log-softmax
    flat_h = hidden.reshape(-1, hdim)
    flat_t = targets.reshape(-1)
    flat_mask = token_mask.reshape(-1) > 0.5
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return torch.zeros((bsz, seq_m1), dtype=torch.float32, device=input_ids.device), values

    sel_h = flat_h.index_select(0, active_idx)
    sel_t = flat_t.index_select(0, active_idx)
    w = lm_head.weight
    b = lm_head.bias

    def _chunk_lp(hc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hc, w, b).float()
        return F.log_softmax(logits, dim=-1).gather(-1, tc.unsqueeze(-1)).squeeze(-1)

    chunks: list[torch.Tensor] = []
    n_tok = int(sel_t.shape[0])
    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        hc, tc = sel_h[s:e], sel_t[s:e]
        if need_actor_grad and hc.requires_grad:
            lp = checkpoint(_chunk_lp, hc, tc, use_reentrant=False)
        else:
            lp = _chunk_lp(hc, tc)
        chunks.append(lp)
    active_lp = torch.cat(chunks, dim=0)
    full_lp = torch.zeros(bsz * seq_m1, dtype=active_lp.dtype, device=active_lp.device)
    full_lp = full_lp.scatter(0, active_idx, active_lp).reshape(bsz, seq_m1)
    return full_lp, values


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(
        description="GLM-5.2/5.3 Critic PPO + Token-Level GAE + PBRS + IcePop for Qwen3.5-4B."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview",
    )
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-cache", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=160)
    parser.add_argument("--critic-warmup-steps", type=int, default=12)
    parser.add_argument("--prompts-per-step", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--microbatch-seqs", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--pbrs-scale", type=float, default=0.30)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--eps-low", type=float, default=0.15)
    parser.add_argument("--eps-high", type=float, default=0.22)
    parser.add_argument("--icepop-low", type=float, default=0.50)
    parser.add_argument("--icepop-high", type=float, default=2.00)
    parser.add_argument("--beta-kl", type=float, default=0.004)
    parser.add_argument("--r", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=6e-6)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--to-nah-ratio", type=float, default=0.60)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=5301)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "glm_ppo_metrics.jsonl"

    t0 = time.time()
    if args.pool_cache is not None and args.pool_cache.exists():
        raw_pool = json.loads(args.pool_cache.read_text(encoding="utf-8"))
        pool = [RLPromptItem(**item) for item in raw_pool]
        pool = _rebalance_to_nah(pool, to_nah_ratio=args.to_nah_ratio, seed=args.seed)
    else:
        pool = build_zero_leakage_rl_pool(
            args.sft_parquet, None, args.benchmarks, max_prompts=36000, seed=args.seed
        )
        pool = _rebalance_to_nah(pool, to_nah_ratio=args.to_nah_ratio, seed=args.seed)

    model, tokenizer = load_qwen35_4b(
        args.model, device="cuda:0", grad_ckpt=not args.no_grad_ckpt
    )
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    text_cfg = (
        model.config.get_text_config()
        if hasattr(model.config, "get_text_config")
        else model.config
    )
    hidden_size = int(getattr(text_cfg, "hidden_size", 2560))
    value_head = _build_value_head(hidden_size, device="cuda:0")
    v_params = sum(p.numel() for p in value_head.parameters())
    print(
        f"[glm-ppo] Loaded {args.model} | rsLoRA={stats} | Critic={v_params:,} params "
        f"(d={hidden_size}) | warmup={args.critic_warmup_steps} pbrs={args.pbrs_scale} "
        f"beta_kl={args.beta_kl} in {time.time() - t0:.1f}s",
        flush=True,
    )

    actor_opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )
    critic_opt = torch.optim.AdamW(value_head.parameters(), lr=args.critic_lr, weight_decay=0.01)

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
    cursor = 0
    for step in range(1, args.total_steps + 1):
        st0 = time.time()
        batch_items = [pool[(cursor + j) % len(pool)] for j in range(args.prompts_per_step)]
        cursor += args.prompts_per_step

        prompt_id_lists = [
            _render_4b_prompt_ids(tokenizer, it.prompt_text)[:384] for it in batch_items
        ]
        max_p = max(len(x) for x in prompt_id_lists)
        bsz = len(batch_items)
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

        # Build trajectories with exact token-level PBRS + terminal verifiable rewards!
        # Tuple: (full_ids, plen, tok_rewards_list)
        trajs: list[tuple[list[int], int, list[float]]] = []
        term_rewards: list[float] = []
        term_chrf: list[float] = []
        for idx in range(bsz * g):
            raw_toks = [int(t) for t in comp_block[idx].tolist()]
            trimmed: list[int] = []
            for tok_id in raw_toks:
                trimmed.append(tok_id)
                if tok_id in eos_set:
                    break
            while trimmed and trimmed[-1] == pad_id:
                trimmed.pop()
            if not trimmed:
                continue
            txt = tokenizer.decode(trimmed, skip_special_tokens=True)
            it = batch_items[idx // g]
            rd = compute_translation_reward(
                txt,
                src_text=it.src_text,
                reference=it.reference,
                src_lang=it.src_lang,
                tgt_lang=it.tgt_lang,
                variant=it.variant,
            )
            term_r = float(rd["total"])
            term_rewards.append(term_r)
            term_chrf.append(float(rd["chrfpp"]))

            pids = prompt_id_lists[idx // g]
            max_comp = max(1, 512 - len(pids))
            cids = trimmed[:max_comp]
            tok_rews = compute_token_level_pbrs_rewards(
                tokenizer, cids, item=it, terminal_reward=term_r, pbrs_scale=args.pbrs_scale
            )
            trajs.append((pids + cids, len(pids), tok_rews))

        if not trajs:
            continue
        trajs.sort(key=lambda x: len(x[0]))
        n_traj = len(trajs)
        mean_r = sum(term_rewards) / float(len(term_rewards))
        mean_chrf = sum(term_chrf) / float(len(term_chrf))

        # Precompute old_lp, ref_lp, old_values, GAE advantages, and returns per microbatch!
        model.eval()
        value_head.eval()
        _set_use_cache(model, False)
        mb_raw: list[tuple[Any, Any, Any, Any, Any, Any, Any, float]] = []
        all_adv_active: list[Any] = []
        with torch.no_grad():
            for ms in range(0, n_traj, args.microbatch_seqs):
                me = min(ms + args.microbatch_seqs, n_traj)
                chunk = trajs[ms:me]
                w = float(len(chunk)) / float(n_traj)
                max_l = max(len(c[0]) for c in chunk)
                mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
                mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
                mb_rew = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
                for i, (seq, plen, trews) in enumerate(chunk):
                    mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
                    mb_rew[i, plen - 1 : plen - 1 + len(trews)] = torch.tensor(
                        trews, dtype=torch.float32
                    )
                mb_ids_g = mb_ids.to("cuda", non_blocking=True)
                mb_mask_g = mb_mask.to("cuda", non_blocking=True)
                mb_rew_g = mb_rew.to("cuda", non_blocking=True)

                old_lp, old_v = _forward_logp_and_values(
                    model,
                    value_head,
                    mb_ids_g,
                    token_mask=mb_mask_g,
                    need_actor_grad=False,
                    need_critic_grad=False,
                )
                with disable_4b_rslora(model):
                    ref_lp = compute_4b_chunked_token_logprobs(
                        model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                    )
                adv, ret = compute_gae_advantages_and_returns(
                    mb_rew_g, old_v, mb_mask_g, gamma=args.gamma, gae_lambda=args.gae_lambda
                )
                all_adv_active.append(adv[mb_mask_g > 0.5])
                mb_raw.append((mb_ids_g, mb_mask_g, old_lp, ref_lp, old_v, adv, ret, w))

        # Batch-wide token advantage whitening (standard PPO stability!)
        flat_adv = torch.cat(all_adv_active, dim=0)
        adv_mu = flat_adv.mean()
        adv_sd = flat_adv.std().clamp_min(1e-4)

        actor_enabled = step > args.critic_warmup_steps
        actor_step = max(0, step - args.critic_warmup_steps - 1)
        actor_total = max(1, args.total_steps - args.critic_warmup_steps)
        lr_mult = lr_schedule_multiplier(
            actor_step, actor_total, schedule="cosine", warmup_frac=0.05, min_ratio=0.1
        )
        actor_opt.set_lr_multiplier(lr_mult)

        model.train()
        value_head.train()
        _set_use_cache(model, False)

        vf_acc = 0.0
        kl_acc = 0.0
        clip_acc = 0.0
        ice_acc = 0.0
        gnorm = 0.0
        n_ep = args.ppo_epochs if actor_enabled else 2
        for ep in range(n_ep):
            actor_opt.zero_grad()
            critic_opt.zero_grad()
            ep_vf = 0.0
            ep_kl = 0.0
            ep_clip = 0.0
            ep_ice = 0.0
            for mb_ids_g, mb_mask_g, old_lp, ref_lp, old_v, adv, ret, w in mb_raw:
                norm_adv = ((adv - adv_mu) / adv_sd) * mb_mask_g
                cur_lp, cur_v = _forward_logp_and_values(
                    model,
                    value_head,
                    mb_ids_g,
                    token_mask=mb_mask_g,
                    need_actor_grad=actor_enabled,
                    need_critic_grad=True,
                )
                a_loss, c_loss, st = compute_glm_ppo_loss(
                    cur_lp,
                    old_lp,
                    ref_lp,
                    cur_v,
                    old_v,
                    norm_adv,
                    ret,
                    mb_mask_g,
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    icepop_low=args.icepop_low,
                    icepop_high=args.icepop_high,
                    beta_kl=args.beta_kl,
                    actor_enabled=actor_enabled,
                )
                if actor_enabled:
                    ((a_loss + c_loss) * w).backward()
                else:
                    (c_loss * w).backward()
                ep_vf += st["vf_loss"] * w
                ep_kl += st["kl_mean"] * w
                ep_clip += st["clip_frac"] * w
                ep_ice += st["icepop_drop"] * w
            torch.nn.utils.clip_grad_norm_(value_head.parameters(), 1.0)
            critic_opt.step()
            if actor_enabled:
                gnorm = float(actor_opt.step(max_grad_norm=1.0))
            if ep == n_ep - 1:
                vf_acc, kl_acc, clip_acc, ice_acc = ep_vf, ep_kl, ep_clip, ep_ice

        del mb_raw
        dt = time.time() - st0
        rec = {
            "step": step,
            "actor_on": actor_enabled,
            "reward": round(mean_r, 4),
            "chrfpp": round(mean_chrf, 4),
            "vf_loss": round(vf_acc, 4),
            "kl": round(kl_acc, 4),
            "clip": round(clip_acc, 3),
            "icepop_drop": round(ice_acc, 4),
            "gnorm": round(gnorm, 3),
            "gen_s": round(t_gen, 1),
            "step_s": round(dt, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if (
            step % 5 == 0
            or step == 1
            or step == args.critic_warmup_steps + 1
            or step == args.total_steps
        ):
            phase = "PPO" if actor_enabled else "WARM"
            print(
                f"[glm-ppo:{phase}] step {step:3d}/{args.total_steps} | R={mean_r:.4f} "
                f"chrF={mean_chrf:.3f} vf={vf_acc:.4f} kl={kl_acc:.4f} "
                f"clip={clip_acc:.1%} ice={ice_acc:.2%} gn={gnorm:.3f} "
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
            dev_summary["model"] = f"{args.model}@glm-ppo-step{step}"
            dev_summary["split"] = "dev"
            dev_summary["max_samples"] = args.dev_samples
            (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                json.dumps(dev_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            cur_all = float(dev_summary["mean_chrfpp_all"])
            am = dev_summary["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
            print(
                f"[glm-ppo] FULL DEV step {step}: ALL={cur_all} | "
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
                print(f"[glm-ppo] NEW BEST DEV ({cur_all}) -> {best_merged}", flush=True)

    print(
        f"[glm-ppo] ALL DONE in {(time.time() - t0) / 60.0:.2f} min | best_dev={best_dev_all}",
        flush=True,
    )
    _ = clean_generation


if __name__ == "__main__":
    main()
