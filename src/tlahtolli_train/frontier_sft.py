"""Frontier Blackwell (B200/B300) Stage-2 SFT v3 for Qwen3.5.

Implements 2025-2026 frontier SFT breakthroughs on our 1.08 PFLOPS Blackwell stack:
  1. Zero Cross-Turn Gated DeltaNet Bleed: Length-bucketed dynamic batching (`128/256/512/1024`
     compiled buckets, 1 turn per row — exact match to single-turn inference!).
  2. ICLR 2026 Dynamic Fine-Tuning (`--loss-type dft`, arXiv:2508.05629) OR Standard CE:
     `loss = stopgrad(p_theta(y_t)) * (-log p_theta(y_t))` via memory-efficient chunked vocab!
  3. Tulu-3 / OLMo-2 Sample-Level Loss Averaging + Token-Balanced Replay (`--replay-token-ratio`):
     Fixes the ~75% English/Spanish replay gradient robbery by budgeting replay strictly by
     assistant token count (default 10%) and averaging loss per sequence.
  4. NEFTune (`--neftune-alpha 5.0`, ICLR 2024): Training-only embedding noise for OOD gain.
  5. Optional Phase-2B Low-LR Gold Living-Variant Polish (`--polish-parquet`) + Muon/AdamW + MXFP8
     + clean HuggingFace bf16 safetensors export.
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
import polars as pl
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    lr_schedule_multiplier,
    patch_qwen35_frontier_kernels,
    save_clean_bf16_checkpoint,
)

# Fixed compiled bucket lengths -> dynamic microbatch size (~12k-16k toks/microbatch, 0 bleed!)
_BUCKETS: list[tuple[int, int]] = [
    (128, 96),
    (256, 64),
    (512, 32),
    (1024, 16),
]


def _find_subseq(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    if m == 0 or start + m > n:
        return -1
    first = sub[0]
    for i in range(start, n - m + 1):
        if seq[i] == first and seq[i : i + m] == sub:
            return i
    return -1


def load_token_budgeted_chat_replay(
    target_asst_tokens: int,
    tokenizer: Any,
    *,
    max_asst_words: int = 160,
    seed: int = 3407,
) -> list[list[dict[str, str]]]:
    """Load clean 50/50 ES/EN chat replay capped strictly by ASSISTANT TOKEN budget."""
    if target_asst_tokens <= 0:
        return []
    es_budget = target_asst_tokens // 2
    en_budget = target_asst_tokens - es_budget
    out: list[list[dict[str, str]]] = []

    print(
        f"[replay] Loading token-budgeted ES/EN chat replay (~{target_asst_tokens:,} asst toks)...",
        flush=True,
    )
    # 1. Spanish replay from oasst2
    es_toks = 0
    try:
        ds_es = load_dataset("OpenAssistant/oasst2", split="train")
        by_id: dict[str, dict[str, Any]] = {
            str(r["message_id"]): r for r in ds_es if r.get("lang") == "es" and not r.get("deleted")
        }
        es_pairs: list[list[dict[str, str]]] = []
        for r in by_id.values():
            if r.get("role") == "assistant" and r.get("parent_id") in by_id:
                parent = by_id[str(r["parent_id"])]
                if parent.get("role") == "prompter":
                    u = str(parent.get("text") or "").strip()
                    a = str(r.get("text") or "").strip()
                    if 10 <= len(u) <= 800 and 3 <= len(a.split()) <= max_asst_words:
                        es_pairs.append(
                            [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                        )
        rng = random.Random(seed)
        rng.shuffle(es_pairs)
        for msgs in es_pairs:
            nt = len(tokenizer.encode(msgs[1]["content"], add_special_tokens=False))
            out.append(msgs)
            es_toks += nt
            if es_toks >= es_budget:
                break
        print(f"[replay] Loaded {len(out):,} ES chat turns ({es_toks:,} asst toks)", flush=True)
    except Exception as exc:
        print(f"[replay] WARNING: oasst2 ES failed ({exc})", flush=True)

    # 2. English replay from ultrachat_200k
    en_start = len(out)
    en_toks = 0
    try:
        ds_en = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        ds_en = ds_en.shuffle(seed=seed + 2, buffer_size=2000)
        for r in ds_en:
            msgs = r.get("messages") or []
            if (
                len(msgs) >= 2
                and msgs[0].get("role") == "user"
                and msgs[1].get("role") == "assistant"
            ):
                u = str(msgs[0].get("content") or "").strip()
                a = str(msgs[1].get("content") or "").strip()
                if 10 <= len(u) <= 800 and 3 <= len(a.split()) <= max_asst_words:
                    nt = len(tokenizer.encode(a, add_special_tokens=False))
                    out.append(
                        [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                    )
                    en_toks += nt
                    if en_toks >= en_budget:
                        break
        print(
            f"[replay] Loaded {len(out) - en_start:,} EN chat turns ({en_toks:,} asst toks)",
            flush=True,
        )
    except Exception as exc:
        print(f"[replay] WARNING: ultrachat_200k EN failed ({exc})", flush=True)

    return out


def tokenize_sft_examples(
    messages_list: list[list[dict[str, str]]],
    tokenizer: Any,
    *,
    max_seq_len: int = 1024,
) -> tuple[list[tuple[list[int], list[int]]], int]:
    """Tokenize turns into (input_ids, labels) with exact Qwen3.5 non-thinking assistant masking."""
    sample_txt = tokenizer.apply_chat_template(
        messages_list[0], tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    resp_marker = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if "<|im_start|>assistant\n<think>\n\n</think>\n\n" in sample_txt
        else "<|im_start|>assistant\n"
    )
    user_marker = "<|im_start|>user\n"
    resp_ids = tokenizer.encode(resp_marker, add_special_tokens=False)
    user_ids = tokenizer.encode(user_marker, add_special_tokens=False)

    examples: list[tuple[list[int], list[int]]] = []
    total_asst_toks = 0

    for msgs in messages_list:
        txt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        ids = tokenizer.encode(txt, add_special_tokens=False)[:max_seq_len]
        if len(ids) < 8:
            continue
        labels = [-100] * len(ids)
        pos = 0
        asst_cnt = 0
        while True:
            r_idx = _find_subseq(ids, resp_ids, pos)
            if r_idx < 0:
                break
            ans_start = r_idx + len(resp_ids)
            next_u = _find_subseq(ids, user_ids, ans_start)
            ans_end = next_u if next_u >= 0 else len(ids)
            for j in range(ans_start, ans_end):
                labels[j] = ids[j]
                asst_cnt += 1
            pos = ans_end
        if asst_cnt > 0:
            examples.append((ids, labels))
            total_asst_toks += asst_cnt

    return examples, total_asst_toks


def build_bucketed_batches(
    examples: list[tuple[list[int], list[int]]],
    pad_id: int,
    *,
    bs_scale: float = 1.0,
    drop_last: bool = True,
    seed: int = 3407,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Group examples into exact compiled buckets (128/256/512/1024), 1 turn/row (ZERO bleed!)."""
    rng = random.Random(seed)
    by_bucket: dict[int, list[tuple[list[int], list[int]]]] = {blen: [] for blen, _ in _BUCKETS}
    for ids, lbl in examples:
        L = len(ids)
        placed = False
        for blen, _ in _BUCKETS:
            if blen >= L:
                by_bucket[blen].append((ids, lbl))
                placed = True
                break
        if not placed:
            by_bucket[_BUCKETS[-1][0]].append((ids[: _BUCKETS[-1][0]], lbl[: _BUCKETS[-1][0]]))

    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for blen, base_bs in _BUCKETS:
        grp = by_bucket[blen]
        if not grp:
            continue
        rng.shuffle(grp)
        bs = max(4, round(base_bs * bs_scale))
        for i in range(0, len(grp), bs):
            chunk = grp[i : i + bs]
            if drop_last and len(chunk) < bs:
                continue
            x = torch.full((bs, blen), pad_id, dtype=torch.long)
            y = torch.full((bs, blen), -100, dtype=torch.long)
            m = torch.zeros((bs, blen), dtype=torch.long)
            for row_i, (ids, lbl) in enumerate(chunk):
                ln = len(ids)
                x[row_i, :ln] = torch.tensor(ids, dtype=torch.long)
                y[row_i, :ln] = torch.tensor(lbl, dtype=torch.long)
                m[row_i, :ln] = 1
            batches.append((x, y, m))

    rng.shuffle(batches)
    return batches


def compute_sample_balanced_sft_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_type: str = "dft",
    sample_balanced: bool = True,
    chunk_tokens: int = 2048,
) -> torch.Tensor:
    """Memory-efficient chunked CE / ICLR-2026 DFT loss with exact sample-level averaging.

    Never materializes the full [B*T, 248320] logit matrix! Only projects active supervised
    assistant tokens (~10-25% of tokens in a batch!), making it both blazing fast and low VRAM.
    """
    shift_h = hidden[:, :-1, :]  # [B, T-1, H]
    shift_y = labels[:, 1:]  # [B, T-1]

    valid_mask = shift_y != -100  # [B, T-1]
    seq_counts = valid_mask.sum(dim=1)  # [B]
    valid_seqs = seq_counts > 0
    n_valid_seqs = int(valid_seqs.sum().item())
    if n_valid_seqs == 0:
        return hidden.sum() * 0.0

    # Gather ONLY supervised assistant tokens -> huge speedup on 248k-vocab lm_head!
    row_idx, col_idx = torch.nonzero(valid_mask, as_tuple=True)
    active_h = shift_h[row_idx, col_idx]  # [N_active, H]
    active_y = shift_y[row_idx, col_idx]  # [N_active]

    if sample_balanced:
        # Each supervised token in sequence i gets weight 1 / (seq_counts[i] * n_valid_seqs)
        # -> exact sample-level averaging (Tulu-3 / OLMo-2)!
        tok_weights = 1.0 / (seq_counts[row_idx].to(torch.float32) * float(n_valid_seqs))
    else:
        tok_weights = torch.full(
            (active_y.numel(),), 1.0 / max(1, active_y.numel()), device=hidden.device
        )

    total_loss = hidden.new_zeros((), dtype=torch.float32)
    n_act = active_y.numel()
    for start in range(0, n_act, chunk_tokens):
        end = min(start + chunk_tokens, n_act)
        logits = F.linear(active_h[start:end], lm_head_weight).float()
        nll = F.cross_entropy(logits, active_y[start:end], reduction="none")
        if loss_type == "dft":
            # ICLR 2026 Dynamic Fine-Tuning: L = stopgrad(p_theta) * (-log p_theta)
            prob = torch.exp(-nll).detach()
            per_tok = prob * nll
        elif loss_type == "dft_smooth":
            # Rare-morpheme-safe DFT: 0.15 floor keeps rare roots while cutting noise 6.7x
            prob = torch.exp(-nll).detach()
            per_tok = (0.15 + 0.85 * prob) * nll
        else:
            per_tok = nll
        total_loss = total_loss + (per_tok * tok_weights[start:end]).sum()

    return total_loss


def attach_neftune_hook(model: Any, alpha: float) -> Any:
    """Attach ICLR 2024 NEFTune training-only uniform noise hook to embed_tokens."""
    if alpha <= 0.0:
        return None
    emb = model.model.language_model.embed_tokens

    def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if not model.training:
            return out
        dims = float(out.size(1) * out.size(2))
        mag = alpha / math.sqrt(max(1.0, dims))
        noise = torch.empty_like(out).uniform_(-mag, mag)
        return out + noise

    return emb.register_forward_hook(_hook)


@torch.inference_mode()
def eval_sft_val(
    model: Any,
    val_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> float:
    """Evaluate exact sample-balanced standard CE loss on held-out val_sft."""
    model.eval()
    tot_loss = 0.0
    tot_n = 0
    with torch.compiler.set_stance("force_eager"):
        for x, y, m in val_batches:
            x = x.to("cuda", non_blocking=True)
            y = y.to("cuda", non_blocking=True)
            m = m.to("cuda", non_blocking=True)
            out = model.model(input_ids=x, attention_mask=m, use_cache=False)
            loss = compute_sample_balanced_sft_loss(
                out[0], model.lm_head.weight, y, loss_type="ce", sample_balanced=True
            )
            n_valid = int(((y[:, 1:] != -100).sum(dim=1) > 0).sum().item())
            tot_loss += float(loss.item()) * n_valid
            tot_n += n_valid
    model.train()
    torch.cuda.empty_cache()
    return round(tot_loss / max(1, tot_n), 4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Frontier Blackwell Stage-2 SFT v3 (Zero-Bleed Buckets + DFT + Sample-Balanced)"
    )
    parser.add_argument("--stage1-model", type=str, required=True)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument(
        "--polish-parquet", type=Path, default=None, help="Optional Phase-2B polish"
    )
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--bs-scale", type=float, default=1.0, help="Scale bucket batch sizes")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--polish-epochs", type=float, default=0.25)
    parser.add_argument("--replay-token-ratio", type=float, default=0.10)
    parser.add_argument("--loss-type", choices=["dft", "dft_smooth", "ce"], default="ce")
    parser.add_argument(
        "--no-sample-balanced", dest="sample_balanced", action="store_false", default=True
    )
    parser.add_argument("--neftune-alpha", type=float, default=5.0)
    parser.add_argument("--precision", choices=["mxfp8", "fp8", "bf16"], default="mxfp8")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false", default=True)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--lr", type=float, default=4.0e-5)
    parser.add_argument("--adam-lr", type=float, default=1.5e-5)
    parser.add_argument("--embed-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    print(
        f"[frontier_sft_v3] Model={args.stage1_model} | loss={args.loss_type} | "
        f"sample_bal={args.sample_balanced} | neftune={args.neftune_alpha} | "
        f"opt={args.optimizer} | prec={args.precision}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.stage1_model)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    train_msgs: list[list[dict[str, str]]] = pl.read_parquet(str(args.train_parquet))[
        "messages"
    ].to_list()
    nah_examples, nah_asst_toks = tokenize_sft_examples(
        train_msgs, tokenizer, max_seq_len=args.max_seq_length
    )
    print(
        f"[frontier_sft_v3] Nahuatl SFT: {len(nah_examples):,} turns "
        f"({nah_asst_toks:,} supervised asst tokens)",
        flush=True,
    )

    if args.replay_token_ratio > 0:
        target_rep_toks = int(
            nah_asst_toks * (args.replay_token_ratio / (1.0 - args.replay_token_ratio))
        )
        rep_msgs = load_token_budgeted_chat_replay(target_rep_toks, tokenizer, seed=args.seed)
        rep_examples, rep_toks = tokenize_sft_examples(
            rep_msgs, tokenizer, max_seq_len=args.max_seq_length
        )
        all_examples = nah_examples + rep_examples
        print(
            f"[frontier_sft_v3] Combined SFT: {len(all_examples):,} turns | "
            f"replay={100 * rep_toks / max(1, nah_asst_toks + rep_toks):.1f}% of asst tokens!",
            flush=True,
        )
    else:
        all_examples = nah_examples

    val_msgs: list[list[dict[str, str]]] = pl.read_parquet(str(args.val_parquet))[
        "messages"
    ].to_list()
    val_examples, _ = tokenize_sft_examples(val_msgs, tokenizer, max_seq_len=args.max_seq_length)
    # Match exact training bucket shapes (zero extra torch.compile recompilations!)
    val_batches = build_bucketed_batches(
        val_examples, pad_id, bs_scale=args.bs_scale, drop_last=False, seed=args.seed
    )

    # Build Phase-2A batches + optional Phase-2B gold living-variant polish batches
    main_batches = build_bucketed_batches(
        all_examples, pad_id, bs_scale=args.bs_scale, seed=args.seed
    )
    n_main_batches = round(len(main_batches) * args.epochs)
    if n_main_batches > len(main_batches):
        extra = build_bucketed_batches(
            all_examples, pad_id, bs_scale=args.bs_scale, seed=args.seed + 1
        )
        main_batches = (main_batches + extra)[:n_main_batches]
    else:
        main_batches = main_batches[:n_main_batches]

    polish_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if args.polish_parquet is not None and args.polish_parquet.exists() and args.polish_epochs > 0:
        p_msgs = pl.read_parquet(str(args.polish_parquet))["messages"].to_list()
        p_ex, _ = tokenize_sft_examples(p_msgs, tokenizer, max_seq_len=args.max_seq_length)
        pb = build_bucketed_batches(p_ex, pad_id, bs_scale=args.bs_scale, seed=args.seed + 7)
        polish_batches = pb[: max(1, round(len(pb) * args.polish_epochs))]
        print(
            f"[frontier_sft_v3] Phase-2B Gold Polish: {len(polish_batches):,} microbatches "
            f"({args.polish_epochs:.2f} ep)",
            flush=True,
        )

    all_microbatches = main_batches + polish_batches
    total_steps = max(1, len(all_microbatches) // args.grad_accum)
    polish_start_step = len(main_batches) // args.grad_accum

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.stage1_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="cuda",
    )
    model.train()
    model.config.use_cache = False

    # Use our frontier kernels (skip Liger CE patch since we run chunked sample-balanced CE/DFT)
    kernel_info = patch_qwen35_frontier_kernels(
        model,
        precision=args.precision,
        use_compile=args.use_compile,
        use_fla_conv=True,
        use_fla_norm=True,
        use_liger_ce=False,
    )
    neft_handle = attach_neftune_hook(model, args.neftune_alpha)
    print(f"[frontier_sft_v3] Kernels wired: {json.dumps(kernel_info)}", flush=True)

    optimizers, base_lrs, opt_counts = build_frontier_optimizers(
        model,
        optimizer=args.optimizer,
        lr=args.lr,
        adam_lr=args.adam_lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
    )
    print(f"[frontier_sft_v3] Optimizers: {json.dumps(opt_counts)}", flush=True)
    all_params = [p for p in model.parameters() if p.requires_grad]

    pre_val = eval_sft_val(model, val_batches)
    print(
        f"[frontier_sft_v3] Pre-SFT val_sft={pre_val:.4f} | total_steps={total_steps:,} "
        f"(polish_start={polish_start_step:,})",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = pre_val
    val_hist: list[dict[str, Any]] = [{"step": 0, "val_sft": pre_val}]
    t_win = time.perf_counter()
    toks_win = 0
    loss_win = 0.0
    steps_win = 0

    for step in range(1, total_steps + 1):
        mult = lr_schedule_multiplier(
            step - 1, total_steps, schedule="cosine", warmup_frac=0.05, min_ratio=0.05
        )
        for opt, grp_idx, base_lr in base_lrs:
            opt.param_groups[grp_idx]["lr"] = base_lr * mult

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for g in range(args.grad_accum):
            mb_idx = (step - 1) * args.grad_accum + g
            x, y, m = all_microbatches[mb_idx]
            toks_win += int(m.sum().item())
            x = x.pin_memory().to("cuda", non_blocking=True)
            y = y.pin_memory().to("cuda", non_blocking=True)
            m = m.pin_memory().to("cuda", non_blocking=True)
            out = model.model(input_ids=x, attention_mask=m, use_cache=False)
            loss = (
                compute_sample_balanced_sft_loss(
                    out[0],
                    model.lm_head.weight,
                    y,
                    loss_type=args.loss_type,
                    sample_balanced=args.sample_balanced,
                )
                / args.grad_accum
            )
            loss.backward()
            step_loss += float(loss.item())

        gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        for opt in optimizers:
            opt.step()

        loss_win += step_loss
        steps_win += 1

        if step == 5:
            torch.cuda.synchronize()
            t_win = time.perf_counter()
            toks_win = 0

        if step % args.log_steps == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_win)
            tok_s = toks_win / dt if toks_win > 0 else 0.0
            avg_l = loss_win / max(1, steps_win)
            phase = "POLISH" if step > polish_start_step else "MAIN"
            eta_m = ((total_steps - step) * (dt / max(1, steps_win))) / 60.0
            print(
                f"step {step:4d}/{total_steps} [{phase}] | loss={avg_l:.4f} | gn={gn:.2f} | "
                f"lr={args.lr * mult:.2e} | {tok_s:6,.0f} real tok/s | ETA={eta_m:.1f}m",
                flush=True,
            )
            t_win = now
            toks_win = 0
            loss_win = 0.0
            steps_win = 0

        if step % args.eval_steps == 0 or step == total_steps:
            v = eval_sft_val(model, val_batches)
            val_hist.append({"step": step, "val_sft": v})
            print(
                f"[frontier_sft_v3] VAL step {step}: val_sft={v:.4f} (best={best_val:.4f})",
                flush=True,
            )
            if v < best_val:
                best_val = v
                if neft_handle is not None:
                    neft_handle.remove()
                save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)
                neft_handle = attach_neftune_hook(model, args.neftune_alpha)
                print(f"[frontier_sft_v3] New best saved -> {args.output_dir}", flush=True)

    if neft_handle is not None:
        neft_handle.remove()
    if not (args.output_dir / "config.json").exists():
        save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)

    summary = {
        "stage": "frontier_sft_v3",
        "stage1_model": args.stage1_model,
        "loss_type": args.loss_type,
        "sample_balanced": args.sample_balanced,
        "neftune_alpha": args.neftune_alpha,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "total_steps": total_steps,
        "pre_val_sft": pre_val,
        "best_val_sft": best_val,
        "val_history": val_hist,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.output_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[frontier_sft_v3] DONE in {summary['elapsed_min']} min! best={best_val:.4f}", flush=True
    )


if __name__ == "__main__":
    main()
