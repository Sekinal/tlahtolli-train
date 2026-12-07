"""Frontier Blackwell Ultra (B300/B200) Stage-2 Secular Annealing SFT for Qwen3.5.

Runs our verified 42,700+ tok/s B300 stack (MXFP8 + FLA Triton causal_conv1d + FLA rms_norm_gated +
LigerFusedLinearCrossEntropy + per-layer torch.compile + Muon/AdamW) with exact assistant-only
response masking on Qwen3.5's native non-thinking template and packed variable-turn sequences.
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
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    lr_schedule_multiplier,
    patch_qwen35_frontier_kernels,
    save_clean_bf16_checkpoint,
)
from tlahtolli_train.stage2_sft import load_chat_replay


def _find_subseq(seq: list[int], sub: list[int], start: int = 0) -> int:
    n, m = len(seq), len(sub)
    if m == 0 or start + m > n:
        return -1
    first = sub[0]
    for i in range(start, n - m + 1):
        if seq[i] == first and seq[i : i + m] == sub:
            return i
    return -1


def encode_and_pack_sft(
    messages_list: list[list[dict[str, str]]],
    tokenizer: Any,
    *,
    seq_len: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Render chat turns, mask non-assistant tokens with -100, and pack into [N, seq_len]."""
    sample_txt = tokenizer.apply_chat_template(
        messages_list[0], tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    if "<|im_start|>assistant\n<think>\n\n</think>\n\n" in sample_txt:
        resp_marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    else:
        resp_marker = "<|im_start|>assistant\n"
    user_marker = "<|im_start|>user\n"
    resp_ids = tokenizer.encode(resp_marker, add_special_tokens=False)
    user_ids = tokenizer.encode(user_marker, add_special_tokens=False)
    print(f"[frontier_sft] Response delimiter={resp_marker!r} ({len(resp_ids)} toks)", flush=True)

    all_ids: list[int] = []
    all_labels: list[int] = []
    masked_ok = 0

    for msgs in messages_list:
        txt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids or len(ids) > seq_len:
            ids = ids[:seq_len]
        labels = [-100] * len(ids)
        pos = 0
        found_any = False
        while True:
            r_idx = _find_subseq(ids, resp_ids, pos)
            if r_idx < 0:
                break
            ans_start = r_idx + len(resp_ids)
            next_u = _find_subseq(ids, user_ids, ans_start)
            ans_end = next_u if next_u >= 0 else len(ids)
            for j in range(ans_start, ans_end):
                labels[j] = ids[j]
            found_any = True
            pos = ans_end
        if found_any:
            masked_ok += 1
            all_ids.extend(ids)
            all_labels.extend(labels)

    n_seqs = len(all_ids) // seq_len
    arr_ids = np.asarray(all_ids[: n_seqs * seq_len], dtype=np.int64).reshape(n_seqs, seq_len)
    arr_lbl = np.asarray(all_labels[: n_seqs * seq_len], dtype=np.int64).reshape(n_seqs, seq_len)
    sup_ratio = float((arr_lbl != -100).mean())
    print(
        f"[frontier_sft] Packed {masked_ok:,}/{len(messages_list):,} turns -> "
        f"{n_seqs:,} seqs ({arr_ids.size:,} toks, {sup_ratio * 100:.1f}% assistant supervised)",
        flush=True,
    )
    return arr_ids, arr_lbl


@torch.inference_mode()
def eval_sft_loss(
    model: Any,
    val_ids: np.ndarray,
    val_lbl: np.ndarray,
    *,
    batch_size: int = 8,
) -> float:
    model.eval()
    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
    tot_l, tot_n = 0.0, 0
    for i in range(0, len(val_ids), batch_size):
        x = torch.from_numpy(val_ids[i : i + batch_size]).to("cuda")
        y = torch.from_numpy(val_lbl[i : i + batch_size]).to("cuda")
        out = model.model(input_ids=x, use_cache=False)
        h = out[0][:, :-1, :].contiguous().view(-1, out[0].size(-1))
        lbl = y[:, 1:].contiguous().view(-1)
        valid = int((lbl != -100).sum().item())
        if valid > 0:
            tot_l += float(flce(model.lm_head.weight, h, lbl).item()) * valid
            tot_n += valid
    model.train()
    return round(tot_l / max(1, tot_n), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier B300 Stage-2 Secular Annealing SFT")
    parser.add_argument("--stage1-model", type=str, required=True)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, default=None)
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--replay-ratio", type=float, default=0.18)
    parser.add_argument("--precision", choices=["mxfp8", "fp8", "bf16"], default="mxfp8")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false", default=True)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--lr", type=float, default=4.0e-5)
    parser.add_argument("--adam-lr", type=float, default=1.5e-5)
    parser.add_argument("--embed-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-steps", type=int, default=150)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.stage1_model)

    train_df = pl.read_parquet(str(args.train_parquet))
    train_msgs: list[list[dict[str, str]]] = train_df["messages"].to_list()
    if args.extra_sft_parquet is not None and args.extra_sft_parquet.exists():
        extra_df = pl.read_parquet(str(args.extra_sft_parquet))
        extra_msgs = extra_df["messages"].to_list()
        train_msgs.extend(extra_msgs)
        print(f"[frontier_sft] Merged {len(extra_msgs):,} pivoted EN<->NAH turns", flush=True)

    if args.replay_ratio > 0:
        n_replay = min(
            55_000, int(len(train_msgs) * (args.replay_ratio / (1.0 - args.replay_ratio)))
        )
        replay = load_chat_replay(n_replay, seed=args.seed)
        train_msgs.extend(r["messages"] for r in replay)

    rng_py = random.Random(args.seed)
    rng_py.shuffle(train_msgs)

    val_df = pl.read_parquet(str(args.val_parquet))
    val_msgs: list[list[dict[str, str]]] = val_df["messages"].to_list()

    train_ids, train_lbl = encode_and_pack_sft(train_msgs, tokenizer, seq_len=args.max_seq_length)
    val_ids, val_lbl = encode_and_pack_sft(val_msgs, tokenizer, seq_len=args.max_seq_length)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.stage1_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="cuda",
    )
    model.train()
    model.config.use_cache = False

    kernel_info = patch_qwen35_frontier_kernels(
        model,
        precision=args.precision,
        use_compile=args.use_compile,
        use_fla_conv=True,
        use_fla_norm=True,
        use_liger_ce=True,
    )
    print(f"[frontier_sft] Kernels wired: {json.dumps(kernel_info)}", flush=True)

    optimizers, base_lrs, opt_counts = build_frontier_optimizers(
        model,
        optimizer=args.optimizer,
        lr=args.lr,
        adam_lr=args.adam_lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
    )
    print(f"[frontier_sft] Optimizers: {json.dumps(opt_counts)}", flush=True)
    all_params = [p for p in model.parameters() if p.requires_grad]

    n_seqs = train_ids.shape[0]
    seqs_per_step = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    total_steps = (
        args.max_steps if args.max_steps > 0 else round(steps_per_epoch * args.epochs)
    )
    toks_per_step = seqs_per_step * args.max_seq_length

    pre_val = eval_sft_loss(model, val_ids, val_lbl)
    print(
        f"[frontier_sft] Pre-SFT val_sft={pre_val:.4f} | "
        f"Plan: {total_steps:,} steps ({args.epochs:.2f} ep, "
        f"{total_steps * toks_per_step / 1e6:.1f}M packed tokens)",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    seq_order = np.concatenate(
        [rng.permutation(n_seqs) for _ in range(math.ceil(args.epochs) + 1)]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = pre_val
    val_hist: list[dict[str, Any]] = [{"step": 0, "val_sft": pre_val}]

    t_window = time.perf_counter()
    toks_window = 0
    loss_window = 0.0
    steps_window = 0

    for step in range(1, total_steps + 1):
        mult = lr_schedule_multiplier(
            step - 1, total_steps, schedule="cosine", warmup_frac=0.05, min_ratio=0.05
        )
        for opt, grp_idx, base_lr in base_lrs:
            opt.param_groups[grp_idx]["lr"] = base_lr * mult

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        base_idx = (step - 1) * seqs_per_step
        for g in range(args.grad_accum):
            idx_slice = seq_order[
                base_idx + g * args.batch_size : base_idx + (g + 1) * args.batch_size
            ]
            x = torch.from_numpy(train_ids[idx_slice]).pin_memory().to("cuda", non_blocking=True)
            y = torch.from_numpy(train_lbl[idx_slice]).pin_memory().to("cuda", non_blocking=True)
            loss = model(input_ids=x, labels=y).loss / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        for opt in optimizers:
            opt.step()

        loss_window += step_loss
        steps_window += 1
        toks_window += toks_per_step

        if step == 3:
            torch.cuda.synchronize()
            t_window = time.perf_counter()
            toks_window = 0

        if step % args.log_steps == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            tok_s = toks_window / dt if toks_window > 0 else 0.0
            avg_loss = loss_window / max(1, steps_window)
            eta_min = (
                ((total_steps - step) * toks_per_step / max(1.0, tok_s)) / 60.0
                if tok_s > 0
                else 0.0
            )
            print(
                f"step {step:4d}/{total_steps} ({step / steps_per_epoch:.2f} ep) | "
                f"loss={avg_loss:.4f} | gn={gn:.2f} | lr={args.lr * mult:.2e} | "
                f"{tok_s:7,.0f} tok/s | ETA={eta_min:.1f}m",
                flush=True,
            )
            t_window = now
            toks_window = 0
            loss_window = 0.0
            steps_window = 0

        if step % args.eval_steps == 0 or step == total_steps:
            v = eval_sft_loss(model, val_ids, val_lbl)
            val_hist.append({"step": step, "epoch": round(step / steps_per_epoch, 3), "val_sft": v})
            print(
                f"[frontier_sft] VAL step {step}: val_sft={v:.4f} (best={best_val:.4f})", flush=True
            )
            if v < best_val:
                best_val = v
                save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)
                print(f"[frontier_sft] New best saved -> {args.output_dir}", flush=True)

    # Ensure output_dir exists even if pre_val wasn't beaten
    if not (args.output_dir / "config.json").exists():
        save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)

    summary = {
        "stage": "frontier_b300_stage2_sft",
        "stage1_model": args.stage1_model,
        "precision": args.precision,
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
        f"[frontier_sft] DONE in {summary['elapsed_min']} min! best_val_sft={best_val:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
