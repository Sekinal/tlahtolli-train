"""Zero-bleed length-bucketed Stage-2 SFT for Qwen4-35B-A3B on 1x B200 (180 GB).

Features:
- Exact Qwen4 chat protocol via `Qwen4ChatEncoder.render_tokens_and_labels(...,
  reasoning_effort="off")` — zero control-token mismatch, exact `-100` user masking.
- Single-turn zero-bleed length buckets (128 / 256 / 512 / 1024): zero cross-turn GDN state bleed.
- Exact sequence-unit microbatch gradient weighting + NEFTune 5.0 + 12% ES/EN chat replay.
- Checkpointed chunked 248k-vocab CE + active MoE router auxiliary load-balancing loss.
- Resumes cleanly from Stage-1 CPT `qwen4_delta.safetensors` (~4.5 GB) and optionally merges
  and exports a vanilla standalone HuggingFace `Qwen4MoeForCausalLM` checkpoint (`--merge-export`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    lr_schedule_multiplier,
)
from tlahtolli_train.frontier_sft import load_token_budgeted_chat_replay
from tlahtolli_train.qwen4_cpt import (
    chunked_ce_loss_and_count,
    compute_qwen4_lm_and_aux_loss,
)
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    encode_qwen4_sft_turn,
    load_qwen4_delta_checkpoint,
    load_qwen4_text_lm,
    merge_qwen4_moe_rslora,
    save_qwen4_delta_checkpoint,
)

if TYPE_CHECKING:
    import torch

BUCKET_EDGES: tuple[int, ...] = (128, 256, 512, 1024)


def bucket_len(n_tokens: int) -> int:
    """Assign sequence length to the smallest power-of-2 bucket edge."""
    for edge in BUCKET_EDGES:
        if n_tokens <= edge:
            return edge
    return BUCKET_EDGES[-1]


def build_qwen4_sft_buckets(
    examples: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 1024,
    seed: int = 3407,
) -> dict[int, list[tuple[list[int], list[int]]]]:
    """Tokenize SFT conversations via native `Qwen4ChatEncoder` and group into length buckets."""
    buckets: dict[int, list[tuple[list[int], list[int]]]] = defaultdict(list)
    skipped = 0
    for ex in examples:
        msgs = ex.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            skipped += 1
            continue
        ids, labels = encode_qwen4_sft_turn(tokenizer, msgs, reasoning_effort="off")
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            labels = labels[:max_seq_len]
        if not any(lbl != -100 for lbl in labels[1:]):
            skipped += 1
            continue
        buckets[bucket_len(len(ids))].append((ids, labels))

    rng = random.Random(seed)
    for items in buckets.values():
        rng.shuffle(items)
    if skipped > 0:
        print(f"[qwen4-sft] Skipped {skipped:,} empty/no-assistant turns.", flush=True)
    return dict(buckets)


def collate_qwen4_bucket(
    batch: list[tuple[list[int], list[int]]],
    *,
    pad_len: int,
    pad_id: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a bucket batch cleanly with SDPA-safe attention masks."""
    import torch

    bs = len(batch)
    ids = torch.full((bs, pad_len), pad_id, dtype=torch.long)
    labels = torch.full((bs, pad_len), -100, dtype=torch.long)
    mask = torch.zeros((bs, pad_len), dtype=torch.long)
    for idx, (seq_ids, seq_lbl) in enumerate(batch):
        ln = min(len(seq_ids), pad_len)
        ids[idx, :ln] = torch.tensor(seq_ids[:ln], dtype=torch.long)
        labels[idx, :ln] = torch.tensor(seq_lbl[:ln], dtype=torch.long)
        mask[idx, :ln] = 1
    return (
        ids.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        mask.to(device, non_blocking=True),
    )


def attach_qwen4_neftune(model: Any, alpha: float) -> Any:
    """Attach training-only NEFTune uniform embedding noise hook on `Qwen4MoeForCausalLM`."""
    import torch

    if alpha <= 0.0:
        return None
    emb = model.model.embed_tokens

    def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if not model.training:
            return out
        dims = float(out.size(1) * out.size(2))
        mag = alpha / math.sqrt(max(1.0, dims))
        return out + torch.empty_like(out).uniform_(-mag, mag)

    return emb.register_forward_hook(_hook)


def eval_qwen4_sft_val(
    model: Any,
    tokenizer: Any,
    val_df: pl.DataFrame,
    *,
    max_per_bucket: int = 80,
    batch_size: int = 4,
) -> dict[str, float]:
    """Compute held-out SFT assistant-only NLL across Mix v3 `val_sft` buckets."""
    import torch

    model.eval()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    metrics: dict[str, float] = {}
    all_nll: list[float] = []

    with torch.no_grad():
        for bname in sorted(val_df["bucket"].unique().to_list()):
            rows = val_df.filter(pl.col("bucket") == bname).head(max_per_bucket).to_dicts()
            encoded: list[tuple[list[int], list[int]]] = []
            for r in rows:
                ids, lbl = encode_qwen4_sft_turn(tokenizer, r["messages"], reasoning_effort="off")
                ids = ids[:1024]
                lbl = lbl[:1024]
                if any(x != -100 for x in lbl[1:]):
                    encoded.append((ids, lbl))
            if not encoded:
                continue
            tot_loss = 0.0
            tot_tok = 0
            for i in range(0, len(encoded), batch_size):
                chunk = encoded[i : i + batch_size]
                pad_l = max(len(x[0]) for x in chunk)
                b_ids, b_lbl, _ = collate_qwen4_bucket(chunk, pad_len=pad_l, pad_id=pad_id)
                # Right-padded causal sequences never attend forward to trailing pad tokens,
                # and pad labels are -100; omitting attention_mask avoids QSA all--inf rows.
                out = model.model(input_ids=b_ids, attention_mask=None, use_cache=False)
                loss, valid_cnt = chunked_ce_loss_and_count(
                    out.last_hidden_state, b_lbl, model.lm_head.weight, chunk_tokens=1024
                )
                cnt = int(valid_cnt.item())
                tot_loss += float(loss.item()) * cnt
                tot_tok += cnt
            nll = tot_loss / max(1, tot_tok)
            metrics[f"val_{bname}_nll"] = round(nll, 4)
            all_nll.append(nll)

    if all_nll:
        metrics["val_sft_mean_nll"] = round(sum(all_nll) / len(all_nll), 4)
    model.train()
    return metrics


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Zero-bleed Stage-2 SFT for Qwen4-35B-A3B.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument(
        "--resume-delta", type=Path, default=None, help="Optional Stage-1/2 delta dir"
    )
    parser.add_argument("--r-expert", type=int, default=16)
    parser.add_argument("--alpha-expert", type=float, default=32.0)
    parser.add_argument("--r-dense", type=int, default=64)
    parser.add_argument("--alpha-dense", type=float, default=128.0)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, nargs="*", default=[])
    parser.add_argument("--val-sft-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merge-export-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--target-batch-tokens", type=int, default=32_768)
    parser.add_argument("--lr", type=float, default=4.0e-5)
    parser.add_argument("--embed-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--neftune-alpha", type=float, default=5.0)
    parser.add_argument("--replay-token-ratio", type=float, default=0.12)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--ple-on-gpu", action="store_true", help="Keep 20B PLE on B300 HBM3e")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "sft_metrics.jsonl"

    t0 = time.time()
    if args.resume_delta is not None:
        manifest_in = json.loads(
            (args.resume_delta / "delta_manifest.json").read_text(encoding="utf-8")
        )
        adapter_cfg = Qwen4AdapterConfig(**manifest_in["adapter_config"])
        load_desc = f"{args.model} + delta {args.resume_delta}"
    else:
        adapter_cfg = Qwen4AdapterConfig(
            r_expert=args.r_expert,
            alpha_expert=args.alpha_expert,
            r_dense=args.r_dense,
            alpha_dense=args.alpha_dense,
            dropout=0.0,
            train_embeddings=True,
            train_lm_head=True,
            train_router_and_ple=True,
            train_hyper_connections=True,
            router_aux_loss_coef=0.001,
        )
        load_desc = (
            f"{args.model} (fresh MoE rsLoRA r_dense={args.r_dense}, r_expert={args.r_expert})"
        )

    print(
        f"[qwen4-sft] Loading {load_desc} (ple_on_gpu={args.ple_on_gpu})...",
        flush=True,
    )
    model, tokenizer, mem_info = load_qwen4_text_lm(
        args.model, device="cuda:0", gradient_checkpointing=True, ple_on_gpu=args.ple_on_gpu
    )
    adapt_stats = apply_qwen4_moe_rslora(model, adapter_cfg)
    if args.resume_delta is not None:
        load_qwen4_delta_checkpoint(model, args.resume_delta)
    print(f"[qwen4-sft] Placement={mem_info} | Adapter={adapt_stats}", flush=True)

    all_rows: list[dict[str, Any]] = pl.read_parquet(args.sft_parquet).to_dicts()
    for extra in args.extra_sft_parquet:
        if extra.exists():
            erows = pl.read_parquet(extra).to_dicts()
            all_rows.extend(erows)
            print(f"[qwen4-sft] Added {len(erows):,} turns from {extra}", flush=True)

    if args.replay_token_ratio > 0.0:
        nah_words = sum(int(r.get("words") or 30) for r in all_rows)
        target_rep_toks = int(
            nah_words
            * 1.4
            * (args.replay_token_ratio / max(1e-6, 1.0 - args.replay_token_ratio))
        )
        rep_msgs = load_token_budgeted_chat_replay(
            target_asst_tokens=max(60_000, target_rep_toks // 2),
            tokenizer=tokenizer,
            seed=args.seed,
        )
        all_rows.extend({"messages": m} for m in rep_msgs)
        print(f"[qwen4-sft] Added {len(rep_msgs):,} ES/EN chat replay turns", flush=True)

    buckets = build_qwen4_sft_buckets(all_rows, tokenizer, max_seq_len=1024, seed=args.seed)
    # 12,288 tokens/microbatch saturates B300/B200 Tensor Cores (~8k+ tok/s) with zero OOM
    mb_by_edge = {128: 96, 256: 48, 512: 24, 1024: 12} if args.ple_on_gpu else {
        128: 32,
        256: 16,
        512: 8,
        1024: 4,
    }
    microbatches: list[tuple[int, list[tuple[list[int], list[int]]]]] = []
    for edge, items in sorted(buckets.items()):
        mbs = mb_by_edge.get(edge, 2)
        for i in range(0, len(items), mbs):
            chunk = items[i : i + mbs]
            if chunk:
                microbatches.append((edge, chunk))
    random.Random(args.seed).shuffle(microbatches)

    step_groups: list[list[tuple[int, list[tuple[list[int], list[int]]]]]] = []
    cur_grp: list[tuple[int, list[tuple[list[int], list[int]]]]] = []
    cur_toks = 0
    for edge, chunk in microbatches:
        cur_grp.append((edge, chunk))
        cur_toks += edge * len(chunk)
        if cur_toks >= args.target_batch_tokens:
            step_groups.append(cur_grp)
            cur_grp = []
            cur_toks = 0
    if cur_grp:
        step_groups.append(cur_grp)

    total_steps = max(1, round(len(step_groups) * args.epochs))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    bkt_summary = ", ".join(f"{k}: {len(v):,}" for k, v in sorted(buckets.items()))
    print(f"[qwen4-sft] Buckets={{{bkt_summary}}} | steps={total_steps:,}", flush=True)

    opt, opt_counts = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
        fp32_master_weights=True,
    )
    print(f"[qwen4-sft] Optimizer: {opt_counts}", flush=True)

    val_df = pl.read_parquet(args.val_sft_parquet)
    step0_val = eval_qwen4_sft_val(model, tokenizer, val_df)
    print(f"[qwen4-sft] Step 0 Val: {step0_val}", flush=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 0, "event": "val", **step0_val}) + "\n")

    neft_hook = attach_qwen4_neftune(model, alpha=args.neftune_alpha)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    ema_loss: float | None = None
    last_val: dict[str, float] = step0_val

    try:
        model.train()
        for step in range(1, total_steps + 1):
            step_t0 = time.time()
            grp = step_groups[(step - 1) % len(step_groups)]
            lr_mult = lr_schedule_multiplier(
                step - 1,
                total_steps,
                schedule="cosine",
                warmup_frac=args.warmup_frac,
                min_ratio=args.min_lr_ratio,
            )
            opt.set_lr_multiplier(lr_mult)
            opt.zero_grad()

            total_seqs = sum(len(chunk) for _, chunk in grp)
            step_tokens = 0
            acc_lm = 0.0
            acc_aux = 0.0
            for edge, chunk in grp:
                b_ids, b_lbl, _ = collate_qwen4_bucket(chunk, pad_len=edge, pad_id=pad_id)
                # Right-padded causal sequences: valid tokens [0..L-1] cannot attend to trailing
                # pad tokens [L..edge-1], and pad labels are -100. Passing attention_mask=None
                # avoids Qwen4 QSA/GDN backward NaN on masked-out pad rows!
                loss, lm_val, aux_val = compute_qwen4_lm_and_aux_loss(
                    model, b_ids, b_lbl, attention_mask=None, chunk_tokens=1024
                )
                weight = float(len(chunk)) / float(max(1, total_seqs))
                (loss * weight).backward()
                acc_lm += lm_val * weight
                acc_aux += aux_val * weight
                step_tokens += edge * len(chunk)

            grad_norm = opt.step(max_grad_norm=1.0)
            dt = max(1e-6, time.time() - step_t0)
            ema_loss = acc_lm if ema_loss is None else 0.9 * ema_loss + 0.1 * acc_lm

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"step {step:4d}/{total_steps} | sft_lm={acc_lm:.4f} (ema={ema_loss:.4f}) "
                    f"| aux={acc_aux:.4f} | gnorm={grad_norm:.3f} | lr={args.lr * lr_mult:.2e} "
                    f"| {step_tokens / dt:,.0f} tok/s | VRAM={vram_gb:.1f}GB",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "event": "train",
                                "step": step,
                                "lm_loss": round(acc_lm, 4),
                                "ema_loss": round(ema_loss, 4),
                                "aux_loss": round(acc_aux, 4),
                                "grad_norm": round(grad_norm, 4)
                                if math.isfinite(grad_norm)
                                else -1.0,
                                "lr": round(args.lr * lr_mult, 8),
                                "tok_s": round(step_tokens / dt, 1),
                                "vram_gb": round(vram_gb, 2),
                            }
                        )
                        + "\n"
                    )

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
                last_val = eval_qwen4_sft_val(model, tokenizer, val_df)
                print(f"[qwen4-sft] Step {step} Val: {last_val}", flush=True)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": step, "event": "val", **last_val}) + "\n")
    finally:
        if neft_hook is not None:
            neft_hook.remove()

    final_delta = args.output_dir / "final_delta"
    save_qwen4_delta_checkpoint(
        model,
        final_delta,
        adapter_cfg,
        {
            "model": args.model,
            "total_steps": total_steps,
            "val": last_val,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        },
    )
    print(f"[qwen4-sft] Saved delta -> {final_delta}", flush=True)

    if args.merge_export_dir is not None:
        import shutil

        print(
            f"[qwen4-sft] Merging rsLoRA in FP32 and exporting to {args.merge_export_dir}...",
            flush=True,
        )
        n_merged = merge_qwen4_moe_rslora(model)
        model.config.use_cache = True
        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = False
        args.merge_export_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.merge_export_dir, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_export_dir)
        base_dir = Path(args.model)
        if base_dir.is_dir():
            for py_f in base_dir.glob("*.py"):
                dst = args.merge_export_dir / py_f.name
                if not dst.exists():
                    shutil.copy2(py_f, dst)
        print(f"[qwen4-sft] Merged {n_merged} wrappers -> {args.merge_export_dir}", flush=True)

    print(f"[qwen4-sft] DONE in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
