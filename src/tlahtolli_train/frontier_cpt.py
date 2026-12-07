"""Frontier Blackwell Ultra (B300/B200) Stage-1 Continued Pretraining (CPT) for Qwen3.5.

Combines every empirically verified optimization from our B300 benchmark suite:
  1. FLA 0.6.1 Triton 3.9 GDN2 + Triton causal_conv1d + fused rms_norm_gated (24 GDN layers)
  2. TorchAO MXFP8 (tcgen05 1x32 block-scaled FP8) w/ high-precision bf16 islands
  3. Per-layer torch.compile (zero VLM graph breaks, -70 GiB VRAM, +46% tok/s)
  4. LigerFusedLinearCrossEntropyLoss (eliminates 51.7 GiB [B*T, 248320] logit allocation)
  5. PyTorch 2.12 native torch.optim.Muon (2D hidden weights, match_rms_adamw) + fused AdamW
  6. Warmup-Stable-Decay (WSD) schedule with Stable Trunk checkpointing for 10-min branching
  7. Pre-tokenized uint32 packed memmap cache for zero CPU/dataloader bottleneck (>40k tok/s)
  8. Clean standard HuggingFace bf16 safetensors export (zero TorchAO/_orig_mod wrappers)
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
from tlahtolli_train.stage1_cpt import load_es_en_replay


def prepare_packed_tokens(
    train_parquet: Path,
    tokenizer: Any,
    *,
    seq_len: int = 2048,
    replay_ratio: float = 0.15,
    cache_dir: Path | None = None,
    seed: int = 3407,
) -> np.ndarray:
    """Tokenize and pack Stage-1 CPT corpus + ES/EN replay into a [N, seq_len] uint32 array."""
    cache_file = (
        cache_dir / f"stage1_packed_s{seq_len}_r{round(replay_ratio * 100)}.npy"
        if cache_dir is not None
        else None
    )
    if cache_file is not None and cache_file.exists():
        print(f"[data] Loading cached packed tokens from {cache_file}...", flush=True)
        arr = np.load(str(cache_file), mmap_mode="r")
        print(f"[data] Loaded {arr.shape[0]:,} packed sequences ({arr.size:,} tokens)", flush=True)
        return arr

    t0 = time.time()
    df = pl.read_parquet(str(train_parquet))
    texts = df["text"].to_list()
    tlahtolli_words = int(df["words"].sum())
    print(f"[data] Loaded {len(texts):,} Tlahtolli docs ({tlahtolli_words:,} words)", flush=True)

    if replay_ratio > 0:
        replay_words = int(tlahtolli_words * (replay_ratio / (1.0 - replay_ratio)))
        replay_rows = load_es_en_replay(replay_words, seed=seed)
        texts.extend(r["text"] for r in replay_rows)

    rng = random.Random(seed)
    rng.shuffle(texts)

    eos = tokenizer.eos_token or "<|endoftext|>"
    eos_id = tokenizer.eos_token_id
    print(f"[data] Batch-tokenizing {len(texts):,} docs (EOS={eos!r}, id={eos_id})...", flush=True)

    chunks: list[np.ndarray] = []
    batch_sz = 4096
    for i in range(0, len(texts), batch_sz):
        batch = texts[i : i + batch_sz]
        enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        flat: list[int] = []
        for seq in enc:
            if seq:
                flat.extend(seq)
                if eos_id is not None:
                    flat.append(int(eos_id))
        if flat:
            chunks.append(np.asarray(flat, dtype=np.uint32))

    all_ids = np.concatenate(chunks)
    n_seqs = len(all_ids) // seq_len
    packed = all_ids[: n_seqs * seq_len].reshape(n_seqs, seq_len)
    print(
        f"[data] Packed {n_seqs:,} sequences ({packed.size:,} tokens) in {time.time() - t0:.1f}s",
        flush=True,
    )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_file), packed)
        print(f"[data] Saved packed cache to {cache_file}", flush=True)

    return packed


@torch.inference_mode()
def eval_nll_buckets(
    model: Any,
    tokenizer: Any,
    val_parquet: Path,
    benchmarks_json: Path | None = None,
    *,
    max_seq_length: int = 2048,
    max_per_bucket: int = 250,
    eval_batch_size: int = 16,
) -> dict[str, float]:
    """Compute exact per-bucket Nahuatl NLL/PPL + optional ES/EN retention probe via Liger FLCE."""
    model.eval()
    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
    eos = tokenizer.eos_token or "<|endoftext|>"

    vdf = pl.read_parquet(str(val_parquet))
    buckets: dict[str, list[str]] = {}
    for row in vdf.iter_rows(named=True):
        bkt = str(row.get("bucket", "all"))
        lst = buckets.setdefault(bkt, [])
        if len(lst) < max_per_bucket:
            lst.append(str(row["text"]) + eos)

    if benchmarks_json is not None and benchmarks_json.exists():
        bm = json.loads(benchmarks_json.read_text(encoding="utf-8"))
        es_refs = [str(ex["target"]) + eos for ex in bm.get("bouquet_nhe_es_dev", [])[:150]]
        en_refs = [str(ex["target"]) + eos for ex in bm.get("bouquet_nhe_en_dev", [])[:150]]
        if es_refs:
            buckets["probe_es"] = es_refs
        if en_refs:
            buckets["probe_en"] = en_refs

    metrics: dict[str, float] = {}
    nah_loss = 0.0
    nah_toks = 0

    for bkt, texts in sorted(buckets.items()):
        bl, bn = 0.0, 0
        for i in range(0, len(texts), eval_batch_size):
            batch = texts[i : i + eval_batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_length,
            ).to("cuda")
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            out = model.model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
            )
            hidden = out[0]
            h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
            lbl = labels[:, 1:].contiguous().view(-1)
            valid = int((lbl != -100).sum().item())
            if valid > 0:
                loss_val = float(flce(model.lm_head.weight, h, lbl).item())
                bl += loss_val * valid
                bn += valid
        avg_nll = bl / max(1, bn)
        metrics[f"{bkt}_nll"] = round(avg_nll, 4)
        metrics[f"{bkt}_ppl"] = round(math.exp(min(avg_nll, 20.0)), 2)
        if not bkt.startswith("probe_"):
            nah_loss += bl
            nah_toks += bn

    nah_nll = nah_loss / max(1, nah_toks)
    metrics["nah_all_nll"] = round(nah_nll, 4)
    metrics["nah_all_ppl"] = round(math.exp(min(nah_nll, 20.0)), 2)
    model.train()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Frontier B300 Stage-1 CPT (MXFP8 + FLA + Liger + Muon + WSD)"
    )
    parser.add_argument("--base-model", type=str, default="unsloth/Qwen3.5-4B")
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stable-trunk-dir", type=Path, default=None, help="Save pre-decay WSD trunk here"
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/root/work/cache"))
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--precision", choices=["mxfp8", "fp8", "bf16"], default="mxfp8")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false", default=True)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Peak Muon LR (or AdamW body LR)")
    parser.add_argument(
        "--adam-lr", type=float, default=4.0e-5, help="Peak AdamW body LR when using Muon"
    )
    parser.add_argument(
        "--embed-lr", type=float, default=2.0e-5, help="Peak embed_tokens/lm_head LR"
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--warmup-frac", type=float, default=0.04)
    parser.add_argument("--decay-frac", type=float, default=0.15)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--skip-pre-val", action="store_true", default=False)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    print(
        f"[frontier_cpt] Loading {args.base_model} | precision={args.precision} "
        f"| compile={args.use_compile} | opt={args.optimizer} | sched={args.schedule}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    packed = prepare_packed_tokens(
        args.train_parquet,
        tokenizer,
        seq_len=args.max_seq_length,
        replay_ratio=args.replay_ratio,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model,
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
    print(f"[frontier_cpt] Kernels wired: {json.dumps(kernel_info)}", flush=True)

    optimizers, base_lrs, opt_counts = build_frontier_optimizers(
        model,
        optimizer=args.optimizer,
        lr=args.lr,
        adam_lr=args.adam_lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
    )
    print(f"[frontier_cpt] Optimizers: {json.dumps(opt_counts)}", flush=True)
    all_params = [p for p in model.parameters() if p.requires_grad]

    n_seqs = packed.shape[0]
    seqs_per_step = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    total_steps = (
        args.max_steps if args.max_steps > 0 else round(steps_per_epoch * args.epochs)
    )
    toks_per_step = seqs_per_step * args.max_seq_length
    decay_start_step = (
        round(total_steps * (1.0 - args.decay_frac)) if args.schedule == "wsd" else -1
    )

    print(
        f"[frontier_cpt] Plan: {total_steps:,} steps ({args.epochs:.2f} ep) | "
        f"B={args.batch_size} x ga={args.grad_accum} = {toks_per_step:,} tok/step "
        f"({total_steps * toks_per_step / 1e6:.1f}M total tokens) | "
        f"WSD decay_start={decay_start_step}",
        flush=True,
    )

    if args.skip_pre_val:
        pre_val: dict[str, float] = {}
    else:
        print("[frontier_cpt] Running Step-0 per-bucket validation...", flush=True)
        pre_val = eval_nll_buckets(
            model,
            tokenizer,
            args.val_parquet,
            args.benchmarks_json,
            max_seq_length=args.max_seq_length,
        )
        print(f"[frontier_cpt] Step-0 val: {json.dumps(pre_val)}", flush=True)

    # Deterministic shuffled index order across epochs
    rng = np.random.default_rng(args.seed)
    order_chunks = [rng.permutation(n_seqs) for _ in range(math.ceil(args.epochs) + 1)]
    seq_order = np.concatenate(order_chunks)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_nah_nll = float("inf")
    t_train = time.perf_counter()
    t_window = t_train
    toks_window = 0
    loss_window = 0.0
    steps_window = 0

    for step in range(1, total_steps + 1):
        mult = lr_schedule_multiplier(
            step - 1,
            total_steps,
            schedule=args.schedule,
            warmup_frac=args.warmup_frac,
            decay_frac=args.decay_frac,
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
            batch_np = np.asarray(packed[idx_slice], dtype=np.int64)
            x = torch.from_numpy(batch_np).pin_memory().to("cuda", non_blocking=True)
            loss = model(input_ids=x, labels=x).loss / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        for opt in optimizers:
            opt.step()

        loss_window += step_loss
        steps_window += 1
        toks_window += toks_per_step

        if step == 3:
            # Reset throughput timer after initial torch.compile warmup steps
            torch.cuda.synchronize()
            t_window = time.perf_counter()
            toks_window = 0

        if step % args.log_steps == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            tok_s = toks_window / dt if toks_window > 0 else 0.0
            est_tf = (6 * 4.21e9 * tok_s) / 1e12
            avg_loss = loss_window / max(1, steps_window)
            eta_min = (
                ((total_steps - step) * toks_per_step / max(1.0, tok_s)) / 60.0
                if tok_s > 0
                else 0.0
            )
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"step {step:4d}/{total_steps} ({step / steps_per_epoch:.2f} ep) | "
                f"loss={avg_loss:.4f} | gn={gn:.2f} | lr={args.lr * mult:.2e} | "
                f"{tok_s:7,.0f} tok/s ({est_tf:6.1f} TF) | "
                f"vram={peak_gb:.1f} GiB | ETA={eta_min:.1f}m",
                flush=True,
            )
            t_window = now
            toks_window = 0
            loss_window = 0.0
            steps_window = 0

        # Save WSD Stable Trunk right before cosine decay starts (for 10-min downstream branching!)
        if args.stable_trunk_dir is not None and step == decay_start_step:
            print(
                f"[frontier_cpt] Saving WSD Stable Trunk at step {step} -> {args.stable_trunk_dir}",
                flush=True,
            )
            save_clean_bf16_checkpoint(model, tokenizer, args.stable_trunk_dir)

        if step % args.eval_steps == 0 or step == total_steps:
            val_m = eval_nll_buckets(
                model,
                tokenizer,
                args.val_parquet,
                args.benchmarks_json,
                max_seq_length=args.max_seq_length,
            )
            val_m["step"] = step
            val_m["epoch"] = round(step / steps_per_epoch, 3)
            history.append(val_m)
            print(f"[frontier_cpt] VAL step {step}: {json.dumps(val_m)}", flush=True)
            if val_m["nah_all_nll"] < best_nah_nll:
                best_nah_nll = val_m["nah_all_nll"]

        if args.save_steps > 0 and step % args.save_steps == 0 and step < total_steps:
            ckpt_dir = args.output_dir / f"ckpt_step{step}"
            print(
                f"[frontier_cpt] Saving intermediate clean bf16 checkpoint -> {ckpt_dir}",
                flush=True,
            )
            save_clean_bf16_checkpoint(model, tokenizer, ckpt_dir)
            # Keep only the latest intermediate checkpoint to keep disk clean
            for old in sorted(args.output_dir.glob("ckpt_step*")):
                if old != ckpt_dir and old.is_dir():
                    import shutil

                    shutil.rmtree(old, ignore_errors=True)

    print(f"[frontier_cpt] Saving final clean bf16 checkpoint -> {args.output_dir}", flush=True)
    save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)

    # Clean intermediate step ckpt once final model is saved
    for old in sorted(args.output_dir.glob("ckpt_step*")):
        if old.is_dir():
            import shutil

            shutil.rmtree(old, ignore_errors=True)

    summary = {
        "stage": "frontier_b300_stage1_cpt",
        "base_model": args.base_model,
        "precision": args.precision,
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "lr": args.lr,
        "adam_lr": args.adam_lr,
        "embed_lr": args.embed_lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "total_steps": total_steps,
        "total_tokens": total_steps * toks_per_step,
        "kernel_info": kernel_info,
        "opt_counts": opt_counts,
        "pre_val": pre_val,
        "val_history": history,
        "final_val": history[-1] if history else {},
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "train_only_min": round((time.perf_counter() - t_train) / 60.0, 2),
    }
    (args.output_dir / "stage1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[frontier_cpt] DONE in {summary['elapsed_min']} min! Summary saved.", flush=True)


if __name__ == "__main__":
    main()
