"""Anchored Stage-1 CPT (+ optional Stage-1B pure living secular annealing) for Qwen4-35B-A3B.

Runs comfortably on 1x NVIDIA B200 (180 GB) by keeping Qwen4's 20B Layer-2 PLE n-gram table
in CPU RAM (~40 GB) and placing the 35B text LM (~70 GB bf16) on GPU, training:
- High-rank MoE rsLoRA across all 256 routed experts (`r_expert=16`) + shared expert + GDN + QSA
- Unfrozen `embed_tokens`, `lm_head` (lower `embed_lr`), router gates, and Layer-2 `ple` projections
- Active MoE router load-balancing auxiliary loss (`router_aux_loss_coef=0.01`)
- 25% balanced ES/EN replay (eliminates catastrophic forgetting, verified on Exp 002-v2)
- Checkpointed chunked 248k-vocab CE loss (avoids materializing giant `(B, T, 248320)` FP32 logits)
- Compact `qwen4_delta.safetensors` (~4.5 GB) checkpoint saves for fast Stage-2 handoff & souping
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    lr_schedule_multiplier,
)
from tlahtolli_train.frontier_cpt import load_es_en_replay_standalone
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    load_qwen4_delta_checkpoint,
    load_qwen4_text_lm,
    save_qwen4_delta_checkpoint,
)

if TYPE_CHECKING:
    import torch


def pack_texts_to_blocks(
    texts: list[str],
    tokenizer: Any,
    *,
    seq_len: int,
    eos_id: int,
) -> np.ndarray:
    """Tokenize documents and pack into contiguous `(N, seq_len)` uint32 blocks."""
    buf: list[int] = []
    blocks: list[list[int]] = []
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(int(x) for x in ids)
        buf.append(eos_id)
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = buf[seq_len:]
    if not blocks:
        return np.zeros((0, seq_len), dtype=np.uint32)
    return np.asarray(blocks, dtype=np.uint32)


def chunked_ce_loss_and_count(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 next-token cross-entropy in memory-bounded token chunks."""
    import torch
    import torch.nn.functional as F

    shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    shift_y = labels[:, 1:].reshape(-1)
    valid_mask = shift_y != -100
    valid_count = valid_mask.sum()
    if int(valid_count.item()) == 0:
        return hidden.new_zeros((), dtype=torch.float32), valid_count

    valid_h = shift_h[valid_mask]
    valid_y = shift_y[valid_mask]
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    n = int(valid_y.shape[0])
    for start in range(0, n, chunk_tokens):
        end = min(start + chunk_tokens, n)
        logits_c = F.linear(valid_h[start:end], lm_head_weight).float()
        total_loss = total_loss + F.cross_entropy(logits_c, valid_y[start:end], reduction="sum")
    return total_loss / valid_count.clamp_min(1).float(), valid_count


def checkpointed_chunked_ce(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Memory-safe checkpointed chunked cross-entropy for 248,320-token vocabulary."""
    import torch
    from torch.utils.checkpoint import checkpoint as grad_checkpoint

    def _fn(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        loss, _ = chunked_ce_loss_and_count(h, labels, w, chunk_tokens=chunk_tokens)
        return loss

    out = grad_checkpoint(_fn, hidden, lm_head_weight, use_reentrant=False)
    if not isinstance(out, torch.Tensor):
        msg = f"Expected Tensor from grad_checkpoint, got {type(out)}"
        raise TypeError(msg)
    return out


def compute_qwen4_lm_and_aux_loss(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, float, float]:
    """Forward `Qwen4MoeForCausalLM.model` -> chunked 248k-vocab CE + MoE router aux loss."""
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import load_balancing_loss_func

    outputs = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    hidden: torch.Tensor = outputs.last_hidden_state
    lm_loss = checkpointed_chunked_ce(
        hidden,
        labels,
        model.lm_head.weight,
        chunk_tokens=chunk_tokens,
    )
    aux_val = 0.0
    total_loss = lm_loss
    router_logits = getattr(outputs, "router_logits", None)
    aux_coef = float(getattr(model, "router_aux_loss_coef", 0.0))
    if router_logits is not None and aux_coef > 0.0:
        aux_loss = load_balancing_loss_func(
            router_logits,
            model.num_experts,
            model.num_experts_per_tok,
            attention_mask,
        )
        if isinstance(aux_loss, torch.Tensor):
            aux_val = float(aux_loss.detach().item())
            total_loss = lm_loss + aux_coef * aux_loss.to(lm_loss.device)
    return total_loss, float(lm_loss.detach().item()), aux_val


def eval_qwen4_nll_probes(
    model: Any,
    tokenizer: Any,
    val_df: pl.DataFrame,
    *,
    benchmarks_json: Path | None = None,
    max_per_bucket: int = 40,
    max_len: int = 512,
    batch_size: int = 4,
) -> dict[str, float]:
    """Evaluate held-out Nahuatl bucket NLL/PPL + BOUQuET ES/EN forgetting probes."""
    import torch

    model.eval()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def _mean_nll(texts: list[str]) -> float:
        total_loss = 0.0
        total_tok = 0
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_txt = texts[start : start + batch_size]
                seqs = [tokenizer.encode(t, add_special_tokens=False)[:max_len] for t in batch_txt]
                seqs = [s for s in seqs if len(s) >= 2]
                if not seqs:
                    continue
                max_l = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device="cuda")
                mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device="cuda")
                lbl = torch.full((len(seqs), max_l), -100, dtype=torch.long, device="cuda")
                for idx, s in enumerate(seqs):
                    ln = len(s)
                    ids[idx, :ln] = torch.tensor(s, dtype=torch.long, device="cuda")
                    mask[idx, :ln] = 1
                    lbl[idx, :ln] = ids[idx, :ln]
                outputs = model.model(input_ids=ids, attention_mask=mask, use_cache=False)
                loss, valid_cnt = chunked_ce_loss_and_count(
                    outputs.last_hidden_state, lbl, model.lm_head.weight, chunk_tokens=1024
                )
                cnt = int(valid_cnt.item())
                total_loss += float(loss.item()) * cnt
                total_tok += cnt
        return total_loss / max(1, total_tok)

    metrics: dict[str, float] = {}
    nah_nlls: list[float] = []
    for bucket in sorted(val_df["bucket"].unique().to_list()):
        sub = val_df.filter(pl.col("bucket") == bucket)["text"].to_list()[:max_per_bucket]
        if not sub:
            continue
        nll = _mean_nll([str(t) for t in sub])
        metrics[f"val_{bucket}_nll"] = round(nll, 4)
        metrics[f"val_{bucket}_ppl"] = round(math.exp(min(nll, 20.0)), 2)
        nah_nlls.append(nll)

    if nah_nlls:
        nah_mean = sum(nah_nlls) / len(nah_nlls)
        metrics["nah_all_nll"] = round(nah_mean, 4)
        metrics["nah_all_ppl"] = round(math.exp(min(nah_mean, 20.0)), 2)

    if benchmarks_json is not None and benchmarks_json.exists():
        bm: dict[str, list[dict[str, Any]]] = json.loads(
            benchmarks_json.read_text(encoding="utf-8")
        )
        es_refs = [str(ex.get("tgt") or "") for ex in bm.get("bouquet_dev_nhe_to_es", [])[:120]]
        en_refs = [str(ex.get("tgt") or "") for ex in bm.get("bouquet_dev_nhe_to_en", [])[:120]]
        es_refs = [t for t in es_refs if len(t) > 5]
        en_refs = [t for t in en_refs if len(t) > 5]
        if es_refs:
            es_nll = _mean_nll(es_refs)
            metrics["probe_es_nll"] = round(es_nll, 4)
            metrics["probe_es_ppl"] = round(math.exp(min(es_nll, 20.0)), 2)
        if en_refs:
            en_nll = _mean_nll(en_refs)
            metrics["probe_en_nll"] = round(en_nll, 4)
            metrics["probe_en_ppl"] = round(math.exp(min(en_nll, 20.0)), 2)

    model.train()
    return metrics


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(
        description="Anchored Stage-1 CPT / Stage-1B Annealing for Qwen4-35B-A3B on 1x B200."
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--stage1-parquet", type=Path, required=True)
    parser.add_argument("--val-cpt-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-delta", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs; >0 = smoke/cap")
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--embed-lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--r-expert", type=int, default=16)
    parser.add_argument("--alpha-expert", type=float, default=32.0)
    parser.add_argument("--r-dense", type=int, default=64)
    parser.add_argument("--alpha-dense", type=float, default=128.0)
    parser.add_argument("--router-aux-coef", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--ple-on-gpu", action="store_true", help="Keep 20B PLE on B300 HBM3e")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_metrics.jsonl"

    t0 = time.time()
    print(
        f"[qwen4-cpt] Loading {args.model} (text-only, ple_on_gpu={args.ple_on_gpu})...",
        flush=True,
    )
    model, tokenizer, mem_info = load_qwen4_text_lm(
        args.model, device="cuda:0", gradient_checkpointing=True, ple_on_gpu=args.ple_on_gpu
    )
    print(f"[qwen4-cpt] Placement: {mem_info}", flush=True)

    adapter_cfg = Qwen4AdapterConfig(
        r_expert=args.r_expert,
        alpha_expert=args.alpha_expert,
        r_dense=args.r_dense,
        alpha_dense=args.alpha_dense,
        router_aux_loss_coef=args.router_aux_coef,
    )
    adapt_stats = apply_qwen4_moe_rslora(model, adapter_cfg)
    print(f"[qwen4-cpt] Adapter stats: {adapt_stats}", flush=True)

    if args.resume_delta is not None:
        res = load_qwen4_delta_checkpoint(model, args.resume_delta)
        print(
            f"[qwen4-cpt] Resumed {res['loaded_tensors']} delta tensors from {args.resume_delta}",
            flush=True,
        )

    print(f"[qwen4-cpt] Loading CPT data from {args.stage1_parquet}...", flush=True)
    df = pl.read_parquet(args.stage1_parquet)
    nah_texts = [str(t) for t in df["text"].to_list()]
    nah_words = (
        int(df["words"].sum())
        if "words" in df.columns
        else sum(len(t.split()) for t in nah_texts)
    )
    replay_texts: list[str] = []
    if args.replay_ratio > 0.0:
        rep_words = int(nah_words * (args.replay_ratio / max(1e-6, 1.0 - args.replay_ratio)))
        rep_rows = load_es_en_replay_standalone(target_words=rep_words, seed=args.seed)
        replay_texts = [str(r["text"]) for r in rep_rows]
    all_texts = nah_texts + replay_texts
    random.Random(args.seed).shuffle(all_texts)

    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 248044)
    packed_np = pack_texts_to_blocks(all_texts, tokenizer, seq_len=args.seq_len, eos_id=eos_id)
    packed = torch.from_numpy(packed_np.astype(np.int64))
    n_seqs = int(packed.shape[0])
    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    seqs_per_step = args.micro_batch * args.grad_accum
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    print(
        f"[qwen4-cpt] Packed {n_seqs:,} seqs x {args.seq_len} "
        f"({n_seqs * args.seq_len / 1e6:.1f}M tok) | steps={total_steps:,} "
        f"(tok/step={tokens_per_step:,})",
        flush=True,
    )

    opt, opt_counts = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
        fp32_master_weights=True,
    )
    print(f"[qwen4-cpt] Optimizer: {opt_counts}", flush=True)

    val_df = pl.read_parquet(args.val_cpt_parquet)
    step0_val = eval_qwen4_nll_probes(
        model, tokenizer, val_df, benchmarks_json=args.benchmarks_json
    )
    print(f"[qwen4-cpt] Step 0 Val: {step0_val}", flush=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 0, "event": "val", **step0_val}) + "\n")

    model.train()
    ema_loss: float | None = None
    seq_cursor = 0
    perm = torch.randperm(n_seqs)
    last_val: dict[str, float] = step0_val

    for step in range(1, total_steps + 1):
        step_t0 = time.time()
        lr_mult = lr_schedule_multiplier(
            step - 1,
            total_steps,
            schedule="cosine",
            warmup_frac=args.warmup_frac,
            min_ratio=args.min_lr_ratio,
        )
        opt.set_lr_multiplier(lr_mult)
        opt.zero_grad()

        acc_lm = 0.0
        acc_aux = 0.0
        for _ in range(args.grad_accum):
            if seq_cursor + args.micro_batch > n_seqs:
                perm = torch.randperm(n_seqs)
                seq_cursor = 0
            idx = perm[seq_cursor : seq_cursor + args.micro_batch]
            seq_cursor += args.micro_batch
            batch_ids = packed[idx].to("cuda", non_blocking=True)
            loss, lm_val, aux_val = compute_qwen4_lm_and_aux_loss(
                model,
                batch_ids,
                batch_ids,
                chunk_tokens=1024,
            )
            (loss / float(args.grad_accum)).backward()
            acc_lm += lm_val / float(args.grad_accum)
            acc_aux += aux_val / float(args.grad_accum)

        grad_norm = opt.step(max_grad_norm=1.0)
        dt = max(1e-6, time.time() - step_t0)
        tok_s = tokens_per_step / dt
        ema_loss = acc_lm if ema_loss is None else 0.9 * ema_loss + 0.1 * acc_lm

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            rec = {
                "step": step,
                "total_steps": total_steps,
                "lm_loss": round(acc_lm, 4),
                "ema_loss": round(ema_loss, 4),
                "aux_loss": round(acc_aux, 4),
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else -1.0,
                "lr": round(args.lr * lr_mult, 8),
                "tok_s": round(tok_s, 1),
                "vram_gb": round(vram_gb, 2),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            print(
                f"step {step:4d}/{total_steps} | lm={acc_lm:.4f} (ema={ema_loss:.4f}) "
                f"| aux={acc_aux:.4f} | gnorm={grad_norm:.3f} | lr={args.lr * lr_mult:.2e} "
                f"| {tok_s:,.0f} tok/s | VRAM={vram_gb:.1f}GB",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "train", **rec}) + "\n")

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
            last_val = eval_qwen4_nll_probes(
                model, tokenizer, val_df, benchmarks_json=args.benchmarks_json
            )
            print(f"[qwen4-cpt] Step {step} Val: {last_val}", flush=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "event": "val", **last_val}) + "\n")

        if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
            ckpt = args.output_dir / f"delta_step_{step}"
            save_qwen4_delta_checkpoint(model, ckpt, adapter_cfg, {"step": step, "val": last_val})
            print(f"[qwen4-cpt] Saved checkpoint -> {ckpt}", flush=True)

    final_dir = args.output_dir / "final_delta"
    save_qwen4_delta_checkpoint(
        model,
        final_dir,
        adapter_cfg,
        {
            "model": args.model,
            "total_steps": total_steps,
            "val": last_val,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        },
    )
    print(f"[qwen4-cpt] DONE in {(time.time() - t0) / 60.0:.2f} min -> {final_dir}", flush=True)


if __name__ == "__main__":
    main()
