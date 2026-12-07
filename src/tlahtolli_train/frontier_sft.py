"""Frontier Blackwell (B200/B300) Stage-2 SFT v3 for Qwen3.5.

Implements 2025-2026 frontier SFT breakthroughs on our 1.08 PFLOPS Blackwell stack:
  1. Zero Cross-Turn Gated DeltaNet Bleed: Length-bucketed dynamic batching (`128/256/512/1024`
     compiled buckets, 1 turn per row, SDPA-safe padded dummy rows, exact sequence-weighted
     gradient accumulation across heterogeneous buckets!).
  2. Memory-Checkpointed Chunked CE / ICLR 2026 Dynamic Fine-Tuning (`--loss-type dft` /
     `dft_smooth` / `ce`, arXiv:2508.05629) with `nll.clamp(max=100.0)` and zero VRAM spike.
  3. FP32 Master Weights (`FP32MasterOptimizer`) around Muon/AdamW so low-LR SFT updates
     (`lr=1.5e-5..4e-5`) and weight decay never underflow bf16 ULP!
  4. Tulu-3 / OLMo-2 Sample-Level Loss Averaging + Token-Balanced Root-Turn ES/EN Replay
     (`--replay-token-ratio 0.10`, `max_asst_words=80`, `oasst2` root/rank==0 + `aya_dataset`
     ES fallback, stripped of `</think>` & refusal boilerplate).
  5. NEFTune (`--neftune-alpha 5.0`, ICLR 2024): Training-only embedding noise for OOD gain.
  6. Per-bucket held-out `val_sft` (`secular_mt`, `lexical_orth`, `all`) selecting best
     checkpoint strictly on **`secular_mt`** + saving `stage2a_best` AND `polish_final`!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    lr_schedule_multiplier,
    patch_qwen35_frontier_kernels,
    save_clean_bf16_checkpoint,
)

if TYPE_CHECKING:
    import torch

LossType = Literal["ce", "dft", "dft_smooth"]

# Fixed compiled bucket lengths -> dynamic microbatch size (~12k-16k toks/microbatch, 0 bleed!)
_BUCKETS: list[tuple[int, int]] = [
    (128, 96),
    (256, 64),
    (512, 32),
    (1024, 16),
]

_REFUSAL_SUBSTRS = (
    "as an ai",
    "como modelo de lenguaje",
    "como inteligencia artificial",
    "</think>",
    "<think>",
)


def _is_clean_replay_turn(user_txt: str, asst_txt: str, *, max_asst_words: int = 80) -> bool:
    if not (10 <= len(user_txt) <= 600):
        return False
    wc = len(asst_txt.split())
    if not (3 <= wc <= max_asst_words):
        return False
    low = asst_txt.lower()
    return not any(s in low for s in _REFUSAL_SUBSTRS)


def load_token_budgeted_chat_replay(
    target_asst_tokens: int,
    tokenizer: Any,
    *,
    max_asst_words: int = 80,
    seed: int = 3407,
) -> list[list[dict[str, str]]]:
    """Load clean 50/50 ES/EN single-turn chat replay capped strictly by ASSISTANT TOKEN budget."""
    from datasets import load_dataset

    if target_asst_tokens <= 0:
        return []
    es_budget = target_asst_tokens // 2
    en_budget = target_asst_tokens - es_budget
    out: list[list[dict[str, str]]] = []

    print(
        f"[replay] Loading token-budgeted ES/EN chat replay (~{target_asst_tokens:,} asst toks)...",
        flush=True,
    )
    # 1. Spanish root-turn replay from OpenAssistant/oasst2 (rank==0, root prompter only!)
    es_toks = 0
    try:
        ds_es = load_dataset("OpenAssistant/oasst2", split="train")
        by_id: dict[str, dict[str, Any]] = {
            str(r["message_id"]): r
            for r in ds_es
            if r.get("lang") == "es"
            and not r.get("deleted")
            and r.get("review_result") is not False
        }
        es_pairs: list[list[dict[str, str]]] = []
        for r in by_id.values():
            if r.get("role") != "assistant":
                continue
            rank = r.get("rank")
            if rank is not None and rank != 0:
                continue
            pid = r.get("parent_id")
            if pid not in by_id:
                continue
            parent = by_id[str(pid)]
            # Strict root-turn filter: parent must be a root prompter (no missing prior context!)
            if parent.get("role") != "prompter" or parent.get("parent_id") is not None:
                continue
            u = str(parent.get("text") or "").strip()
            a = str(r.get("text") or "").strip()
            if _is_clean_replay_turn(u, a, max_asst_words=max_asst_words):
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
        print(
            f"[replay] Loaded {len(out):,} ES oasst2 root turns ({es_toks:,} asst toks)",
            flush=True,
        )
    except Exception as exc:
        print(f"[replay] WARNING: oasst2 ES failed ({exc})", flush=True)

    # 1b. CohereLabs/aya_dataset Spanish top-up if oasst2 root turns fell short of es_budget
    if es_toks < es_budget:
        aya_start = len(out)
        try:
            ds_aya = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True)
            ds_aya = ds_aya.shuffle(seed=seed + 5, buffer_size=2000)
            for r in ds_aya:
                if str(r.get("language_code") or "").lower() != "spa":
                    continue
                u = str(r.get("inputs") or "").strip()
                a = str(r.get("targets") or "").strip()
                if _is_clean_replay_turn(u, a, max_asst_words=max_asst_words):
                    nt = len(tokenizer.encode(a, add_special_tokens=False))
                    out.append(
                        [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
                    )
                    es_toks += nt
                    if es_toks >= es_budget:
                        break
            print(
                f"[replay] Topped up +{len(out) - aya_start:,} ES aya turns "
                f"(total ES={es_toks:,} asst toks)",
                flush=True,
            )
        except Exception as exc:
            print(f"[replay] WARNING: aya_dataset ES top-up failed ({exc})", flush=True)

    # 2. English root-turn replay from ultrachat_200k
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
                if _is_clean_replay_turn(u, a, max_asst_words=max_asst_words):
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
    """Tokenize single-turn SFT examples with exact `prompt + answer + [eos_id]` masking.

    Guarantees:
      - Zero dependence on fragile subsequence search.
      - Never supervises trailing `\\n` after `<|im_end|>`.
      - Skips examples exceeding `max_seq_len` so we never train a turn missing `<|im_end|>`.
    """
    if not messages_list:
        return [], 0

    eos_id = getattr(tokenizer, "eos_token_id", None)
    examples: list[tuple[list[int], list[int]]] = []
    total_asst_toks = 0

    for msgs in messages_list:
        if len(msgs) < 2:
            continue
        user_msg = msgs[0]
        asst_txt = str(msgs[1].get("content") or "").strip()
        if not asst_txt:
            continue

        prompt_txt = tokenizer.apply_chat_template(
            [user_msg], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids: list[int] = list(tokenizer.encode(prompt_txt, add_special_tokens=False))
        a_ids: list[int] = list(tokenizer.encode(asst_txt, add_special_tokens=False))
        if eos_id is not None:
            a_ids.append(int(eos_id))

        ids = p_ids + a_ids
        if len(ids) < 8 or len(ids) > max_seq_len or not a_ids:
            continue

        labels = ([-100] * len(p_ids)) + a_ids
        examples.append((ids, labels))
        total_asst_toks += len(a_ids)

    return examples, total_asst_toks


def build_bucketed_batches(
    examples: list[tuple[list[int], list[int]]],
    pad_id: int,
    *,
    bs_scale: float = 1.0,
    drop_last: bool = False,
    pad_to_fixed_bs: bool = True,
    seed: int = 3407,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    """Group examples into compiled buckets (128/256/512/1024), returning `(x, y, m, n_real_seqs)`.

    When `pad_to_fixed_bs=True` and `drop_last=False`, padded tail dummy rows receive
    `m[row_i, 0] = 1` with `y[row_i] = -100` so SDPA never receives an all-zero mask (`NaN`)
    while contributing exact `0.0` to loss and gradients!
    """
    import torch

    if not examples:
        return []

    rng = random.Random(seed)
    by_bucket: dict[int, list[tuple[list[int], list[int]]]] = {blen: [] for blen, _ in _BUCKETS}
    for ids, lbl in examples:
        seq_l = len(ids)
        placed = False
        for blen, _ in _BUCKETS:
            if blen >= seq_l:
                by_bucket[blen].append((ids, lbl))
                placed = True
                break
        if not placed:
            max_b = _BUCKETS[-1][0]
            by_bucket[max_b].append((ids[:max_b], lbl[:max_b]))

    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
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
            alloc_bs = bs if pad_to_fixed_bs else len(chunk)
            x = torch.full((alloc_bs, blen), pad_id, dtype=torch.long)
            y = torch.full((alloc_bs, blen), -100, dtype=torch.long)
            m = torch.zeros((alloc_bs, blen), dtype=torch.long)
            for row_i, (ids, lbl) in enumerate(chunk):
                ln = len(ids)
                x[row_i, :ln] = torch.tensor(ids, dtype=torch.long)
                y[row_i, :ln] = torch.tensor(lbl, dtype=torch.long)
                m[row_i, :ln] = 1
            # SDPA NaN guard for padded dummy rows when pad_to_fixed_bs=True
            for dummy_i in range(len(chunk), alloc_bs):
                m[dummy_i, 0] = 1
            batches.append((x, y, m, len(chunk)))

    rng.shuffle(batches)
    return batches


def _chunked_vocab_loss(
    active_h_chunk: torch.Tensor,
    lm_head_weight: torch.Tensor,
    active_y_chunk: torch.Tensor,
    tok_w_chunk: torch.Tensor,
    loss_type: LossType,
) -> torch.Tensor:
    """Single checkpointable lm_head chunk so [chunk, 248320] FP32 logits are freed immediately."""
    import torch
    import torch.nn.functional as F

    logits = F.linear(active_h_chunk, lm_head_weight).float()
    nll = F.cross_entropy(logits, active_y_chunk, reduction="none").clamp(max=100.0)
    if loss_type == "dft":
        prob = torch.exp(-nll).detach()
        per_tok = prob * nll
    elif loss_type == "dft_smooth":
        prob = torch.exp(-nll).detach()
        per_tok = (0.15 + 0.85 * prob) * nll
    elif loss_type == "ce":
        per_tok = nll
    else:
        raise ValueError(f"Unknown loss_type={loss_type!r}; choose 'ce', 'dft', or 'dft_smooth'")
    return (per_tok * tok_w_chunk).sum()


def compute_sample_balanced_sft_loss(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_type: LossType = "ce",
    sample_balanced: bool = True,
    chunk_tokens: int = 2048,
) -> torch.Tensor:
    """Memory-checkpointed chunked CE / ICLR-2026 DFT loss with exact sample-level averaging.

    Only projects active supervised assistant tokens (~10-25% of batch) and checkpoints each
    2048-token chunk so FP32 `[2048, 248320]` logits never accumulate across chunks in VRAM!
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if loss_type not in ("ce", "dft", "dft_smooth"):
        raise ValueError(f"Unknown loss_type={loss_type!r}; choose 'ce', 'dft', or 'dft_smooth'")

    shift_h = hidden[:, :-1, :]
    shift_y = labels[:, 1:]

    valid_mask = shift_y != -100
    seq_counts = valid_mask.sum(dim=1)
    n_valid_seqs = int((seq_counts > 0).sum().item())
    if n_valid_seqs == 0:
        return hidden.float().sum() * 0.0

    row_idx, col_idx = torch.nonzero(valid_mask, as_tuple=True)
    active_h = shift_h[row_idx, col_idx]
    active_y = shift_y[row_idx, col_idx]

    if sample_balanced:
        tok_weights = 1.0 / (seq_counts[row_idx].to(torch.float32) * float(n_valid_seqs))
    else:
        tok_weights = torch.full(
            (active_y.numel(),),
            1.0 / max(1, active_y.numel()),
            device=hidden.device,
            dtype=torch.float32,
        )

    total_loss = hidden.new_zeros((), dtype=torch.float32)
    n_act = active_y.numel()
    use_ckpt = torch.is_grad_enabled() and (active_h.requires_grad or lm_head_weight.requires_grad)

    for start in range(0, n_act, chunk_tokens):
        end = min(start + chunk_tokens, n_act)
        h_c = active_h[start:end]
        y_c = active_y[start:end]
        w_c = tok_weights[start:end]
        if use_ckpt:
            c_loss = checkpoint(
                _chunked_vocab_loss,
                h_c,
                lm_head_weight,
                y_c,
                w_c,
                loss_type,
                use_reentrant=False,
            )
            assert isinstance(c_loss, torch.Tensor)
            total_loss = total_loss + c_loss
        else:
            total_loss = total_loss + _chunked_vocab_loss(h_c, lm_head_weight, y_c, w_c, loss_type)

    return total_loss


def attach_neftune_hook(model: Any, alpha: float) -> Any:
    """Attach ICLR 2024 NEFTune training-only uniform noise hook to embed_tokens."""
    import torch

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


def eval_sft_val_buckets(
    model: Any,
    val_buckets: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]],
) -> dict[str, float]:
    """Evaluate exact sample-balanced standard CE loss per bucket (`secular_mt`, `all`, etc.)."""
    import torch

    model.eval()
    metrics: dict[str, float] = {}
    all_loss = 0.0
    all_n = 0

    with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
        for bkt, batches in sorted(val_buckets.items()):
            bl = 0.0
            bn = 0
            for x, y, m, _n_real in batches:
                x_g = x.to("cuda", non_blocking=True)
                y_g = y.to("cuda", non_blocking=True)
                m_g = m.to("cuda", non_blocking=True)
                out = model.model(input_ids=x_g, attention_mask=m_g, use_cache=False)
                loss = compute_sample_balanced_sft_loss(
                    out[0], model.lm_head.weight, y_g, loss_type="ce", sample_balanced=True
                )
                n_valid = int(((y_g[:, 1:] != -100).sum(dim=1) > 0).sum().item())
                bl += float(loss.item()) * n_valid
                bn += n_valid
            metrics[bkt] = round(bl / max(1, bn), 4)
            all_loss += bl
            all_n += bn

    metrics["all"] = round(all_loss / max(1, all_n), 4)
    model.train()
    torch.cuda.empty_cache()
    return metrics


def _repeat_batches_for_epochs(
    examples: list[tuple[list[int], list[int]]],
    pad_id: int,
    *,
    epochs: float,
    bs_scale: float,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
    """Build exact fractional/multi-epoch bucketed batches (supports any `epochs > 0`)."""
    if not examples or epochs <= 0:
        return []
    first = build_bucketed_batches(
        examples, pad_id, bs_scale=bs_scale, drop_last=False, pad_to_fixed_bs=True, seed=seed
    )
    target = max(1, round(len(first) * epochs))
    out = list(first)
    rep = 1
    while len(out) < target:
        out.extend(
            build_bucketed_batches(
                examples,
                pad_id,
                bs_scale=bs_scale,
                drop_last=False,
                pad_to_fixed_bs=True,
                seed=seed + rep,
            )
        )
        rep += 1
    return out[:target]


def main() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    parser = argparse.ArgumentParser(
        description="Frontier Blackwell Stage-2 SFT v3 (Zero-Bleed + FP32 Master + DFT/CE)"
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
    parser.add_argument("--polish-lr-ratio", type=float, default=0.20)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--replay-token-ratio", type=float, default=0.10)
    parser.add_argument("--loss-type", choices=["dft", "dft_smooth", "ce"], default="ce")
    parser.add_argument(
        "--no-sample-balanced", dest="sample_balanced", action="store_false", default=True
    )
    parser.add_argument("--neftune-alpha", type=float, default=5.0)
    parser.add_argument("--precision", choices=["mxfp8", "fp8", "bf16"], default="mxfp8")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false", default=True)
    parser.add_argument(
        "--no-fp32-master", dest="fp32_master_weights", action="store_false", default=True
    )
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
        f"opt={args.optimizer} | prec={args.precision} | fp32_master={args.fp32_master_weights}",
        flush=True,
    )
    max_seq_len = min(args.max_seq_length, _BUCKETS[-1][0])
    if max_seq_len != args.max_seq_length:
        print(
            f"[frontier_sft_v3] Capping max_seq_length {args.max_seq_length} -> {max_seq_len} "
            "to match compiled bucket ceiling (prevents silent EOS truncation).",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.stage1_model)
    pad_id_raw = tokenizer.pad_token_id
    if pad_id_raw is None:
        pad_id_raw = tokenizer.eos_token_id
    pad_id = int(pad_id_raw) if pad_id_raw is not None else 0

    train_msgs: list[list[dict[str, str]]] = pl.read_parquet(str(args.train_parquet))[
        "messages"
    ].to_list()
    nah_examples, nah_asst_toks = tokenize_sft_examples(
        train_msgs, tokenizer, max_seq_len=max_seq_len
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
        rep_examples, rep_toks = tokenize_sft_examples(rep_msgs, tokenizer, max_seq_len=max_seq_len)
        all_examples = nah_examples + rep_examples
        print(
            f"[frontier_sft_v3] Combined SFT: {len(all_examples):,} turns | "
            f"replay={100 * rep_toks / max(1, nah_asst_toks + rep_toks):.1f}% of asst tokens!",
            flush=True,
        )
    else:
        all_examples = nah_examples

    # Build per-bucket held-out validation sets (`secular_mt` is our primary selection key!)
    vdf = pl.read_parquet(str(args.val_parquet))
    val_by_bkt_msgs: dict[str, list[list[dict[str, str]]]] = {}
    for row in vdf.iter_rows(named=True):
        bkt = str(row.get("bucket") or row.get("task") or "secular_mt")
        val_by_bkt_msgs.setdefault(bkt, []).append(row["messages"])
    val_buckets: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {}
    for bkt, msgs_list in sorted(val_by_bkt_msgs.items()):
        vex, _ = tokenize_sft_examples(msgs_list, tokenizer, max_seq_len=max_seq_len)
        if vex:
            # Eager eval uses exact chunk sizes (no dummy rows needed!)
            val_buckets[bkt] = build_bucketed_batches(
                vex,
                pad_id,
                bs_scale=args.bs_scale,
                drop_last=False,
                pad_to_fixed_bs=False,
                seed=args.seed,
            )
    sel_key = "secular_mt" if "secular_mt" in val_buckets else "all"

    # Build Phase-2A batches + optional Phase-2B gold living-variant polish batches
    main_batches = _repeat_batches_for_epochs(
        all_examples, pad_id, epochs=args.epochs, bs_scale=args.bs_scale, seed=args.seed
    )

    polish_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    if args.polish_parquet is not None and args.polish_parquet.exists() and args.polish_epochs > 0:
        p_msgs = pl.read_parquet(str(args.polish_parquet))["messages"].to_list()
        p_ex, _ = tokenize_sft_examples(p_msgs, tokenizer, max_seq_len=max_seq_len)
        polish_batches = _repeat_batches_for_epochs(
            p_ex, pad_id, epochs=args.polish_epochs, bs_scale=args.bs_scale, seed=args.seed + 7
        )
        # Align Phase-2A to an exact grad_accum boundary so Phase-2A and Phase-2B never mix!
        trimmed = (len(main_batches) // args.grad_accum) * args.grad_accum
        if trimmed > 0:
            main_batches = main_batches[:trimmed]
        print(
            f"[frontier_sft_v3] Phase-2B Gold Polish: {len(polish_batches):,} microbatches "
            f"({args.polish_epochs:.2f} ep)",
            flush=True,
        )

    all_microbatches = main_batches + polish_batches
    if len(all_microbatches) < args.grad_accum:
        raise ValueError(
            f"Too few microbatches ({len(all_microbatches)}) for grad_accum={args.grad_accum}"
        )
    natural_steps = len(all_microbatches) // args.grad_accum
    total_steps = min(natural_steps, args.max_steps) if args.max_steps > 0 else natural_steps
    polish_start_step = len(main_batches) // args.grad_accum
    polish_steps = max(0, total_steps - polish_start_step) if polish_batches else 0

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
        use_liger_ce=False,
    )
    neft_handle = attach_neftune_hook(model, args.neftune_alpha)
    print(f"[frontier_sft_v3] Kernels wired: {json.dumps(kernel_info)}", flush=True)

    opt_wrap, opt_counts = build_frontier_optimizers(
        model,
        optimizer=args.optimizer,
        lr=args.lr,
        adam_lr=args.adam_lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
        fp32_master_weights=args.fp32_master_weights,
    )
    print(f"[frontier_sft_v3] Optimizers: {json.dumps(opt_counts)}", flush=True)

    pre_val = eval_sft_val_buckets(model, val_buckets)
    best_val = pre_val[sel_key]
    print(
        f"[frontier_sft_v3] Pre-SFT val={json.dumps(pre_val)} (selecting on {sel_key}) | "
        f"total_steps={total_steps:,} (polish_start={polish_start_step:,})",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_hist: list[dict[str, Any]] = [{"step": 0, **pre_val}]
    t_win = time.perf_counter()
    toks_win = 0
    loss_win = 0.0
    steps_win = 0
    steps_time_win = 0

    for step in range(1, total_steps + 1):
        # Two-stage cosine: Phase-2A decays 1.0 -> polish_lr_ratio (0.20);
        # Phase-2B decays polish_lr_ratio (0.20) -> 0.02 so gold polish has healthy LR budget!
        if polish_steps > 0 and step > polish_start_step:
            prog = min(1.0, (step - 1 - polish_start_step) / max(1, polish_steps))
            p_min = min(0.02, args.polish_lr_ratio)
            mult = p_min + (args.polish_lr_ratio - p_min) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            p2a_total = polish_start_step if polish_steps > 0 else total_steps
            p2a_min = args.polish_lr_ratio if polish_steps > 0 else 0.05
            mult = lr_schedule_multiplier(
                step - 1, max(1, p2a_total), schedule="cosine", warmup_frac=0.05, min_ratio=p2a_min
            )
        opt_wrap.set_lr_multiplier(mult)
        opt_wrap.zero_grad()

        # Exact unit-weighted gradient accumulation across variable-BS buckets:
        # valid sequences when sample_balanced=True, active supervised tokens when False!
        step_mbs = [
            all_microbatches[(step - 1) * args.grad_accum + g] for g in range(args.grad_accum)
        ]
        if args.sample_balanced:
            mb_units = [
                int(((mb[1][:, 1:] != -100).sum(dim=1) > 0).sum().item()) for mb in step_mbs
            ]
        else:
            mb_units = [int((mb[1][:, 1:] != -100).sum().item()) for mb in step_mbs]
        tot_step_units = max(1, sum(mb_units))

        step_loss = 0.0
        for (x, y, m, n_real), unit in zip(step_mbs, mb_units, strict=True):
            if unit <= 0:
                continue
            toks_win += int(m[:n_real].sum().item())
            mb_weight = float(unit) / float(tot_step_units)
            x_g = x.to("cuda", non_blocking=True)
            y_g = y.to("cuda", non_blocking=True)
            m_g = m.to("cuda", non_blocking=True)
            out = model.model(input_ids=x_g, attention_mask=m_g, use_cache=False)
            loss = (
                compute_sample_balanced_sft_loss(
                    out[0],
                    model.lm_head.weight,
                    y_g,
                    loss_type=args.loss_type,
                    sample_balanced=args.sample_balanced,
                )
                * mb_weight
            )
            loss.backward()
            step_loss += float(loss.item())

        gn = opt_wrap.step(max_grad_norm=1.0)

        loss_win += step_loss
        steps_win += 1
        steps_time_win += 1

        if step == 5:
            torch.cuda.synchronize()
            t_win = time.perf_counter()
            toks_win = 0
            steps_time_win = 0

        if step % args.log_steps == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_win)
            tok_s = toks_win / dt if toks_win > 0 else 0.0
            avg_l = loss_win / max(1, steps_win)
            phase = "POLISH" if (polish_steps > 0 and step > polish_start_step) else "MAIN"
            eta_m = ((total_steps - step) * (dt / max(1, steps_time_win))) / 60.0
            print(
                f"step {step:4d}/{total_steps} [{phase}] | loss={avg_l:.4f} | gn={gn:.2f} | "
                f"lr={args.lr * mult:.2e} | {tok_s:6,.0f} real tok/s | ETA={eta_m:.1f}m",
                flush=True,
            )
            t_win = now
            toks_win = 0
            loss_win = 0.0
            steps_win = 0
            steps_time_win = 0

        did_pause = False
        # Save Phase-2A end checkpoint before Phase-2B polish starts (for clean A/B comparison!)
        if polish_steps > 0 and step == polish_start_step and step < total_steps:
            s2a_dir = args.output_dir / "stage2a_end"
            if neft_handle is not None:
                neft_handle.remove()
            save_clean_bf16_checkpoint(model, tokenizer, s2a_dir)
            neft_handle = attach_neftune_hook(model, args.neftune_alpha)
            print(f"[frontier_sft_v3] Saved Phase-2A end checkpoint -> {s2a_dir}", flush=True)
            did_pause = True

        if (
            step % args.eval_steps == 0
            or step == total_steps
            or (polish_steps > 0 and step == polish_start_step)
        ):
            vm = eval_sft_val_buckets(model, val_buckets)
            sel_v = vm[sel_key]
            val_hist.append({"step": step, **vm})
            print(
                f"[frontier_sft_v3] VAL step {step}: val_sft={sel_v:.4f} "
                f"(best={best_val:.4f}) | buckets={json.dumps(vm)}",
                flush=True,
            )
            if sel_v < best_val:
                best_val = sel_v
                if neft_handle is not None:
                    neft_handle.remove()
                save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)
                neft_handle = attach_neftune_hook(model, args.neftune_alpha)
                print(
                    f"[frontier_sft_v3] New best ({sel_key}={best_val:.4f}) saved "
                    f"-> {args.output_dir}",
                    flush=True,
                )
            did_pause = True

        if did_pause:
            torch.cuda.synchronize()
            t_win = time.perf_counter()
            toks_win = 0
            steps_time_win = 0

    if neft_handle is not None:
        neft_handle.remove()

    # Always also save final post-polish weights so we can A/B test best vs polish_final on dev!
    if polish_steps > 0:
        polish_dir = args.output_dir / "polish_final"
        save_clean_bf16_checkpoint(model, tokenizer, polish_dir)
        print(f"[frontier_sft_v3] Saved final post-polish weights -> {polish_dir}", flush=True)

    if not (args.output_dir / "config.json").exists():
        save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)

    summary = {
        "stage": "frontier_sft_v3",
        "stage1_model": args.stage1_model,
        "loss_type": args.loss_type,
        "sample_balanced": args.sample_balanced,
        "fp32_master_weights": args.fp32_master_weights,
        "neftune_alpha": args.neftune_alpha,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "adam_lr": args.adam_lr,
        "embed_lr": args.embed_lr,
        "total_steps": total_steps,
        "polish_start_step": polish_start_step,
        "selection_metric": sel_key,
        "pre_val": pre_val,
        "best_val_secular_mt": best_val,
        "val_history": val_hist,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.output_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[frontier_sft_v3] DONE in {summary['elapsed_min']} min! best({sel_key})={best_val:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
