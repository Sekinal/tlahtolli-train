"""Pure On-Policy High-Rank rsLoRA GSPO RL (`G=16`) for `Qwen3.5-4B` on 1× A100/H100 (80 GB).

Architecture:
  - Loads `Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview` (`Qwen3_5` conditional-gen
    or `AutoModelForCausalLM`) in BF16 (~8.5 GB) and wraps every dense language-model linear layer
    (`q/k/v/o/in_proj*/out_proj/gate/up/down_proj`) with high-rank `LinearRsLoRA` (`r=64, a=128`,
    ~220M trainable params) + FP32 master weights.
  - Exact zero-memory `π_ref` via `disable_linear_rslora(model)` (zero extra 8.5 GB copy!).
  - Pure on-policy `B_prompts × G=16` batched parallel rollout generation under `inference_mode()`
    with `use_cache=True` and multi-EOS stop IDs (`clip_frac = 0.0%` — zero off-policy waste!).
  - Reuses our exact 4-signal verifiable translation reward (`chrF++ + INALI/ChrF + anti-copy
    & -t/-tl dialect purity + anti-repetition format`), DAPO dynamic filtering, Dr.GRPO unbiased
    advantages, chunked 248k-vocab log-softmax, and Schulman k3 KL penalty.
  - Evaluates full zero-leakage `dev` (`14` splits / `2,100` sentences) periodically and exports
    the best merged vanilla HuggingFace checkpoint automatically!
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    lr_schedule_multiplier,
    patch_qwen35_frontier_kernels,
)
from tlahtolli_train.eval_chrf import evaluate_suite
from tlahtolli_train.qwen4_engine import get_rslora_classes
from tlahtolli_train.qwen4_gspo import (
    RLPromptItem,
    build_zero_leakage_rl_pool,
    compute_dr_grpo_advantages,
    compute_gspo_sequence_loss,
    compute_translation_reward,
)

LINEAR_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _set_submodule(root: Any, dotted_name: str, new_module: Any) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _set_use_cache(model: Any, enabled: bool) -> None:
    model.config.use_cache = enabled
    if hasattr(model.config, "get_text_config"):
        text_cfg = model.config.get_text_config()
        if hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = enabled


def load_qwen35_4b(
    model_name: str,
    *,
    device: str = "cuda:0",
    grad_ckpt: bool = True,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
    model = model.to(device)
    try:
        kinfo = patch_qwen35_frontier_kernels(
            model,
            precision="bf16",
            use_compile=False,
            use_fla_conv=True,
            use_fla_norm=True,
            use_liger_ce=False,
        )
        print(f"[4b-gspo] Patched FLA Triton kernels: {kinfo}", flush=True)
    except Exception as exc:
        print(f"[4b-gspo] FLA kernel patch skipped ({exc}); using SDPA fallback.", flush=True)

    _set_use_cache(model, False)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tokenizer


def apply_4b_rslora(model: Any, *, r: int = 64, alpha: float = 128.0) -> dict[str, int]:
    import torch.nn as nn

    LinearRsLoRA, _ = get_rslora_classes()
    for p in model.parameters():
        p.requires_grad_(False)

    to_wrap: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if "visual" in name or "vision" in name or "lm_head" in name:
            continue
        if isinstance(mod, nn.Linear) and any(name.endswith(f".{t}") for t in LINEAR_TARGETS):
            to_wrap.append((name, mod))

    for name, lin in to_wrap:
        _set_submodule(model, name, LinearRsLoRA(lin, r=r, alpha=alpha, dropout=0.0))

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return {
        "wrapped_linears": len(to_wrap),
        "trainable_params": int(n_train),
        "total_params": int(n_total),
    }


def merge_4b_rslora(model: Any) -> int:
    targets = [
        (name, mod)
        for name, mod in model.named_modules()
        if getattr(mod, "_tlahtolli_rslora_kind", "") == "linear"
    ]
    for name, mod in targets:
        _set_submodule(model, name, mod.merge_to_base())
    return len(targets)


@contextlib.contextmanager
def disable_4b_rslora(model: Any) -> Generator[None]:
    wrapped = [
        mod
        for mod in model.modules()
        if getattr(mod, "_tlahtolli_rslora_kind", "") == "linear"
    ]
    prev = [bool(getattr(m, "adapter_enabled", True)) for m in wrapped]
    try:
        for m in wrapped:
            m.adapter_enabled = False
        yield
    finally:
        for m, st in zip(wrapped, prev, strict=True):
            m.adapter_enabled = st


def _save_adapter_state(model: Any, out_dir: Path, meta: dict[str, Any]) -> None:
    import torch
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            tensors[name] = p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    save_file(tensors, str(out_dir / "adapter_4b.safetensors"))
    (out_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _export_merged_copy(model: Any, tokenizer: Any, base_model_path: str, out_dir: Path) -> None:
    """Export standalone merged HF weights without mutating the live training model!"""
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    # Load fresh base on CPU (~2s), merge rsLoRA deltas in FP32 without mutating live model, save!
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        base = AutoModelForImageTextToText.from_pretrained(
            base_model_path, dtype=torch.bfloat16, trust_remote_code=True
        )
    except Exception:
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path, dtype=torch.bfloat16, trust_remote_code=True
        )
    base_sd = dict(base.named_parameters())
    with torch.no_grad():
        for name, mod in model.named_modules():
            if getattr(mod, "_tlahtolli_rslora_kind", "") == "linear":
                w_key = f"{name}.weight"
                if w_key in base_sd:
                    delta = (
                        mod.lora_B.detach().cpu().float() @ mod.lora_A.detach().cpu().float()
                    ) * float(mod.scaling)
                    base_sd[w_key].data.copy_(
                        (base_sd[w_key].data.float() + delta).to(base_sd[w_key].dtype)
                    )
    _set_use_cache(base, True)
    base.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    del base, base_sd


def _get_text_backbone_and_head(model: Any) -> tuple[Any, Any]:
    lm_head = getattr(model, "lm_head", None)
    inner = getattr(model, "model", model)
    backbone = getattr(inner, "language_model", inner)
    if lm_head is None:
        msg = "Cannot find `lm_head` on model!"
        raise RuntimeError(msg)
    return backbone, lm_head


def compute_4b_chunked_token_logprobs(
    model: Any,
    input_ids: Any,
    *,
    token_mask: Any = None,
    chunk_tokens: int = 1024,
    need_grad: bool = True,
) -> Any:
    """Compute exact per-token log-probabilities `(B, T-1)`, projecting ONLY active tokens."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    backbone, lm_head = _get_text_backbone_and_head(model)
    out = backbone(
        input_ids=input_ids,
        attention_mask=None,
        use_cache=False,
        return_dict=True,
    )
    hidden = out.last_hidden_state[:, :-1, :].contiguous()
    targets = input_ids[:, 1:].contiguous()
    bsz, seq_m1, hdim = hidden.shape
    flat_h = hidden.reshape(-1, hdim)
    flat_t = targets.reshape(-1)
    w = lm_head.weight
    b = lm_head.bias

    def _chunk_lp(hc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hc, w, b).float()
        return F.log_softmax(logits, dim=-1).gather(-1, tc.unsqueeze(-1)).squeeze(-1)

    if token_mask is not None:
        flat_mask = token_mask.reshape(-1) > 0.5
        active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return torch.zeros((bsz, seq_m1), dtype=torch.float32, device=input_ids.device)
        sel_h = flat_h.index_select(0, active_idx)
        sel_t = flat_t.index_select(0, active_idx)
    else:
        active_idx = None
        sel_h = flat_h
        sel_t = flat_t

    n_tok = int(sel_t.shape[0])
    chunks: list[torch.Tensor] = []
    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        hc, tc = sel_h[s:e], sel_t[s:e]
        if need_grad and hc.requires_grad:
            lp = checkpoint(_chunk_lp, hc, tc, use_reentrant=False)
        else:
            lp = _chunk_lp(hc, tc)
        chunks.append(lp)
    active_lp = torch.cat(chunks, dim=0)

    if active_idx is None:
        return active_lp.reshape(bsz, seq_m1)
    full_lp = torch.zeros(bsz * seq_m1, dtype=active_lp.dtype, device=active_lp.device)
    full_lp = full_lp.scatter(0, active_idx, active_lp)
    return full_lp.reshape(bsz, seq_m1)


def _render_4b_prompt_ids(tokenizer: Any, prompt_text: str) -> list[int]:
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=False,
        )
    ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    return [int(x) for x in ids]


def _rebalance_to_nah(
    pool: list[RLPromptItem], *, to_nah_ratio: float, seed: int
) -> list[RLPromptItem]:
    rng = random.Random(seed)
    to_nah = [p for p in pool if p.tgt_lang == "nah"]
    from_nah = [p for p in pool if p.tgt_lang != "nah"]
    rng.shuffle(to_nah)
    rng.shuffle(from_nah)
    if not to_nah or not from_nah:
        return pool
    # Interleave deterministically so every mini-batch has ~to_nah_ratio of ->NAH prompts!
    out: list[RLPromptItem] = []
    i_to = 0
    i_fr = 0
    total = len(pool)
    for k in range(total):
        want_to = (k % 10) < round(to_nah_ratio * 10)
        if want_to:
            out.append(to_nah[i_to % len(to_nah)])
            i_to += 1
        else:
            out.append(from_nah[i_fr % len(from_nah)])
            i_fr += 1
    return out


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Pure On-Policy G=16 GSPO RL for Qwen3.5-4B.")
    parser.add_argument(
        "--model",
        type=str,
        default="Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview",
    )
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, default=None)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=160)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--microbatch-seqs", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--pool-cache", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--r", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--beta-kl", type=float, default=0.008)
    parser.add_argument("--min-reward-std", type=float, default=0.01)
    parser.add_argument("--to-nah-ratio", type=float, default=0.60)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "gspo_4b_metrics.jsonl"

    t0 = time.time()
    if args.pool_cache is not None and args.pool_cache.exists():
        raw_pool = json.loads(args.pool_cache.read_text(encoding="utf-8"))
        pool = [RLPromptItem(**item) for item in raw_pool]
    else:
        pool = build_zero_leakage_rl_pool(
            args.sft_parquet,
            args.extra_sft_parquet,
            args.benchmarks,
            max_prompts=36000,
            seed=args.seed,
        )
        pool = _rebalance_to_nah(pool, to_nah_ratio=args.to_nah_ratio, seed=args.seed)
        if args.pool_cache is not None:
            args.pool_cache.parent.mkdir(parents=True, exist_ok=True)
            args.pool_cache.write_text(
                json.dumps(
                    [
                        {
                            "prompt_text": p.prompt_text,
                            "src_text": p.src_text,
                            "reference": p.reference,
                            "src_lang": p.src_lang,
                            "tgt_lang": p.tgt_lang,
                            "variant": p.variant,
                            "source_name": p.source_name,
                        }
                        for p in pool
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    print(
        f"[4b-gspo] Curated {len(pool):,} zero-leakage prompts (to_nah={args.to_nah_ratio:.0%}).",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(
        args.model, device="cuda:0", grad_ckpt=not args.no_grad_ckpt
    )
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(f"[4b-gspo] Loaded {args.model} | rsLoRA={stats} in {time.time() - t0:.1f}s", flush=True)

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

        # 1. Batched left-padded parallel rollouts (B_prompts * G sequences in 1 GPU call!)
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

        # Repeat each prompt G times -> (bsz * g, max_p)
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

        # Decode & score every rollout with our 4-signal verifiable reward
        comp_id_lists: list[list[int]] = []
        reward_dicts: list[dict[str, float]] = []
        eos_set = set(eos_ids)
        for idx in range(bsz * g):
            raw_toks = [int(t) for t in comp_block[idx].tolist()]
            trimmed: list[int] = []
            for tok_id in raw_toks:
                trimmed.append(tok_id)
                if tok_id in eos_set:
                    break
            while trimmed and trimmed[-1] == pad_id:
                trimmed.pop()
            comp_id_lists.append(trimmed)
            txt = tokenizer.decode(trimmed, skip_special_tokens=True)
            it = batch_items[idx // g]
            reward_dicts.append(
                compute_translation_reward(
                    txt,
                    src_text=it.src_text,
                    reference=it.reference,
                    src_lang=it.src_lang,
                    tgt_lang=it.tgt_lang,
                    variant=it.variant,
                )
            )

        rewards = [d["total"] for d in reward_dicts]
        mean_r = sum(rewards) / float(len(rewards))
        mean_chrf = sum(d["chrfpp"] for d in reward_dicts) / float(len(reward_dicts))
        mean_pur = sum(d["purity"] for d in reward_dicts) / float(len(reward_dicts))
        mean_fmt = sum(d["format"] for d in reward_dicts) / float(len(reward_dicts))

        advantages, keep_mask = compute_dr_grpo_advantages(
            rewards, g, min_reward_std=args.min_reward_std
        )
        kept: list[tuple[list[int], int, float]] = []
        for idx, ok in enumerate(keep_mask):
            if not ok or not comp_id_lists[idx]:
                continue
            pids = prompt_id_lists[idx // g]
            full = (pids + comp_id_lists[idx])[:512]
            if len(full) > len(pids):
                kept.append((full, len(pids), advantages[idx]))
        kept_frac = len(kept) / float(bsz * g)
        if not kept:
            continue

        # Sort kept sequences by length for tight right-padded microbatches
        kept.sort(key=lambda x: len(x[0]))

        # 2. Pure on-policy GSPO backward (`old_logp = cur_logp.detach()`, 0% clip waste!)
        model.train()
        _set_use_cache(model, False)
        lr_mult = lr_schedule_multiplier(
            step - 1, args.total_steps, schedule="cosine", warmup_frac=0.05, min_ratio=0.1
        )
        opt.set_lr_multiplier(lr_mult)
        opt.zero_grad()

        n_kept = len(kept)
        kl_acc = 0.0
        for ms in range(0, n_kept, args.microbatch_seqs):
            me = min(ms + args.microbatch_seqs, n_kept)
            chunk = kept[ms:me]
            w = float(len(chunk)) / float(n_kept)
            max_l = max(len(c[0]) for c in chunk)

            mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
            mb_adv = torch.tensor([c[2] for c in chunk], dtype=torch.float32, device="cuda")
            for i, (seq, plen, _) in enumerate(chunk):
                mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mb_mask[i, plen - 1 : len(seq) - 1] = 1.0

            mb_ids_g = mb_ids.to("cuda", non_blocking=True)
            mb_mask_g = mb_mask.to("cuda", non_blocking=True)

            with torch.no_grad(), disable_4b_rslora(model):
                ref_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                )

            cur_lp = compute_4b_chunked_token_logprobs(
                model, mb_ids_g, token_mask=mb_mask_g, need_grad=True
            )
            loss, st = compute_gspo_sequence_loss(
                cur_lp,
                cur_lp.detach(),
                ref_lp,
                mb_mask_g,
                mb_adv,
                eps_low=0.05,
                eps_high=0.10,
                beta_kl=args.beta_kl,
            )
            (loss * w).backward()
            kl_acc += st["kl_mean"] * w

        gnorm = opt.step(max_grad_norm=1.0)
        dt = time.time() - st0
        rec = {
            "step": step,
            "reward": round(mean_r, 4),
            "chrfpp": round(mean_chrf, 4),
            "purity": round(mean_pur, 4),
            "format": round(mean_fmt, 4),
            "kept_frac": round(kept_frac, 3),
            "kl": round(kl_acc, 4),
            "gnorm": round(float(gnorm), 3),
            "lr": round(args.lr * lr_mult, 8),
            "gen_s": round(t_gen, 1),
            "step_s": round(dt, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == 1 or step == args.total_steps:
            print(
                f"[4b-gspo] step {step:3d}/{args.total_steps} | R={mean_r:.4f} "
                f"chrF={mean_chrf:.3f} pur={mean_pur:.3f} fmt={mean_fmt:.3f} "
                f"kept={kept_frac:.0%} kl={kl_acc:.4f} gn={gnorm:.3f} "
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
            dev_summary["model"] = f"{args.model}@step{step}"
            dev_summary["split"] = "dev"
            dev_summary["max_samples"] = args.dev_samples
            (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                json.dumps(dev_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            cur_all = float(dev_summary["mean_chrfpp_all"])
            am = dev_summary["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
            print(
                f"[4b-gspo] FULL DEV step {step}: ALL={cur_all} | "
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
                    f"[4b-gspo] NEW BEST 4B DEV ({cur_all}) -> {best_merged}",
                    flush=True,
                )

    print(
        f"[4b-gspo] ALL DONE in {(time.time() - t0) / 60.0:.2f} min | best_dev={best_dev_all}",
        flush=True,
    )


if __name__ == "__main__":
    main()
