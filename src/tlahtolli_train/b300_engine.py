"""Frontier Blackwell (B200 / B300) kernel, precision, and optimizer engine for Qwen3.5.

Verified on NVIDIA B300 / B200 (PyTorch 2.12+cu130, Triton 3.9.0, TorchAO 0.18.0, FLA 0.6.1):
  - FLA 0.6.1 Triton 3.9 GDN2 + Triton causal_conv1d + fused rms_norm_gated (24 GDN layers)
  - TorchAO MXFP8 (tcgen05 1x32) w/ high-precision bf16/fp32 islands
  - Per-layer torch.compile + LigerFusedLinearCrossEntropyLoss
  - Native PyTorch 2.12 torch.optim.Muon (2D hidden matrices) + fused AdamW
  - FP32 master weights (eliminates bf16 sub-ULP underflow & dead weight decay during cooldown/SFT)
  - Tied-weight & fp32-buffer preserving HF safetensors export with use_cache=True
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from torch import nn

PrecisionMode = Literal["mxfp8", "fp8", "bf16"]
OptimizerMode = Literal["muon", "adamw"]
ScheduleMode = Literal["wsd", "cosine"]

QWEN35_TEXT_LINEAR_TARGETS: tuple[str, ...] = (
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


@dataclass(slots=True)
class FusedLossOutput:
    """Zero-allocation loss container for fused linear cross-entropy forward passes."""

    loss: Any


def freeze_visual_parameters(model: nn.Module) -> int:
    """Freeze vision encoder parameters so text CPT/SFT never perturbs visual weights."""
    frozen = 0
    for name, p in model.named_parameters():
        if "visual" in name and p.requires_grad:
            p.requires_grad = False
            frozen += p.numel()
    return frozen


def is_mxfp8_candidate(mod: nn.Module, fqn: str, n_layers: int) -> bool:
    """High-precision island filter (NVIDIA NVFP4 / DeepSeek-V3 recipe).

    Quantizes ONLY wide 2D hidden linear projections inside `language_model.layers[1:-1]`,
    keeping `visual`, `embed_tokens`, `lm_head`, first & last decoder layers, narrow GDN
    gate projections (`in_proj_a`, `in_proj_b`), norms, conv1d, and `A_log`/`dt_bias` in bf16/fp32.
    """
    from torch import nn

    if not isinstance(mod, nn.Linear):
        return False
    if "language_model.layers." not in fqn:
        return False
    parts = fqn.split(".")
    try:
        idx = int(parts[parts.index("layers") + 1])
    except (ValueError, IndexError):
        return False
    if idx == 0 or idx == n_layers - 1:
        return False
    if mod.bias is not None:
        return False
    if mod.in_features < 256 or mod.out_features < 256:
        return False
    return mod.in_features % 32 == 0 and mod.out_features % 32 == 0


def patch_qwen35_frontier_kernels(
    model: nn.Module,
    *,
    precision: PrecisionMode = "mxfp8",
    use_compile: bool = True,
    use_fla_conv: bool = True,
    use_fla_norm: bool = True,
    use_liger_ce: bool = True,
) -> dict[str, Any]:
    """Apply verified frontier Blackwell optimizations to Qwen3_5ForConditionalGeneration."""
    import torch
    import torch._dynamo

    info: dict[str, Any] = {
        "precision": precision,
        "use_compile": use_compile,
        "use_fla_conv": False,
        "use_fla_norm": False,
        "use_liger_ce": False,
        "quantized_linears": 0,
        "frozen_visual_params": freeze_visual_parameters(model),
    }

    if use_fla_conv:
        from fla.modules.causal_conv1d import causal_conv1d as fla_causal_conv1d
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

        def _fast_conv1d_fn(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            activation: str | None = None,
            **_kwargs: Any,
        ) -> torch.Tensor:
            out, _ = fla_causal_conv1d(
                x.transpose(1, 2).contiguous(),
                weight,
                bias,
                activation=activation,
                backend="triton",
            )
            return out.transpose(1, 2)

        mq.causal_conv1d_fn = _fast_conv1d_fn
        info["use_fla_conv"] = True

    layers = model.model.language_model.layers
    if use_fla_norm:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated as fla_rms_norm_gated

        norm_count = 0
        for layer in layers:
            if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "norm"):
                nm = layer.linear_attn.norm

                def _make_fast_norm(
                    mod: nn.Module,
                ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
                    def _fast_norm(hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                        return fla_rms_norm_gated(
                            hidden_states,
                            gate,
                            mod.weight,
                            None,
                            activation="swish",
                            eps=mod.variance_epsilon,
                        )

                    return _fast_norm

                nm.forward = _make_fast_norm(nm)
                norm_count += 1
        info["use_fla_norm"] = norm_count > 0
        info["patched_gdn_norms"] = norm_count

    n_layers = len(layers)
    q_count = 0

    def _quant_filter(mod: nn.Module, fqn: str) -> bool:
        nonlocal q_count
        ok = is_mxfp8_candidate(mod, fqn, n_layers)
        if ok:
            q_count += 1
        return ok

    if precision == "mxfp8":
        from torchao.prototype.moe_training.config import MXFP8TrainingOpConfig
        from torchao.quantization import quantize_

        quantize_(model, MXFP8TrainingOpConfig(), filter_fn=_quant_filter)
        info["quantized_linears"] = q_count
    elif precision == "fp8":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        convert_to_float8_training(
            model,
            config=Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=_quant_filter,
        )
        info["quantized_linears"] = q_count
    elif precision != "bf16":
        raise ValueError(f"Unsupported precision={precision!r}; choose 'mxfp8', 'fp8', or 'bf16'")

    if use_compile:
        # Accommodate up to 4 SFT length buckets x 2 mask regimes without hitting default limit=8
        torch._dynamo.config.cache_size_limit = 32
        for i, layer in enumerate(layers):
            layers[i] = torch.compile(layer, mode="default")

    if use_liger_ce:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
        orig_forward = model.forward

        def _fast_forward(
            input_ids: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> Any:
            if labels is None or not model.training:
                return orig_forward(
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            outputs = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                **kwargs,
            )
            hidden = outputs[0]
            shift_hidden = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
            shift_labels = labels[:, 1:].contiguous().view(-1)
            loss = flce(model.lm_head.weight, shift_hidden, shift_labels)
            return FusedLossOutput(loss=loss)

        model.forward = _fast_forward
        model._orig_unfused_forward = orig_forward
        info["use_liger_ce"] = True

    return info


class FP32MasterOptimizer:
    """Thin FP32 master-weight wrapper around Muon + AdamW for bf16/MXFP8 model parameters.

    Eliminates bf16 sub-ULP underflow (half-ULP ~1.2e-4 at |w|~0.03) and dead weight decay
    during low-LR SFT and WSD cooldown while keeping forward/backward in native bf16/MXFP8.
    """

    def __init__(
        self,
        optimizers: list[Any],
        base_lrs: list[tuple[Any, int, float]],
        master_pairs: list[tuple[nn.Parameter, nn.Parameter]],
    ) -> None:
        self.optimizers = optimizers
        self.base_lrs = base_lrs
        # List of (model_param_bf16_or_fp32, master_param_fp32); aliased if already fp32
        self.master_pairs = master_pairs

    def set_lr_multiplier(self, mult: float) -> None:
        for opt, grp_idx, base_lr in self.base_lrs:
            opt.param_groups[grp_idx]["lr"] = base_lr * mult

    def zero_grad(self) -> None:
        for model_p, master_p in self.master_pairs:
            model_p.grad = None
            master_p.grad = None

    def step(self, max_grad_norm: float = 1.0) -> float:
        """Copy bf16 grads -> fp32 masters, clip in fp32, step optimizers, sync back to model."""
        import torch

        active_masters: list[nn.Parameter] = []
        for model_p, master_p in self.master_pairs:
            if model_p.grad is None:
                master_p.grad = None
                continue
            if model_p is not master_p:
                master_p.grad = _unwrap_raw_payload(model_p.grad).to(dtype=torch.float32)
            active_masters.append(master_p)

        grad_norm = 0.0
        if active_masters:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(active_masters, max_grad_norm).item())
            if not math.isfinite(grad_norm):
                self.zero_grad()
                return grad_norm

        for opt in self.optimizers:
            opt.step()

        with torch.no_grad():
            for model_p, master_p in self.master_pairs:
                if model_p is not master_p:
                    raw_target = _unwrap_raw_payload(model_p, allow_dequantize=False)
                    raw_target.copy_(master_p.data.to(dtype=raw_target.dtype))
                model_p.grad = None
                master_p.grad = None

        return grad_norm


def _unwrap_raw_payload(tensor: torch.Tensor, *, allow_dequantize: bool = True) -> torch.Tensor:
    """Return the underlying plain tensor payload of a TorchAO training tensor subclass."""
    import torch

    t = tensor.detach()
    if type(t) is torch.Tensor:
        return t
    if hasattr(t, "_data") and isinstance(t._data, torch.Tensor):
        return t._data
    if hasattr(t, "elem") and isinstance(t.elem, torch.Tensor):
        return t.elem
    if hasattr(t, "tensor_impl") and isinstance(t.tensor_impl, torch.Tensor):
        return t.tensor_impl
    if hasattr(t, "__tensor_flatten__"):
        attr_names, _ = t.__tensor_flatten__()
        if len(attr_names) == 1:
            inner = getattr(t, attr_names[0])
            if isinstance(inner, torch.Tensor):
                return inner
    if allow_dequantize and hasattr(t, "dequantize"):
        return t.dequantize()
    # Direct torch.Tensor._make_subclass wrappers own real physical storage directly
    # (unlike multi-tensor _make_wrapper_subclass whose outer untyped_storage().size() == 0).
    if t.untyped_storage().size() > 0 or t.numel() == 0:
        return t.as_subclass(torch.Tensor)
    raise TypeError(f"Unsupported tensor subclass {type(t)} with shape {tuple(t.shape)}")


def build_frontier_optimizers(
    model: nn.Module,
    *,
    optimizer: OptimizerMode = "muon",
    lr: float = 1.5e-4,
    adam_lr: float = 4.0e-5,
    embed_lr: float = 2.0e-5,
    weight_decay: float = 0.01,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    fp32_master_weights: bool = True,
) -> tuple[FP32MasterOptimizer, dict[str, int]]:
    """Build Muon (2D hidden matrices) + fused AdamW (embed/1D/norms) with FP32 master weights."""
    import torch
    from torch import nn

    muon_params: list[nn.Parameter] = []
    adam_body_decay: list[nn.Parameter] = []
    adam_body_nodecay: list[nn.Parameter] = []
    adam_embed: list[nn.Parameter] = []
    master_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    seen_param_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_param_ids:
            continue
        seen_param_ids.add(id(p))

        if fp32_master_weights and p.dtype != torch.float32:
            raw = _unwrap_raw_payload(p)
            master_p = nn.Parameter(raw.to(dtype=torch.float32).clone().contiguous())
        else:
            master_p = p
        master_pairs.append((p, master_p))

        if "embed_tokens" in name or "lm_head" in name:
            adam_embed.append(master_p)
        elif (
            optimizer == "muon"
            and master_p.ndim == 2
            and "language_model.layers." in name
            and min(master_p.shape) >= 64
        ):
            muon_params.append(master_p)
        elif master_p.ndim >= 2 and "norm" not in name.lower():
            adam_body_decay.append(master_p)
        else:
            adam_body_nodecay.append(master_p)

    optimizers: list[Any] = []
    base_lrs: list[tuple[Any, int, float]] = []

    if optimizer == "muon" and muon_params:
        opt_muon = torch.optim.Muon(
            muon_params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=muon_momentum,
            nesterov=True,
            ns_steps=muon_ns_steps,
            adjust_lr_fn="match_rms_adamw",
        )
        optimizers.append(opt_muon)
        base_lrs.append((opt_muon, 0, lr))
        body_lr = adam_lr
    else:
        body_lr = lr

    adam_groups: list[dict[str, Any]] = []
    if adam_body_decay:
        adam_groups.append({"params": adam_body_decay, "lr": body_lr, "weight_decay": weight_decay})
    if adam_body_nodecay:
        adam_groups.append({"params": adam_body_nodecay, "lr": body_lr, "weight_decay": 0.0})
    if adam_embed:
        adam_groups.append({"params": adam_embed, "lr": embed_lr, "weight_decay": 0.0})

    if adam_groups:
        use_fused = any(p.is_cuda for grp in adam_groups for p in grp["params"])
        opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        optimizers.append(opt_adam)
        for idx, grp in enumerate(adam_groups):
            base_lrs.append((opt_adam, idx, float(grp["lr"])))

    counts = {
        "muon_tensors": len(muon_params),
        "muon_params": sum(p.numel() for p in muon_params),
        "adam_body_params": sum(p.numel() for p in adam_body_decay)
        + sum(p.numel() for p in adam_body_nodecay),
        "adam_embed_params": sum(p.numel() for p in adam_embed),
        "fp32_master_weights": int(fp32_master_weights),
    }
    return FP32MasterOptimizer(optimizers, base_lrs, master_pairs), counts


def compute_wsd_decay_start(
    total_steps: int,
    *,
    warmup_frac: float = 0.04,
    decay_frac: float = 0.15,
) -> int:
    """Single source of truth for WSD cooldown start step (0-indexed step boundary)."""
    total_steps = max(1, total_steps)
    warmup_steps = max(1, round(total_steps * warmup_frac))
    decay_steps = max(1, round(total_steps * decay_frac))
    return max(warmup_steps, total_steps - decay_steps)


def lr_schedule_multiplier(
    step: int,
    total_steps: int,
    *,
    schedule: ScheduleMode = "wsd",
    warmup_frac: float = 0.04,
    decay_frac: float = 0.15,
    min_ratio: float = 0.10,
) -> float:
    """Compute Warmup-Stable-Decay (WSD) or Cosine learning-rate multiplier in [min_ratio, 1.0]."""
    total_steps = max(1, total_steps)
    warmup_steps = max(1, round(total_steps * warmup_frac))
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    if schedule == "wsd":
        decay_start = compute_wsd_decay_start(
            total_steps, warmup_frac=warmup_frac, decay_frac=decay_frac
        )
        if step < decay_start:
            return 1.0
        prog = min(1.0, (step - decay_start) / max(1, total_steps - decay_start))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    if schedule == "cosine":
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    raise ValueError(f"Unknown schedule={schedule!r}; choose 'wsd' or 'cosine'")


def _unwrap_to_plain_cpu(tensor: torch.Tensor) -> torch.Tensor:
    """Unwrap any TorchAO tensor subclass to plain CPU tensor, preserving fp32 & non-float."""
    import torch

    t = _unwrap_raw_payload(tensor)
    if type(t) is not torch.Tensor:
        raise TypeError(f"Failed to unwrap tensor subclass {type(t)} shape={tuple(t.shape)}")
    if not t.is_floating_point():
        return t.to(device="cpu").contiguous()
    # Preserve fp32 (e.g. GDN A_log) and bf16; cast exotic/fp8 dtypes to bf16
    out_dtype = t.dtype if t.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
    out = t.to(dtype=out_dtype, device="cpu").contiguous()
    if not torch.isfinite(out).all():
        raise ValueError(f"Non-finite values detected while saving tensor shape={tuple(out.shape)}")
    return out


def save_clean_bf16_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    out_dir: Path | str,
) -> Path:
    """Save a standard HF bf16 safetensors checkpoint preserving tied weights, fp32, & use_cache."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_sd = model.state_dict()
    clean_sd: dict[str, Any] = {}
    seen_storage: dict[tuple[Any, ...], Any] = {}

    for k, v in raw_sd.items():
        clean_k = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        raw_base = _unwrap_raw_payload(v)
        sig = (
            raw_base.untyped_storage().data_ptr(),
            raw_base.storage_offset(),
            tuple(raw_base.shape),
            tuple(raw_base.stride()),
            raw_base.dtype,
        )
        if sig not in seen_storage:
            seen_storage[sig] = _unwrap_to_plain_cpu(v)
        clean_sd[clean_k] = seen_storage[sig]

    # Restore use_cache=True in exported config.json so inference/eval runs cached!
    orig_use_cache = getattr(model.config, "use_cache", None)
    text_cfg = (
        model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    )
    orig_text_use_cache = getattr(text_cfg, "use_cache", None)
    try:
        model.config.use_cache = True
        if hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = True
        model.save_pretrained(
            str(out_path),
            state_dict=clean_sd,
            safe_serialization=True,
        )
    finally:
        if orig_use_cache is not None:
            model.config.use_cache = orig_use_cache
        if orig_text_use_cache is not None:
            text_cfg.use_cache = orig_text_use_cache

    tokenizer.save_pretrained(str(out_path))
    return out_path
