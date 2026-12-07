"""Qwen4-35B-A3B (`qwen4_moe`) native PyTorch MoE rsLoRA & CPU-PLE training engine.

Architecture facts verified from `Qwen/Qwen4-35B-A3B` and `transformers>=5.26.0.dev0`:
- `Qwen4MoeForCausalLM` natively ignores `model.visual.*` and `mtp.*` for text-only training.
- `_no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]` keeps the 20B Layer-2
  n-gram table (~40 GB bf16) in CPU RAM while `Qwen4MoeTextNGramEmbedding.forward` gathers only
  the active `(B, T, 2048)` lookup vectors onto CUDA.
- Routed experts (`Qwen4MoeTextExperts`) store fused 3D `nn.Parameter` tensors:
  `gate_up_proj: (256, 2*512, 2048)` and `down_proj: (256, 2048, 512)`.
  `Qwen4ExpertsRsLoRA` wraps `Qwen4MoeTextExperts` cleanly with per-expert rsLoRA adapters
  (`scale = alpha / sqrt(r)`) and merges back in FP32 precision into vanilla weights so the
  exported checkpoint runs natively in `transformers`, `vLLM`, `SGLang`, and `llama.cpp`.
- Chat protocol uses `Qwen4ChatEncoder(tokenizer).render_tokens_and_labels(...,
  reasoning_effort="off")` via `tiktoken` (`trust_remote_code=True`), never `tokenizer-compat/`.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    import torch
    from torch import nn

ReasoningEffort = Literal["xhigh", "high", "low", "off"]

DEFAULT_DENSE_LORA_SUFFIXES: tuple[str, ...] = (
    # Gated DeltaNet linear attention layers (30/40 layers)
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    # Qwen Sparse Attention layers (10/40 layers)
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    # Always-active shared expert (40/40 layers)
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

DEFAULT_FULL_TRAIN_SUBSTRINGS: tuple[str, ...] = (
    "mlp.gate.weight",
    "mlp.shared_expert_gate.weight",
    "ple.key_proj",
    "ple.value_proj",
    "ple.conv1d",
    "ple.norm_",
)


@dataclass(frozen=True, slots=True)
class Qwen4AdapterConfig:
    """Configuration for high-rank Qwen4-35B-A3B MoE rsLoRA + selective unfreezing."""

    r_expert: int = 16
    alpha_expert: float = 32.0
    r_dense: int = 64
    alpha_dense: float = 128.0
    dropout: float = 0.0
    train_embeddings: bool = True
    train_lm_head: bool = True
    train_router_and_ple: bool = True
    train_hyper_connections: bool = False
    router_aux_loss_coef: float = 0.01


def _build_rslora_classes() -> tuple[type[Any], type[Any]]:
    """Build concrete `nn.Module` rsLoRA wrapper classes lazily once `torch` is imported."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class LinearRsLoRA(nn.Module):  # pyright: ignore[reportUntypedBaseClass]
        """Drop-in rsLoRA wrapper around a frozen `nn.Linear` with exact FP32 merge support."""

        _tlahtolli_rslora_kind: str = "linear"

        def __init__(
            self,
            base: nn.Linear,
            *,
            r: int,
            alpha: float,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if r <= 0:
                msg = f"r must be positive, got {r}"
                raise ValueError(msg)
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)

            self.in_features = int(base.in_features)
            self.out_features = int(base.out_features)
            self.r = r
            self.alpha = float(alpha)
            self.scaling = float(alpha) / math.sqrt(float(r))
            self.adapter_enabled = True
            self.drop: nn.Module = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

            dev = base.weight.device
            dt = base.weight.dtype
            self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=dev, dtype=dt))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev, dtype=dt))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out: torch.Tensor = self.base(x)
            if not self.adapter_enabled:
                return base_out
            dx: torch.Tensor = self.drop(x)
            delta = F.linear(F.linear(dx, self.lora_A), self.lora_B)
            return base_out + delta * self.scaling

        def merge_to_base(self) -> nn.Linear:
            with torch.no_grad():
                w_fp32 = self.base.weight.data.float()
                delta = (self.lora_B.data.float() @ self.lora_A.data.float()) * self.scaling
                self.base.weight.data.copy_((w_fp32 + delta).to(self.base.weight.dtype))
            return self.base

    class Qwen4ExpertsRsLoRA(nn.Module):  # pyright: ignore[reportUntypedBaseClass]
        """Per-expert 3D rsLoRA wrapper around `Qwen4MoeTextExperts` fused parameter tensors."""

        _tlahtolli_rslora_kind: str = "experts"

        def __init__(
            self,
            experts: Any,
            *,
            r: int,
            alpha: float,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if r <= 0:
                msg = f"r must be positive, got {r}"
                raise ValueError(msg)
            self.experts = experts
            gate_up: torch.Tensor = experts.gate_up_proj
            down: torch.Tensor = experts.down_proj
            gate_up.requires_grad_(False)
            down.requires_grad_(False)

            self.num_experts = int(gate_up.shape[0])
            self.two_inter_dim = int(gate_up.shape[1])
            self.hidden_dim = int(gate_up.shape[2])
            self.intermediate_dim = int(down.shape[2])
            self.act_fn = experts.act_fn
            self.r = r
            self.alpha = float(alpha)
            self.scaling = float(alpha) / math.sqrt(float(r))
            self.adapter_enabled = True
            self.drop: nn.Module = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

            dev = gate_up.device
            dt = gate_up.dtype
            self.gate_up_lora_A = nn.Parameter(
                torch.empty(self.num_experts, r, self.hidden_dim, device=dev, dtype=dt)
            )
            self.gate_up_lora_B = nn.Parameter(
                torch.zeros(self.num_experts, self.two_inter_dim, r, device=dev, dtype=dt)
            )
            self.down_lora_A = nn.Parameter(
                torch.empty(self.num_experts, r, self.intermediate_dim, device=dev, dtype=dt)
            )
            self.down_lora_B = nn.Parameter(
                torch.zeros(self.num_experts, self.hidden_dim, r, device=dev, dtype=dt)
            )
            bound_gu = 1.0 / math.sqrt(float(self.hidden_dim))
            bound_dn = 1.0 / math.sqrt(float(self.intermediate_dim))
            nn.init.uniform_(self.gate_up_lora_A, -bound_gu, bound_gu)
            nn.init.uniform_(self.down_lora_A, -bound_dn, bound_dn)

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            gate_up_base: torch.Tensor = self.experts.gate_up_proj
            down_base: torch.Tensor = self.experts.down_proj

            # Fast path: Blackwell / Hopper fused F.grouped_mm (zero CPU sync, ~100x faster!)
            if (
                hidden_states.is_cuda
                and hasattr(F, "grouped_mm")
                and gate_up_base.dtype in (torch.bfloat16, torch.float16)
            ):
                n_tok, top_k = top_k_index.shape
                flat_idx = top_k_index.reshape(-1)
                flat_w = top_k_weights.reshape(-1, 1)
                tok_idx = torch.arange(n_tok, device=hidden_states.device).repeat_interleave(top_k)

                order = torch.argsort(flat_idx)
                sorted_exp = flat_idx[order]
                sorted_tok = tok_idx[order]
                sorted_w = flat_w[order]

                offs = torch.bincount(sorted_exp, minlength=self.num_experts)[
                    : self.num_experts
                ].cumsum(0, dtype=torch.int32)

                sorted_x = hidden_states[sorted_tok].to(gate_up_base.dtype).contiguous()
                gu_base = F.grouped_mm(sorted_x, gate_up_base.transpose(1, 2), offs=offs)
                if self.adapter_enabled:
                    dx = self.drop(sorted_x).contiguous()
                    gu_mid = F.grouped_mm(dx, self.gate_up_lora_A.transpose(1, 2), offs=offs)
                    gu_lo = F.grouped_mm(gu_mid, self.gate_up_lora_B.transpose(1, 2), offs=offs)
                    gu_combined = gu_base + gu_lo * self.scaling
                else:
                    gu_combined = gu_base
                gate, up = gu_combined.chunk(2, dim=-1)
                inter = (self.act_fn(gate) * up).to(down_base.dtype).contiguous()

                dn_base = F.grouped_mm(inter, down_base.transpose(1, 2), offs=offs)
                if self.adapter_enabled:
                    di = self.drop(inter).contiguous()
                    dn_mid = F.grouped_mm(di, self.down_lora_A.transpose(1, 2), offs=offs)
                    dn_lo = F.grouped_mm(dn_mid, self.down_lora_B.transpose(1, 2), offs=offs)
                    dn_combined = dn_base + dn_lo * self.scaling
                else:
                    dn_combined = dn_base
                weighted = dn_combined * sorted_w.to(dn_base.dtype)

                out = torch.zeros_like(hidden_states)
                out.index_add_(0, sorted_tok, weighted.to(out.dtype))
                return out

            # Exact CPU / fp32 fallback for unit tests
            final_hidden_states = torch.zeros_like(hidden_states)
            with torch.no_grad():
                expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            for expert_idx_t in expert_hit:
                e = int(expert_idx_t[0].item())
                if e >= self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[e])
                cur = hidden_states[token_idx]

                gu_base = F.linear(cur, gate_up_base[e])
                if self.adapter_enabled:
                    gu_delta = F.linear(
                        F.linear(self.drop(cur), self.gate_up_lora_A[e]),
                        self.gate_up_lora_B[e],
                    )
                    gu_combined = gu_base + gu_delta * self.scaling
                else:
                    gu_combined = gu_base
                gate, up = gu_combined.chunk(2, dim=-1)
                inter = self.act_fn(gate) * up

                dn_base = F.linear(inter, down_base[e])
                if self.adapter_enabled:
                    dn_delta = F.linear(
                        F.linear(self.drop(inter), self.down_lora_A[e]),
                        self.down_lora_B[e],
                    )
                    dn_combined = dn_base + dn_delta * self.scaling
                else:
                    dn_combined = dn_base
                cur_out = dn_combined * top_k_weights[
                    token_idx, top_k_pos, None
                ]
                final_hidden_states.index_add_(0, token_idx, cur_out.to(final_hidden_states.dtype))

            return final_hidden_states

        def merge_to_base(self) -> Any:
            with torch.no_grad():
                gate_up_base: torch.Tensor = self.experts.gate_up_proj
                down_base: torch.Tensor = self.experts.down_proj
                for e in range(self.num_experts):
                    gu_delta = (
                        self.gate_up_lora_B.data[e].float() @ self.gate_up_lora_A.data[e].float()
                    ) * self.scaling
                    gate_up_base.data[e].copy_(
                        (gate_up_base.data[e].float() + gu_delta).to(gate_up_base.dtype)
                    )
                    dn_delta = (
                        self.down_lora_B.data[e].float() @ self.down_lora_A.data[e].float()
                    ) * self.scaling
                    down_base.data[e].copy_(
                        (down_base.data[e].float() + dn_delta).to(down_base.dtype)
                    )
            return self.experts

    return LinearRsLoRA, Qwen4ExpertsRsLoRA


@functools.lru_cache(maxsize=1)
def get_rslora_classes() -> tuple[type[Any], type[Any]]:
    """Return cached `(LinearRsLoRA, Qwen4ExpertsRsLoRA)` classes."""
    return _build_rslora_classes()


def _set_submodule(root: Any, dotted_name: str, new_module: Any) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _should_unfreeze_param(name: str, cfg: Qwen4AdapterConfig) -> bool:
    if "ngram_embedding" in name:
        return False
    return (
        (cfg.train_embeddings and name.endswith("embed_tokens.weight"))
        or (cfg.train_lm_head and name.endswith("lm_head.weight"))
        or (
            cfg.train_router_and_ple
            and any(sub in name for sub in DEFAULT_FULL_TRAIN_SUBSTRINGS)
        )
        or (cfg.train_hyper_connections and "hyper_connection" in name)
    )


def apply_qwen4_moe_rslora(
    model: nn.Module,
    cfg: Qwen4AdapterConfig,
) -> dict[str, int]:
    """Freeze base Qwen4 text LM, inject dense + 256-expert rsLoRA, and selectively unfreeze."""
    from torch import nn

    linear_cls, experts_cls = get_rslora_classes()
    for p in model.parameters():
        p.requires_grad_(False)

    dense_wrapped = 0
    experts_wrapped = 0

    for name, mod in list(model.named_modules()):
        if (
            cfg.r_dense > 0
            and isinstance(mod, nn.Linear)
            and any(name.endswith(suf) for suf in DEFAULT_DENSE_LORA_SUFFIXES)
        ):
            _set_submodule(
                model,
                name,
                linear_cls(mod, r=cfg.r_dense, alpha=cfg.alpha_dense, dropout=cfg.dropout),
            )
            dense_wrapped += 1
        elif (
            cfg.r_expert > 0
            and hasattr(mod, "gate_up_proj")
            and hasattr(mod, "down_proj")
            and hasattr(mod, "act_fn")
            and getattr(mod, "_tlahtolli_rslora_kind", "") != "experts"
        ):
            _set_submodule(
                model,
                name,
                experts_cls(mod, r=cfg.r_expert, alpha=cfg.alpha_expert, dropout=cfg.dropout),
            )
            experts_wrapped += 1

    for name, p in model.named_parameters():
        if _should_unfreeze_param(name, cfg):
            p.requires_grad_(True)

    model_any: Any = model
    model_cfg = getattr(model_any, "config", None)
    if model_cfg is not None:
        if hasattr(model_cfg, "output_router_logits"):
            model_cfg.output_router_logits = True
        if hasattr(model_cfg, "router_aux_loss_coef"):
            model_cfg.router_aux_loss_coef = float(cfg.router_aux_loss_coef)
    if hasattr(model_any, "router_aux_loss_coef"):
        model_any.router_aux_loss_coef = float(cfg.router_aux_loss_coef)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "dense_lora_modules": dense_wrapped,
        "expert_lora_blocks": experts_wrapped,
        "trainable_params": int(trainable),
        "total_params": int(total),
    }


def merge_qwen4_moe_rslora(model: nn.Module) -> int:
    """Merge all `LinearRsLoRA` and `Qwen4ExpertsRsLoRA` wrappers in-place into vanilla modules."""
    merged = 0
    for name, mod in list(model.named_modules()):
        if getattr(mod, "_tlahtolli_rslora_kind", "") in ("linear", "experts"):
            mod_any: Any = mod
            _set_submodule(model, name, mod_any.merge_to_base())
            merged += 1
    return merged


@contextlib.contextmanager
def disable_qwen4_rslora(model: nn.Module) -> Generator[None]:
    """Temporarily disable all Qwen4 rsLoRA adapters (zero-memory exact π_ref forward pass)."""
    toggled: list[tuple[Any, bool]] = []
    for mod in model.modules():
        if getattr(mod, "_tlahtolli_rslora_kind", "") in ("linear", "experts"):
            mod_any: Any = mod
            prev = bool(getattr(mod_any, "adapter_enabled", True))
            mod_any.adapter_enabled = False
            toggled.append((mod_any, prev))
    try:
        yield
    finally:
        for mod_any, prev in toggled:
            mod_any.adapter_enabled = prev


def save_qwen4_delta_checkpoint(
    model: nn.Module,
    out_dir: Path,
    adapter_cfg: Qwen4AdapterConfig,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save only trainable parameters (rsLoRA + unfrozen router/ple/embed/lm_head, ~4.5 GB)."""
    import torch
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            tensors[name] = p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    weights_path = out_dir / "qwen4_delta.safetensors"
    save_file(tensors, str(weights_path))

    manifest = {
        "format": "tlahtolli_qwen4_delta_v1",
        "adapter_config": asdict(adapter_cfg),
        "num_tensors": len(tensors),
        "num_params": int(sum(t.numel() for t in tensors.values())),
        "metadata": metadata or {},
    }
    (out_dir / "delta_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return weights_path


def load_qwen4_delta_checkpoint(
    model: nn.Module,
    delta_dir: Path,
) -> dict[str, Any]:
    """Load a saved `qwen4_delta.safetensors` into an already-adapted Qwen4 model."""
    import torch
    from safetensors.torch import load_file

    manifest_path = delta_dir / "delta_manifest.json"
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    state = load_file(str(delta_dir / "qwen4_delta.safetensors"), device="cpu")
    param_map = dict(model.named_parameters())

    loaded = 0
    missing: list[str] = []
    with torch.no_grad():
        for name, tensor in state.items():
            if name not in param_map:
                missing.append(name)
                continue
            target = param_map[name]
            target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
            loaded += 1
    if missing:
        msg = f"Delta checkpoint has {len(missing)} unexpected keys, e.g. {missing[:5]}"
        raise KeyError(msg)
    return {"loaded_tensors": loaded, "manifest": manifest}


def soup_qwen4_delta_checkpoints(
    dir_a: Path,
    dir_b: Path,
    out_dir: Path,
    *,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Exact FP32 interpolation of two Qwen4 delta checkpoints (`alpha * A + (1-alpha) * B`)."""
    import torch
    from safetensors.torch import load_file, save_file

    if not (0.0 <= alpha <= 1.0):
        msg = f"alpha must be in [0, 1], got {alpha}"
        raise ValueError(msg)

    man_a: dict[str, Any] = json.loads((dir_a / "delta_manifest.json").read_text(encoding="utf-8"))
    man_b: dict[str, Any] = json.loads((dir_b / "delta_manifest.json").read_text(encoding="utf-8"))
    if man_a["adapter_config"] != man_b["adapter_config"]:
        msg = "Cannot soup delta checkpoints with different adapter_config!"
        raise ValueError(msg)

    sd_a = load_file(str(dir_a / "qwen4_delta.safetensors"), device="cpu")
    sd_b = load_file(str(dir_b / "qwen4_delta.safetensors"), device="cpu")
    if set(sd_a.keys()) != set(sd_b.keys()):
        msg = "Delta checkpoint key mismatch!"
        raise KeyError(msg)

    beta = 1.0 - alpha
    souped: dict[str, torch.Tensor] = {}
    for k in sorted(sd_a.keys()):
        blended = sd_a[k].float() * alpha + sd_b[k].float() * beta
        souped[k] = blended.to(torch.bfloat16).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(souped, str(out_dir / "qwen4_delta.safetensors"))
    out_manifest = {
        "format": "tlahtolli_qwen4_delta_v1",
        "adapter_config": man_a["adapter_config"],
        "num_tensors": len(souped),
        "num_params": int(sum(t.numel() for t in souped.values())),
        "metadata": {
            "souped_from": [str(dir_a), str(dir_b)],
            "alpha": alpha,
            "beta": beta,
        },
    }
    (out_dir / "delta_manifest.json").write_text(
        json.dumps(out_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_manifest


def place_qwen4_on_single_gpu_with_cpu_ple(
    model: nn.Module,
    device: str | torch.device = "cuda:0",
    *,
    ple_on_gpu: bool = False,
) -> dict[str, float]:
    """Place the 35B text LM on `device`; keep 20B PLE on CPU (B200) or GPU (288GB B300)."""
    import torch

    gpu = torch.device(device)
    ple_dev = gpu if ple_on_gpu else torch.device("cpu")
    gpu_bytes = 0
    cpu_bytes = 0

    for name, module in model.named_modules():
        if name.endswith("ple.ple_embedding.ngram_embedding"):
            module.to(ple_dev)
            continue
        for pname, p in module.named_parameters(recurse=False):
            p.data = p.data.to(ple_dev if "ngram_embedding" in pname else gpu)
        for bname, b in module.named_buffers(recurse=False):
            b.data = b.data.to(ple_dev if "ngram_embedding" in bname else gpu)

    for p in model.parameters():
        nbytes = p.numel() * p.element_size()
        if p.device.type == "cpu":
            cpu_bytes += nbytes
        else:
            gpu_bytes += nbytes
    return {
        "gpu_weight_gb": round(gpu_bytes / (1024**3), 2),
        "cpu_ple_gb": round(cpu_bytes / (1024**3), 2),
    }


def load_qwen4_text_lm(
    model_name: str = "Qwen/Qwen4-35B-A3B",
    *,
    device: str = "cuda:0",
    gradient_checkpointing: bool = True,
    ple_on_gpu: bool = False,
) -> tuple[Any, Any, dict[str, float]]:
    """Load `Qwen4MoeForCausalLM` (text-only, skips visual/mtp) + reference tiktoken tokenizer."""
    import torch
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Qwen4MoeForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        experts_implementation="grouped_mm",
    )
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    mem = place_qwen4_on_single_gpu_with_cpu_ple(model, device=device, ple_on_gpu=ple_on_gpu)
    return model, tokenizer, mem


def encode_qwen4_sft_turn(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: ReasoningEffort = "off",
) -> tuple[list[int], list[int]]:
    """Encode an SFT conversation using Qwen4's native `Qwen4ChatEncoder` with exact labels."""
    tok_mod = tokenizer.__class__.__module__
    if "tokenization_qwen4" in tok_mod:
        pkg = tok_mod.rsplit(".", 1)[0]
        enc_mod = importlib.import_module(f"{pkg}.encoding_qwen4")
        encoder = enc_mod.Qwen4ChatEncoder(tokenizer)
        ids, labels = encoder.render_tokens_and_labels(
            messages,
            tools=None,
            reasoning_effort=reasoning_effort,
            preserve_thinking=False,
        )
        return [int(x) for x in ids], [int(x) for x in labels]

    prompt_msgs = messages[:-1]
    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs,
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )
    full_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=True,
        enable_thinking=False,
    )
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids["input_ids"]
    if hasattr(full_ids, "input_ids"):
        full_ids = full_ids["input_ids"]
    p_list = [int(x) for x in prompt_ids]
    f_list = [int(x) for x in full_ids]
    labels = [-100] * min(len(p_list), len(f_list)) + f_list[len(p_list) :]
    return f_list, labels


def encode_qwen4_eval_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: ReasoningEffort = "off",
) -> list[int]:
    """Encode a generation prompt with Qwen4's native `apply_chat_template(..., tokenize=True)`."""
    tok_mod = tokenizer.__class__.__module__
    if "tokenization_qwen4" in tok_mod:
        out = tokenizer.apply_chat_template(
            messages,
            tools=None,
            add_generation_prompt=True,
            tokenize=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=False,
        )
    else:
        out = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]
