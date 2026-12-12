"""Opt-in text-only Qwen3.5 execution paths. No global HF patches or extension builds."""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from contextlib import nullcontext
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.request import Request, urlopen

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from torch import Tensor


@lru_cache
def _fla_conv() -> Any:
    # Some older FLA wheels have the delta kernels but no modules.causal_conv1d.
    for path in ("fla.modules.causal_conv1d", "fla.modules.convolution"):
        try:
            mod = import_module(path)
        except ImportError:
            continue
        if callable(getattr(mod, "causal_conv1d", None)):
            return mod
    return None


def _activation(name: str | None) -> None:
    if name not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported convolution activation {name!r}")


def _depthwise(x: Tensor, weight: Tensor, bias: Tensor | None, activation: str | None) -> Tensor:
    # Match the fused kernel's single rounding after fp32 accumulation and SiLU.
    dtype = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
    with torch.autocast(x.device.type, enabled=False):
        y = F.conv1d(
            x.to(dtype),
            weight[:, None].to(dtype),
            None if bias is None else bias.to(dtype),
            groups=x.size(1),
        )
        return (F.silu(y) if activation else y).to(x.dtype)


def causal_conv1d_fn(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    activation: str | None = None,
    seq_idx: Tensor | None = None,
) -> Tensor:
    """HF [B,C,T] interface to FLA's differentiable [B,T,C] Triton convolution."""
    _activation(activation)
    if seq_idx is not None:
        raise ValueError("Use PackedSequenceCollator for segmented inputs")
    conv = _fla_conv() if x.is_cuda else None
    pack = _packing.get()
    if conv is not None:
        kwargs = {} if pack is None else {"cu_seqlens": pack.offsets}
        y, _ = conv.causal_conv1d(
            x.transpose(1, 2).contiguous(),
            weight,
            bias,
            activation=activation,
            backend="triton",
            **kwargs,
        )
        return y.transpose(1, 2)
    parts = [x] if pack is None else x.split(pack.lengths, dim=2)
    outputs = [
        _depthwise(F.pad(p, (weight.size(1) - 1, 0)), weight, bias, activation) for p in parts
    ]
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


def causal_conv1d_update(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    activation: str | None = None,
) -> Tensor:
    """Append to the caller's [B,C,K] history in place, including strided HF caches."""
    _activation(activation)
    tokens = x.unsqueeze(-1) if x.ndim == 2 else x
    if (
        tokens.ndim != 3
        or tokens.size(2) == 0
        or conv_state.shape[:2] != tokens.shape[:2]
        or conv_state.size(-1) < weight.size(-1) - 1
        or conv_state.size(-1) == 0
    ):
        raise ValueError("Invalid convolution history or input shape")
    update = getattr(_fla_conv(), "causal_conv1d_update", None) if x.is_cuda else None
    if (
        update is not None
        and tokens.size(2) == 1
        and conv_state.size(2) == weight.size(1)
        and not torch.is_grad_enabled()
    ):
        # FLA uses flat cache offsets, regardless of the incoming strides.
        state = conv_state.contiguous()
        result = update(
            tokens.squeeze(-1), state, weight=weight.contiguous(), bias=bias, activation=activation
        )
        y = result[0] if isinstance(result, tuple) else result
        if state is not conv_state:
            conv_state.copy_(state)
        return y.reshape_as(x)
    history = torch.cat((conv_state, tokens), dim=2)
    y = _depthwise(history, weight, bias, activation)
    with torch.no_grad():
        conv_state.copy_(history[..., -conv_state.size(2) :])
    return y[..., -tokens.size(2) :].reshape_as(x)


def _chunk_wrapper(kernel: Any, triton: bool) -> Any:
    def chunk(q: Tensor, k: Tensor, v: Tensor, **kwargs: Any) -> Any:
        pack = _packing.get()
        if pack is None:
            return kernel(q, k, v, **kwargs)
        if triton:
            return kernel(q, k, v, cu_seqlens=pack.offsets, **kwargs)
        g, beta = kwargs.pop("g"), kwargs.pop("beta")
        pieces = [t.split(pack.lengths, dim=1) for t in (q, k, v, g, beta)]
        return torch.cat(
            [kernel(*part, **kwargs)[0] for part in zip(*pieces, strict=True)], 1
        ), None

    return chunk


def _gdns(model: Any) -> list[Any]:
    return [m for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"]


def dispatch(model: Any) -> dict[str, Any]:
    """Inspect actual per-layer callables, including partially accelerated installations."""
    layers = _gdns(model)

    def names(key: str) -> list[str]:
        return sorted(
            {
                f"{fn.__module__}.{fn.__qualname__}" if fn else "native Conv1d"
                for layer in layers
                for fn in (getattr(layer, key),)
            }
        )

    return {
        "layers": len(layers),
        **{
            key: names(key)
            for key in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "recurrent_gated_delta_rule",
            )
        },
    }


def patch_gdn(model: Any, *, require_triton: bool = True) -> dict[str, Any]:
    """Patch constructed instances only. Strict mode fails before mutating any layer."""
    layers = _gdns(model)
    if not layers:
        raise ValueError("No Transformers Qwen3_5GatedDeltaNet layers found")
    gpu = all(m.conv1d.weight.is_cuda for m in layers)
    delta = None
    if gpu:
        try:
            delta = import_module("fla.ops.gated_delta_rule")
        except ImportError as exc:
            if require_triton:
                raise RuntimeError("Install fla-core for Triton GDN") from exc
    conv = _fla_conv() if gpu else None
    fast_update = callable(getattr(conv, "causal_conv1d_update", None))
    if require_triton and (delta is None or not fast_update):
        raise RuntimeError("Full Triton dispatch requires CUDA and fla-core with conv update")
    if delta is None:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

        chunk, recurrent = hf.torch_chunk_gated_delta_rule, hf.torch_recurrent_gated_delta_rule
    else:
        chunk, recurrent = delta.chunk_gated_delta_rule, delta.fused_recurrent_gated_delta_rule
    wrapped = _chunk_wrapper(chunk, delta is not None)
    for layer in layers:
        layer.causal_conv1d_fn = causal_conv1d_fn
        layer.causal_conv1d_update = causal_conv1d_update
        layer.chunk_gated_delta_rule = wrapped
        layer.recurrent_gated_delta_rule = recurrent
    return {
        "layers": len(layers),
        "chunk": chunk.__module__,
        "recurrent": recurrent.__module__,
        "conv": conv.__name__ if conv else "torch",
        "triton_update": fast_update,
    }


def _project_ce(x: Tensor, w: Tensor, b: Tensor | None, y: Tensor) -> Tensor:
    logits = F.linear(x, w, b)
    return F.cross_entropy(
        logits.float() if logits.element_size() < 4 else logits, y, reduction="none"
    )


def chunked_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    bias: Tensor | None = None,
    *,
    chunk_tokens: int = 64,
    ignore_index: int = -100,
    reduction: Literal["none", "sum", "mean"] = "mean",
    liger: bool = False,
) -> Tensor:
    """Aligned targets. Project active rows only. Checkpoint each tile through CE.

    The optional fused Liger path handles scalar, bias-free training objectives.
    Non-reentrant checkpointing bounds saved logits even for per-action RL weights.
    """
    if (
        hidden.shape[:-1] != targets.shape
        or chunk_tokens < 1
        or targets.dtype != torch.long
        or reduction not in ("none", "sum", "mean")
    ):
        raise ValueError("Invalid CE shape, target dtype, chunk size or reduction")
    flat = targets.reshape(-1)
    index = (flat != ignore_index).nonzero().flatten()
    h = hidden.reshape(-1, hidden.size(-1)).index_select(0, index)
    y = flat.index_select(0, index)
    if liger and index.numel():
        if bias is not None or reduction == "none":
            raise ValueError("Fused backend requires a scalar bias-free loss")
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

        return LigerFusedLinearCrossEntropyLoss(reduction=reduction)(weight, h, y)
    # Keep at least two tiles for small batches, except a single active token.
    size = min(chunk_tokens, max(1, (h.size(0) + 1) // 2))
    grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (h, weight, bias)
    )
    tiles: list[Tensor] = []
    for hc, yc in zip(h.split(size), y.split(size), strict=True):
        if grad:
            tiles.append(
                cast(
                    "Tensor",
                    checkpoint(
                        _project_ce,
                        hc,
                        weight,
                        bias,
                        yc,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    ),
                )
            )
        else:
            tiles.append(_project_ce(hc, weight, bias, yc))
    losses = torch.cat(tiles)
    if reduction == "none":
        return losses.new_zeros(flat.shape).scatter(0, index, losses).view_as(targets)
    return losses.sum() if reduction == "sum" else losses.mean()


def _body(model: Any) -> Any:
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def token_logprobs(
    model: Any,
    input_ids: Tensor,
    *,
    token_mask: Tensor | None = None,
    chunk_tokens: int = 64,
    need_grad: bool = True,
) -> Tensor:
    """Replacement for compute_4b_chunked_token_logprobs on right-padded causal batches."""
    with nullcontext() if need_grad else torch.no_grad():
        h = _body(model)(input_ids=input_ids, use_cache=False).last_hidden_state
        targets = input_ids[:, 1:]
        if token_mask is not None:
            targets = targets.masked_fill(token_mask <= 0.5, -100)
        return -chunked_cross_entropy(
            h[:, :-1],
            model.lm_head.weight,
            targets,
            model.lm_head.bias,
            chunk_tokens=chunk_tokens,
            reduction="none",
        )


def _adapter_forward(module: Any) -> Callable[[Tensor], Tensor]:
    def forward(x: Tensor) -> Tensor:
        base = module.base(x)
        if not module.adapter_enabled:
            return base
        a = F.linear(module.drop(x), module.lora_A)
        return torch.addmm(
            base.reshape(-1, base.size(-1)),
            a.reshape(-1, a.size(-1)),
            module.lora_B.T,
            alpha=module.scaling,
        ).view_as(base)

    return forward


def tune_training(model: Any, *, compile_layers: bool = False, checkpoint_every: int = 0) -> int:
    """After adapter attachment. Fuse the B projection's scale/add, preserve export keys."""
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be nonnegative")
    count = 0
    for mod in model.modules():
        if getattr(mod, "_tlahtolli_rslora_kind", None) == "linear":
            mod.forward = _adapter_forward(mod)
            count += 1
    if checkpoint_every:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    for i, layer in enumerate(_body(model).layers):
        layer.gradient_checkpointing = bool(checkpoint_every and (i + 1) % checkpoint_every == 0)
        if compile_layers:
            layer.compile(dynamic=True)
    return count


@dataclass(frozen=True)
class LengthBucketedBatcher:
    """Yield original indices subject to both row and padded-token limits."""

    batch_size: int
    max_tokens: int | None = None

    def __call__(self, lengths: Sequence[int]) -> Iterator[list[int]]:
        if self.batch_size < 1 or any(
            n < 1 or (self.max_tokens is not None and n > self.max_tokens) for n in lengths
        ):
            raise ValueError("Invalid batch size or sequence outside token budget")
        batch: list[int] = []
        for i in sorted(range(len(lengths)), key=lengths.__getitem__):
            if len(batch) == self.batch_size or (
                self.max_tokens is not None and (len(batch) + 1) * lengths[i] > self.max_tokens
            ):
                yield batch
                batch = []
            batch.append(i)
        if batch:
            yield batch

    def map[T, R](
        self, rows: Sequence[T], lengths: Sequence[int], fn: Callable[[list[T]], Sequence[R]]
    ) -> list[R]:
        if len(rows) != len(lengths):
            raise ValueError("One length required per row")
        results: dict[int, R] = {}
        for idx in self(lengths):
            results.update(zip(idx, fn([rows[i] for i in idx]), strict=True))
        return [results[i] for i in range(len(rows))]


@dataclass(frozen=True)
class PackedBatch:
    input_ids: Tensor
    labels: Tensor
    positions: Tensor
    offsets: Tensor
    lengths: list[int]

    def forward(self, model: Any) -> Tensor:
        """Run a segmented text backbone. Never feed flattened IDs directly to HF."""
        body = _body(model)
        layers = _gdns(body)
        if not layers or any(m.causal_conv1d_fn is not causal_conv1d_fn for m in layers):
            raise ValueError("Call patch_gdn before packed forward")
        if body.training and any(getattr(m, "gradient_checkpointing", False) for m in body.layers):
            raise ValueError("Disable layer checkpointing before packing to preserve boundaries")
        if body.config._attn_implementation not in ("sdpa", "eager"):
            raise ValueError("Packed block masks require SDPA or eager attention")
        # HF 5.2.0 passes 4D masks through unchanged. B=1 bypasses GDN padding masks.
        seg = (self.positions[0] == 0).cumsum(0)
        visible = (seg[:, None] == seg[None, :]).tril()
        mask = torch.zeros_like(visible, dtype=body.embed_tokens.weight.dtype)
        mask.masked_fill_(~visible, torch.finfo(mask.dtype).min)
        token = _packing.set(self)
        try:
            return body(
                input_ids=self.input_ids,
                position_ids=self.positions,
                attention_mask=mask[None, None],
                use_cache=False,
            ).last_hidden_state
        finally:
            _packing.reset(token)


_packing: ContextVar[PackedBatch | None] = ContextVar("qwen_pack", default=None)


@dataclass(frozen=True)
class PackedSequenceCollator:
    max_tokens: int = 2048
    device: str = "cpu"

    def __call__(
        self, rows: Sequence[Sequence[int]], labels: Sequence[Sequence[int]] | None = None
    ) -> PackedBatch:
        lengths = list(map(len, rows))
        if not lengths or min(lengths) < 1 or sum(lengths) > self.max_tokens:
            raise ValueError("Empty or oversized pack")
        if labels is None:
            labels = rows
        if list(map(len, labels)) != lengths:
            raise ValueError("Labels must align with input IDs")

        def tensor(values: list[int]) -> Tensor:
            return torch.tensor([values], dtype=torch.long, device=self.device)

        offsets = torch.tensor([0, *lengths], device=self.device).cumsum(0, dtype=torch.int32)
        y = tensor([v for row in labels for v in row])
        y[:, offsets[:-1].long()] = -100
        return PackedBatch(
            tensor([v for row in rows for v in row]),
            y,
            tensor([i for n in lengths for i in range(n)]),
            offsets,
            lengths,
        )


def _pad(rows: list[list[int]], pad: int, device: Any) -> tuple[Tensor, Tensor]:
    width = max(map(len, rows))
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=device)
    lens = torch.tensor(list(map(len, rows)), device=device)
    mask = torch.arange(width, device=device)[None, :] >= width - lens[:, None]
    return ids, mask.long()


def score_tokens(
    body: Any,
    rows: list[list[int]],
    *,
    pad: int,
    head: Any = None,
    batch_size: int = 32,
    max_tokens: int | None = None,
    pool: str = "last",
    flash: bool = False,
    bucket: bool = True,
) -> Tensor:
    """Device-aware last-token QE/Judge logits or normalized mean/last embeddings."""
    if not rows or pool not in ("last", "mean") or batch_size < 1:
        raise ValueError("Expected nonempty rows, valid pool and positive batch size")
    body.eval()
    if head is not None:
        head.eval()
    if flash:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backend = sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        )
    else:
        backend = nullcontext()
    lengths = list(map(len, rows))
    batches = (
        LengthBucketedBatcher(batch_size, max_tokens)(lengths)
        if bucket
        else (
            list(range(i, min(len(rows), i + batch_size))) for i in range(0, len(rows), batch_size)
        )
    )
    order: list[int] = []
    chunks: list[Tensor] = []
    with torch.inference_mode(), backend:
        for idx in batches:
            ids, mask = _pad([rows[i] for i in idx], pad, body.device)
            h = body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            x = (
                h[:, -1].float()
                if pool == "last"
                else ((h.float() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True))
            )
            chunks.append(F.normalize(x, dim=-1) if head is None else head(x).squeeze(-1))
            order.extend(idx)
        out = torch.cat(chunks)
        return out.index_select(0, torch.tensor(order, device=out.device).argsort())


def score_texts(
    body: Any, tokenizer: Any, texts: list[str], *, max_length: int = 128, **kwargs: Any
) -> Tensor:
    ids = tokenizer(texts, truncation=True, padding=False, max_length=max_length)["input_ids"]
    return score_tokens(body, ids, pad=tokenizer.pad_token_id, **kwargs).cpu()


_CACHE_FIELDS = ("key_cache", "value_cache", "conv_states", "recurrent_states")


@dataclass
class _State:
    cache: Any
    mask: Tensor
    logits: Tensor

    def select(self, rows: list[int], *, preserve: bool = False) -> _State:
        # HF's reorder_cache mutates all four lists, and supports duplicate indices.
        cache = self.cache
        if preserve:
            cache = copy(cache)
            for name in _CACHE_FIELDS:
                setattr(cache, name, list(getattr(self.cache, name)))
        idx = torch.tensor(rows, device=self.mask.device)
        cache.reorder_cache(idx)
        return _State(cache, self.mask.index_select(0, idx), self.logits.index_select(0, idx))

    @staticmethod
    def join(parts: list[_State]) -> _State:
        """Left pad only KV and visibility. Recurrent and conv state have fixed width."""
        if len(parts) == 1:
            return parts[0]
        width = max(s.mask.size(1) for s in parts)
        cache = copy(parts[0].cache)
        for name in _CACHE_FIELDS:
            banks = [getattr(s.cache, name) for s in parts]
            merged: list[Any] = []
            for tensors in zip(*banks, strict=True):
                if tensors[0] is None:
                    merged.append(None)
                elif name in ("key_cache", "value_cache"):
                    merged.append(
                        torch.cat([F.pad(t, (0, 0, width - t.size(2), 0)) for t in tensors])
                    )
                else:
                    merged.append(torch.cat(tensors))
            setattr(cache, name, merged)
        mask = torch.cat([F.pad(s.mask, (width - s.mask.size(1), 0)) for s in parts])
        return _State(cache, mask, torch.cat([s.logits for s in parts]))


def _sample(logits: Tensor, temperature: float, top_p: float, suppress: Sequence[int]) -> Tensor:
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid temperature or top_p")
    if suppress:
        logits = logits.clone()
        logits[:, list(suppress)] = -torch.inf
    if not temperature:
        return logits.argmax(-1)
    probs = (logits.float() / temperature).softmax(-1)
    if top_p == 1:
        return torch.multinomial(probs, 1).flatten()
    vals, indices = probs.sort(descending=True)
    vals.masked_fill_(vals.cumsum(-1) - vals >= top_p, 0)
    return indices.gather(1, torch.multinomial(vals, 1)).flatten()


class FastCompactingGenerator:
    """Transformers 5.2.0 text decoder. Returns generated IDs including stop tokens."""

    def __init__(
        self, model: Any, *, pad: int, eos: int, batch_size: int = 64, max_tokens: int | None = None
    ):
        self.model = model
        self.pad = pad
        self.eos = eos
        self.batcher = LengthBucketedBatcher(batch_size, max_tokens)

    def _forward(self, ids: Tensor, mask: Tensor, cache: Any = None) -> _State:
        positions = (mask.cumsum(-1) - 1).clamp_min_(0)[:, -ids.size(1) :]
        out = self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        if cache is None:
            # F.pad on the transposed QKV projection may preserve channel-last
            # strides. Pay for the FLA cache layout once per prefill.
            for i, conv in enumerate(out.past_key_values.conv_states):
                if conv is not None:
                    out.past_key_values.conv_states[i] = conv.contiguous()
        return _State(out.past_key_values, mask, out.logits[:, -1])

    def _advance(self, state: _State, ids: Tensor) -> _State:
        # Multi-token continuation would reset GDN state on HF 5.2.
        mask = F.pad(state.mask, (0, 1), value=1)
        return self._forward(ids[:, None], mask, state.cache)

    def _prefill(self, rows: list[list[int]], share: bool = True) -> _State:
        if not share:
            return self._forward(*_pad(rows, self.pad, self.model.device))
        unique: dict[tuple[int, ...], int] = {}
        idx = [unique.setdefault(tuple(p), len(unique)) for p in rows]
        state = self._forward(*_pad([list(k) for k in unique], self.pad, self.model.device))
        return state if len(unique) == len(rows) else state.select(idx)

    def _decode(
        self,
        state: _State,
        limit: int,
        temperature: float,
        top_p: float,
        stop: Sequence[int],
        suppress: Sequence[int],
        *,
        finish: Callable[[list[int], _State, bool], None] | None = None,
        compact: bool = True,
    ) -> list[list[int]]:
        if limit < 1 or not stop:
            raise ValueError("Need positive generation budget and nonempty stop sequence")
        active = list(range(state.mask.size(0)))
        delimiter = list(stop)
        result: list[list[int]] = [[] for _ in active]
        done: set[int] = set()
        for step in range(limit):
            ids = _sample(state.logits, temperature, top_p, suppress)
            keep: list[int] = []
            ended: list[int] = []
            for j, t in enumerate(ids.tolist()):
                i = active[j]
                if i in done:
                    continue
                result[i].append(t)
                if result[i][-len(delimiter) :] == delimiter:
                    ended.append(j)
                    done.add(i)
                else:
                    keep.append(j)
            last = step + 1 == limit
            if finish is not None:
                for group, forced in ((ended, False), (keep if last else [], True)):
                    if group:
                        selected = state.select(group, preserve=True)
                        tail = self._advance(selected, ids[group])
                        finish([active[j] for j in group], tail, forced)
            if not keep or last:
                break
            if compact and ended:
                state = state.select(keep)
                ids = ids[keep]
                active = [active[j] for j in keep]
            state = self._advance(state, ids)
        return result

    @torch.inference_mode()
    def generate(
        self,
        prefixes: list[list[int]],
        max_new_tokens: int,
        *,
        temperature: float = 0,
        top_p: float = 0.95,
        stop: Sequence[int] | None = None,
        suppress: Sequence[int] = (),
    ) -> list[list[int]]:
        self.model.eval()

        def run(rows: list[list[int]]) -> list[list[int]]:
            return self._decode(
                self._prefill(rows),
                max_new_tokens,
                temperature,
                top_p,
                [self.eos] if stop is None else stop,
                suppress,
            )

        return self.batcher.map(prefixes, list(map(len, prefixes)), run)

    @torch.inference_mode()
    def factored(
        self,
        prompt: list[int],
        close: list[int],
        separator: list[int],
        *,
        plan_limit: int,
        answer_limit: int,
        g: int = 4,
        m: int = 2,
        plan_temperature: float = 0.85,
        answer_temperature: float = 0.70,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Return raw plans (before forced closure) and G-major M answers per plan."""
        if min(g, m) < 1 or not prompt or not close:
            raise ValueError("Expected positive fanout, prompt and closing delimiter")
        self.model.eval()
        parts: list[_State] = []
        order: list[int] = []

        def finish(group: list[int], state: _State, forced: bool) -> None:
            for t in (close if forced else []) + separator:
                state = self._advance(state, state.mask.new_full((len(group),), t))
            parts.append(state)
            order.extend(group)

        plans = self._decode(
            self._prefill([prompt] * g),
            plan_limit,
            plan_temperature,
            0.95,
            close,
            [self.pad, self.eos],
            finish=finish,
        )
        joined = _State.join(parts)
        parts.clear()
        answers = joined.select(
            [j for j in sorted(range(g), key=order.__getitem__) for _ in range(m)]
        )
        return plans, self._decode(answers, answer_limit, answer_temperature, 0.95, [self.eos], ())


def controller_generate(
    actor: Any, prefixes: list[list[int]], temperature: float, *, thinking: bool
) -> list[list[int]]:
    """Controller.generate hook with the same budgets, suppression and delimiters."""
    gen = FastCompactingGenerator(actor.model, pad=actor.pad, eos=actor.eos)
    return gen.generate(
        prefixes,
        actor.limit if thinking else actor.answer_limit,
        temperature=temperature,
        stop=actor.close if thinking else [actor.eos],
        suppress=[actor.pad, actor.eos] if thinking else [],
    )


def factored_samples(
    actor: Any, prompt: list[int], g: int, m: int
) -> tuple[list[Any], list[list[int]], list[tuple[list[int], str]]]:
    """RL13 hook. Keep forced tokens out of plan actions and preserve sibling order."""
    from tlahtolli_train.qwen35_4b_think_coldstart import CONTROL, clean_generation, split_plan

    engine = FastCompactingGenerator(actor.model, pad=actor.pad, eos=actor.eos)
    raw_plans, samples = engine.factored(
        prompt,
        actor.close,
        actor.separator,
        plan_limit=actor.limit,
        answer_limit=actor.answer_limit,
        g=g,
        m=m,
    )
    plans = [split_plan(ids, actor.close, actor.limit) for ids in raw_plans]
    prefixes = [prompt + plan.tokens + actor.separator for plan in plans for _ in range(m)]
    answers: list[tuple[list[int], str]] = []
    for ids in samples:
        body = ids[:-1] if ids and ids[-1] == actor.eos else ids
        raw = actor.tok.decode(body, skip_special_tokens=False).strip()
        text = "" if CONTROL.search(raw) or "\n" in raw else clean_generation(raw)
        answers.append((ids, text))
    return plans, prefixes, answers


class BatchedMasterStep:
    """Wrap b300_engine's FP32 masters for ordinary dense bf16/fp32 workloads.

    Reuse its Muon/AdamW groups and scheduler. Keep the finite-norm check outside
    CUDA graphs. Only the fused AdamW substep can be made capturable.
    """

    def __init__(self, optimizer: Any, *, capturable_adam: bool = False):
        self.optimizer = optimizer
        for param, master in optimizer.master_pairs:
            if master.dtype != torch.float32 or type(param) is not torch.nn.Parameter:
                raise ValueError("Expected dense parameters with FP32 masters")
        if capturable_adam:
            for opt in optimizer.optimizers:
                if isinstance(opt, torch.optim.AdamW):
                    for group in opt.param_groups:
                        if not group["fused"] or not all(p.is_cuda for p in group["params"]):
                            raise ValueError("Capturable AdamW requires fused CUDA parameters")
                        group["capturable"] = True

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def set_lr_multiplier(self, mult: float) -> None:
        self.optimizer.set_lr_multiplier(mult)

    @torch.no_grad()
    def step(self, max_grad_norm: float = 1.0) -> float:
        active = [(p, m) for p, m in self.optimizer.master_pairs if p.grad is not None]
        if not active:
            return 0.0
        copies = [(p, m) for p, m in active if p is not m]
        if copies:
            for _, master in copies:
                master.grad = torch.empty_like(master)
            torch.ops.aten._foreach_copy_.default(
                [m.grad for _, m in copies], [p.grad for p, _ in copies]
            )
        norm = float(
            torch.nn.utils.clip_grad_norm_([m for _, m in active], max_grad_norm, foreach=True)
        )
        if math.isfinite(norm):
            for opt in self.optimizer.optimizers:
                opt.step()
            if copies:
                torch.ops.aten._foreach_copy_.default(
                    [p for p, _ in copies], [m for _, m in copies]
                )
        self.zero_grad()
        return norm


def export_peft(model: Any, directory: Path, base_model: str) -> None:
    """Export a new, immutable PEFT revision. Fold rsLoRA scaling into B."""
    from safetensors.torch import save_file

    weights: dict[str, Tensor] = {}
    ranks: set[int] = set()
    targets: set[str] = set()
    for name, module in model.named_modules():
        if getattr(module, "_tlahtolli_rslora_kind", "") != "linear":
            continue
        ranks.add(module.r)
        targets.add(name.rsplit(".", 1)[-1])
        key = f"base_model.model.{name}"
        weights[key + ".lora_A.weight"] = module.lora_A.detach().cpu().contiguous()
        weights[key + ".lora_B.weight"] = (
            (module.lora_B.detach().float() * module.scaling)
            .to(dtype=module.lora_B.dtype, device="cpu")
            .contiguous()
        )
    if len(ranks) != 1:
        raise ValueError("Expected one common rsLoRA rank")
    r = ranks.pop()
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": r,
        "lora_alpha": r,
        "target_modules": sorted(targets),
        "base_model_name_or_path": base_model,
        "bias": "none",
        "inference_mode": True,
        "lora_dropout": 0.0,
    }
    directory.mkdir(parents=True, exist_ok=False)
    save_file(weights, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")


class VLLMRolloutBridge:
    """Optional trusted local vLLM HTTP server. No vLLM installation in the trainer."""

    def __init__(
        self,
        local: FastCompactingGenerator,
        model: str,
        *,
        url: str = "http://127.0.0.1:8000",
        timeout: float = 60,
    ):
        self.local = local
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.awake = True
        self.synced = True

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        req = Request(
            self.url + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=self.timeout) as response:
            return response.read()

    def sleep(self) -> None:
        self.awake = False
        self._post("/sleep?level=1", {})

    def wake(self) -> None:
        self._post("/wake_up", {})
        self.awake = True

    def sync_lora(self, name: str, path: Path) -> None:
        """Drain first. A failed load must never send further work to an old policy."""
        self.synced = False
        if not name or name == self.model:
            raise ValueError("Use a fresh server adapter name for every policy revision")
        self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(path.resolve())})
        self.model = name
        self.synced = True

    def unload_lora(self, name: str) -> None:
        if name == self.model:
            raise ValueError("Cannot unload the active revision")
        self._post("/v1/unload_lora_adapter", {"lora_name": name})

    def generate(
        self,
        prefixes: list[list[int]],
        max_new_tokens: int,
        *,
        temperature: float = 0,
        top_p: float = 0.95,
        stop: Sequence[int] | None = None,
        suppress: Sequence[int] = (),
    ) -> list[list[int]]:
        # Custom thinking delimiters and suppression stay local for exact action accounting.
        if (
            self.awake
            and self.synced
            and prefixes
            and not suppress
            and (stop is None or list(stop) == [self.local.eos])
        ):
            try:
                raw = self._post(
                    "/v1/completions",
                    {
                        "model": self.model,
                        "prompt": prefixes,
                        "max_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": top_p if temperature else 1,
                        "stop_token_ids": [self.local.eos],
                        "add_special_tokens": False,
                        "return_token_ids": True,
                        "include_stop_str_in_output": True,
                    },
                )
                choices = sorted(json.loads(raw)["choices"], key=lambda c: c["index"])
                if [c["index"] for c in choices] != list(range(len(prefixes))):
                    raise ValueError("Incomplete vLLM batch")
                result: list[list[int]] = []
                for choice in choices:
                    tokens = choice["token_ids"]
                    if (
                        not isinstance(tokens, list)
                        or not 0 < len(tokens) <= max_new_tokens
                        or not all(isinstance(t, int) for t in tokens)
                        or choice["finish_reason"] not in ("stop", "length")
                        or (choice["finish_reason"] == "stop" and tokens[-1] != self.local.eos)
                        or (choice["finish_reason"] == "length" and len(tokens) != max_new_tokens)
                    ):
                        raise ValueError("Unexpected vLLM token IDs or stop semantics")
                    result.append(tokens)
                return result
            except (OSError, ValueError, KeyError, TypeError) as exc:
                warnings.warn(
                    f"vLLM unavailable, decoding locally: {exc}", RuntimeWarning, stacklevel=2
                )
        return self.local.generate(
            prefixes,
            max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            suppress=suppress,
        )


def _measure(
    name: str, variant: str, args: argparse.Namespace, prepare: Callable[[], Callable[[], int]]
) -> dict[str, Any]:
    """Separate setup (including decode prefill) from timed and peak allocation windows."""
    cuda = torch.device(args.device).type == "cuda"
    seconds = 0.0
    count = 0
    peak = delta = 0
    for i in range(args.warmup + args.repeats):
        step = prepare()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_bytes = torch.cuda.memory_allocated()
        else:
            start_bytes = 0
        start = time.perf_counter()
        n = step()
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if i >= args.warmup:
            seconds += elapsed
            count += n
            if cuda:
                used = torch.cuda.max_memory_allocated()
                peak = max(peak, used)
                delta = max(delta, used - start_bytes)
        del step
    return {
        "workload": name,
        "variant": variant,
        "seconds": seconds,
        "tokens": count,
        "tokens_per_second": count / seconds,
        "peak_allocated_bytes": peak if cuda else None,
        "extra_peak_bytes": delta if cuda else None,
    }


def benchmark(model: Any, args: argparse.Namespace) -> None:
    """Deterministic synthetic workloads, actual LM/backbone and backward, no updates."""
    from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora

    body = _body(model)
    cfg = body.config
    pad = cfg.pad_token_id or 0
    eos = cfg.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    gen = FastCompactingGenerator(model, pad=pad, eos=eos if eos is not None else 2)
    size = args.batch_size
    # Stay below Qwen's reserved multimodal placeholders.
    ids = torch.randint(3, min(cfg.vocab_size, 248000), (size, args.length), device=args.device)
    prompts = ids.tolist()
    shared = [prompts[i // args.fanout] for i in range(size)]
    qe = [p[: max(1, len(p) // 4)] if i % 2 else p for i, p in enumerate(prompts * 2)]
    d = cfg.hidden_size
    head = (
        torch.nn.Sequential(
            torch.nn.LayerNorm(d),
            torch.nn.Linear(d, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        )
        .to(args.device)
        .eval()
    )
    stats = apply_4b_rslora(model, r=16, alpha=8.0)
    if not stats["wrapped_linears"]:
        raise ValueError("Benchmark requires Qwen text projections")
    import transformers

    print(
        json.dumps(
            {
                "baseline": dispatch(model),
                "adapter": stats,
                "args": vars(args),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(ids.device) if ids.is_cuda else None,
                "capability": torch.cuda.get_device_capability(ids.device) if ids.is_cuda else None,
            }
        ),
        flush=True,
    )

    def run_variant(optimized: bool) -> None:
        if optimized:
            info = patch_gdn(model, require_triton=ids.is_cuda and not args.allow_fallback)
            info["adapters"] = tune_training(
                model, compile_layers=args.compile, checkpoint_every=args.checkpoint_every
            )
            print(json.dumps({"optimized": info}), flush=True)

        def prefill() -> int:
            with torch.inference_mode():
                gen._prefill(shared, share=optimized)
            return ids.numel()

        def prepare_decode() -> Callable[[], int]:
            with torch.inference_mode():
                state = gen._prefill(prompts, share=False)
                seed = state.logits.argmax(-1)

            def decode() -> int:
                with torch.inference_mode():
                    rows = gen._decode(
                        gen._advance(state, seed),
                        args.decode,
                        0.0,
                        1.0,
                        [gen.eos],
                        (),
                        compact=optimized,
                    )
                return sum(map(len, rows))

            return decode

        def scoring() -> int:
            score_tokens(body, qe, pad=pad, head=head, batch_size=size, bucket=optimized)
            return sum(map(len, qe))

        def sft() -> int:
            model.zero_grad(set_to_none=True)
            h = body(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
            y = ids[:, 1:]
            if optimized:
                loss = chunked_cross_entropy(
                    h,
                    model.lm_head.weight,
                    y,
                    model.lm_head.bias,
                    chunk_tokens=args.chunk_tokens,
                    liger=args.liger,
                )
            else:
                loss = F.cross_entropy(model.lm_head(h).float().flatten(0, 1), y.reshape(-1))
            loss.backward()
            return y.numel()

        jobs: dict[str, Callable[[], Callable[[], int]]] = {
            "prefill": lambda: prefill,
            "decode": prepare_decode,
            "qe": lambda: scoring,
            "sft": lambda: sft,
        }
        for name, prepare in jobs.items():
            model.train(name == "sft")
            variant = "optimized" if optimized else "baseline"
            try:
                result = _measure(name, variant, args, prepare)
            except torch.cuda.OutOfMemoryError:
                result = {"workload": name, "variant": variant, "error": "CUDA OOM"}
            print(json.dumps(result), flush=True)
            model.zero_grad(set_to_none=True)
            if ids.is_cuda:
                torch.cuda.empty_cache()

    run_variant(False)
    run_variant(True)


def main() -> None:
    parser = argparse.ArgumentParser(description=benchmark.__doc__)
    parser.add_argument("command", choices=["bench"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    for key, default in (
        ("batch-size", 4),
        ("length", 128),
        ("fanout", 4),
        ("decode", 32),
        ("chunk-tokens", 64),
        ("warmup", 1),
        ("repeats", 3),
        ("checkpoint-every", 0),
    ):
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--liger", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.batch_size,
            args.length - 1,
            args.fanout,
            args.decode,
            args.chunk_tokens,
            args.repeats,
        )
        < 1
        or args.warmup < 0
    ):
        parser.error("Use positive sizes, length >=2 and warmup >=0")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(42)
    config = AutoConfig.from_pretrained(args.model)
    loader: Any = (
        AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    )
    model = loader.from_pretrained(
        args.model,
        attn_implementation="sdpa",
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    benchmark(model, args)


if __name__ == "__main__":
    main()
