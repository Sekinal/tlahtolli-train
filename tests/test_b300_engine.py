"""Unit tests for the frontier Blackwell B300/B200 engine helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    compute_wsd_decay_start,
    lr_schedule_multiplier,
    save_clean_bf16_checkpoint,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_wsd_schedule_warmup_stable_decay() -> None:
    total = 1000
    assert compute_wsd_decay_start(total, warmup_frac=0.04, decay_frac=0.15) == 850
    assert lr_schedule_multiplier(
        0, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1 / 40)
    assert lr_schedule_multiplier(
        39, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1.0)
    assert lr_schedule_multiplier(
        400, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1.0)
    assert lr_schedule_multiplier(
        849, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1.0)
    mid_decay = lr_schedule_multiplier(
        925, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15, min_ratio=0.1
    )
    assert 0.50 < mid_decay < 0.60
    end_decay = lr_schedule_multiplier(
        1000, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15, min_ratio=0.1
    )
    assert end_decay == pytest.approx(0.1)


def test_cosine_schedule_bounds() -> None:
    total = 100
    assert lr_schedule_multiplier(0, total, schedule="cosine", warmup_frac=0.05) == pytest.approx(
        0.2
    )
    assert lr_schedule_multiplier(4, total, schedule="cosine", warmup_frac=0.05) == pytest.approx(
        1.0
    )
    end = lr_schedule_multiplier(100, total, schedule="cosine", warmup_frac=0.05, min_ratio=0.1)
    assert end == pytest.approx(0.1)


@pytest.mark.torch
def test_fp32_master_optimizer_eliminates_bf16_sub_ulp_underflow() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn

    # At |w|=1.0, bf16 ULP is 7.8e-3 (half-ULP ~3.9e-3). A 1e-4 step is 100% lost in raw bf16!
    raw_mod = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    master_mod = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        raw_mod.weight.fill_(1.0)
        master_mod.weight.fill_(1.0)

    opt_raw, _ = build_frontier_optimizers(
        raw_mod, optimizer="adamw", lr=1e-4, weight_decay=0.0, fp32_master_weights=False
    )
    opt_fp32, _ = build_frontier_optimizers(
        master_mod, optimizer="adamw", lr=1e-4, weight_decay=0.0, fp32_master_weights=True
    )

    for _ in range(100):
        opt_raw.zero_grad()
        raw_mod.weight.grad = torch.ones_like(raw_mod.weight)
        opt_raw.step(max_grad_norm=100.0)

        opt_fp32.zero_grad()
        master_mod.weight.grad = torch.ones_like(master_mod.weight)
        opt_fp32.step(max_grad_norm=100.0)

    # Raw bf16 stayed stuck at 1.0; FP32 master accumulated 100 * 1e-4 = 0.01 -> moved cleanly!
    assert float(raw_mod.weight.float().mean().item()) == pytest.approx(1.0)
    assert float(master_mod.weight.float().mean().item()) < 0.995

    # Non-finite gradient must skip opt.step() without corrupting weights!
    before = master_mod.weight.detach().clone()
    master_mod.weight.grad = torch.full_like(master_mod.weight, float("nan"))
    gn = opt_fp32.step(max_grad_norm=1.0)
    assert not torch.isfinite(torch.tensor(gn))
    assert torch.equal(master_mod.weight, before)


@pytest.mark.torch
def test_save_clean_bf16_checkpoint_preserves_tied_fp32_and_use_cache(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn

    saved_sd: dict[str, Any] = {}
    saved_use_cache: list[bool] = []

    class _Cfg:
        use_cache = False

    class _TinyModel(nn.Module):  # pyright: ignore[reportUntypedBaseClass]
        def __init__(self) -> None:
            super().__init__()
            self.config = _Cfg()
            self.embed = nn.Embedding(16, 8).to(dtype=torch.bfloat16)
            self.lm_head = nn.Linear(8, 16, bias=False).to(dtype=torch.bfloat16)
            self.lm_head.weight = self.embed.weight
            self.a_log = nn.Parameter(torch.ones(4, dtype=torch.float32))

        def save_pretrained(
            self, out_dir: str, *, state_dict: dict[str, Any], safe_serialization: bool
        ) -> None:
            _ = (out_dir, safe_serialization)
            saved_sd.update(state_dict)
            saved_use_cache.append(self.config.use_cache)

    class _Tok:
        def save_pretrained(self, out_dir: str) -> None:
            _ = out_dir

    m = _TinyModel()
    save_clean_bf16_checkpoint(m, _Tok(), tmp_path / "ckpt")
    assert saved_use_cache == [True]
    assert m.config.use_cache is False
    assert saved_sd["a_log"].dtype == torch.float32
    assert saved_sd["embed.weight"].dtype == torch.bfloat16
    assert saved_sd["embed.weight"].untyped_storage().data_ptr() == (
        saved_sd["lm_head.weight"].untyped_storage().data_ptr()
    )
