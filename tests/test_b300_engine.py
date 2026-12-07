"""Unit tests for the frontier Blackwell B300/B200 engine helpers."""

from __future__ import annotations

import pytest

from tlahtolli_train.b300_engine import lr_schedule_multiplier


def test_wsd_schedule_warmup_stable_decay() -> None:
    total = 1000
    # Warmup (first 40 steps)
    assert lr_schedule_multiplier(
        0, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1 / 40)
    assert lr_schedule_multiplier(
        39, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1.0)
    # Stable plateau (steps 40..849)
    assert lr_schedule_multiplier(
        400, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1.0)
    assert lr_schedule_multiplier(
        849, total, schedule="wsd", warmup_frac=0.04, decay_frac=0.15
    ) == pytest.approx(1.0)
    # Smooth cosine decay (steps 850..999)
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
