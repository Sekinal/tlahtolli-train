"""Unit tests for Stage-3 MoE GSPO RL (`qwen4_gspo.py`) & zero-memory π_ref adapter toggle."""

from __future__ import annotations

import math

import pytest

from tlahtolli_train.qwen4_gspo import (
    compute_dr_grpo_advantages,
    compute_gspo_sequence_loss,
    compute_translation_reward,
)


def test_reward_penalizes_untranslated_nahuatl_compounds() -> None:
    pytest.importorskip("sacrebleu")
    src = "Ketsalkoatl, ajakatlakatl, toltekayotlakatl uan tlamichtitlakatl"
    ref = "Quetzalcóatl, el hombre del viento, el artista y el pescador"

    good = compute_translation_reward(
        "Quetzalcóatl, el hombre del viento, el artesano y el pescador",
        src_text=src,
        reference=ref,
        src_lang="nah",
        tgt_lang="es",
        variant="nhe",
    )
    copied = compute_translation_reward(
        "La serpiente emplumada, el ajacatlakatl, el tolteca y el tlámichtitlakatl",
        src_text=src,
        reference=ref,
        src_lang="nah",
        tgt_lang="es",
        variant="nhe",
    )
    assert good["purity"] > copied["purity"] + 0.3
    assert good["total"] > copied["total"] + 0.2


def test_reward_penalizes_tl_leakage_in_t_dialect() -> None:
    pytest.importorskip("sacrebleu")
    src = "Todo lo que necesitas es carne, cebolla y un huevo."
    ref = "Nochi ten tikmonekiltia nakat, xonakat uan se piotet."

    clean_azz = compute_translation_reward(
        "Nochi ten tikmonekiltia nakat, xonakat uan se piotet.",
        src_text=src,
        reference=ref,
        src_lang="es",
        tgt_lang="nah",
        variant="azz",
    )
    tl_leaked = compute_translation_reward(
        "Nochi tlen moneki nacatl, xonacatl uan ce totoltetl.",
        src_text=src,
        reference=ref,
        src_lang="es",
        tgt_lang="nah",
        variant="azz",
    )
    assert clean_azz["purity"] > tl_leaked["purity"] + 0.35
    assert clean_azz["total"] > tl_leaked["total"] + 0.15


def test_reward_penalizes_repetition_and_think_leak() -> None:
    pytest.importorskip("sacrebleu")
    r_bad = compute_translation_reward(
        "<think>hmm</think>\npasta pasta pasta pasta pasta pasta",
        src_text="Necesitas pasta.",
        reference="Tikneki pasta.",
        src_lang="es",
        tgt_lang="nah",
        variant="nhe",
    )
    assert r_bad["format"] < 0.3


def test_dr_grpo_advantages_and_dapo_filter() -> None:
    # Group 1: zero variance (all 0.5) -> skipped; Group 2: non-zero variance -> kept
    rewards = [0.5, 0.5, 0.5, 0.5, 0.2, 0.4, 0.6, 0.8]
    advs, keep = compute_dr_grpo_advantages(rewards, group_size=4, min_reward_std=0.01)
    assert keep == [False, False, False, False, True, True, True, True]
    assert math.isclose(sum(advs[4:]), 0.0, abs_tol=1e-9)
    assert math.isclose(advs[4], -0.3, abs_tol=1e-9)
    assert math.isclose(advs[7], 0.3, abs_tol=1e-9)


@pytest.mark.torch
def test_gspo_sequence_loss_and_kl_properties() -> None:
    torch = pytest.importorskip("torch")

    old_lp = torch.tensor([[-1.0, -0.5, -0.2, -0.1], [-0.8, -0.6, -0.4, -0.2]])
    ref_lp = old_lp.clone()
    cur_lp = old_lp.clone().detach().requires_grad_(True)
    mask = torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    adv = torch.tensor([0.25, -0.25])

    loss, stats = compute_gspo_sequence_loss(
        cur_lp, old_lp, ref_lp, mask, adv, eps_low=3e-4, eps_high=5e-4, beta_kl=0.02
    )
    assert math.isclose(stats["kl_mean"], 0.0, abs_tol=1e-6)
    assert math.isclose(stats["ratio_mean"], 1.0, abs_tol=1e-6)
    assert stats["clip_frac"] == 0.0
    loss.backward()
    assert cur_lp.grad is not None
    assert torch.isfinite(cur_lp.grad).all()
    # Prompt/pad positions (mask==0) must receive zero gradient
    assert float(cur_lp.grad[0, 0].abs().item()) == 0.0
    assert float(cur_lp.grad[1, 3].abs().item()) == 0.0


@pytest.mark.torch
def test_disable_qwen4_rslora_exact_ref_toggle() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from tlahtolli_train.qwen4_engine import disable_qwen4_rslora, get_rslora_classes

    linear_cls, _ = get_rslora_classes()
    base = nn.Linear(16, 12, bias=False)
    x = torch.randn(3, 16)
    with torch.no_grad():
        base_y = base(x).clone()

    wrapped = linear_cls(base, r=4, alpha=8.0)
    with torch.no_grad():
        wrapped.lora_B.fill_(0.5)
        adapted_y = wrapped(x).clone()
    assert not torch.allclose(base_y, adapted_y)

    with disable_qwen4_rslora(wrapped), torch.no_grad():
        ref_y = wrapped(x).clone()
    assert torch.allclose(ref_y, base_y, atol=1e-6)

    with torch.no_grad():
        restored_y = wrapped(x).clone()
    assert torch.allclose(restored_y, adapted_y, atol=1e-6)


def test_r1_think_rollout_scoring() -> None:
    pytest.importorskip("sacrebleu")
    from tlahtolli_train.qwen4_superbatch_gspo import score_r1_rollout

    unclosed = score_r1_rollout(
        "Let me analyze ajaka-tlakatl...",
        src_text="ajakatlakatl",
        reference="el hombre del viento",
        src_lang="nah",
        tgt_lang="es",
        variant="nhe",
        reasoning_effort="low",
    )
    assert unclosed["total"] == 0.0

    closed = score_r1_rollout(
        "ajaka = viento, tlakatl = hombre.\n</think>\nel hombre del viento",
        src_text="ajakatlakatl",
        reference="el hombre del viento",
        src_lang="nah",
        tgt_lang="es",
        variant="nhe",
        reasoning_effort="low",
    )
    assert closed["total"] > 0.90
