"""Unit tests for 4B Frontier RL (CISPO, LUFFY gold policy shaping, Morph+MBR reward, Ceiling)."""

from __future__ import annotations

import pytest

from tlahtolli_train.eval_ceiling_4b import _select_mbr_candidate, _select_oracle_candidate
from tlahtolli_train.qwen4_gspo import RLPromptItem
from tlahtolli_train.qwen35_4b_frontier_rl import (
    compute_cispo_loss,
    compute_morph_mbr_group_rewards,
)
from tlahtolli_train.qwen35_4b_glm_ppo import (
    compute_gae_advantages_and_returns,
    compute_glm_ppo_loss,
    compute_token_level_pbrs_rewards,
)


def test_mbr_and_oracle_selectors() -> None:
    pytest.importorskip("sacrebleu")
    cands = [
        "Nimitztlazohtla miac.",
        "Nimitztlazohtla miac.",
        "Nimitztlazohtla miyak.",
        "Totalmente diferente español.",
    ]
    mbr = _select_mbr_candidate(cands)
    assert "Nimitztlazohtla" in mbr
    oracle = _select_oracle_candidate(cands, "Nimitztlazohtla miyak.", is_to_nah=True)
    assert oracle == "Nimitztlazohtla miyak."


def test_morph_mbr_reward_ranks_exact_nahuatl_above_corrupted() -> None:
    pytest.importorskip("sacrebleu")
    item = RLPromptItem(
        prompt_text="Traduce del español al náhuatl.\nTe quiero mucho.",
        src_text="Te quiero mucho.",
        reference="Nimitztlazohtla miac.",
        src_lang="es",
        tgt_lang="nah",
        variant="nhe",
        source_name="test",
    )
    cands = [
        "Nimitztlazohtla miac.",
        "Nimitztlasohtla miyak.",
        "Te quiero mucho.",
        "",
    ]
    res = compute_morph_mbr_group_rewards(cands, item=item, use_mbr_bonus=True)
    assert res[0]["total"] > res[1]["total"] > res[2]["total"] > res[3]["total"]
    assert res[3]["total"] == 0.0


def test_cispo_and_luffy_loss_gradients_finite() -> None:
    torch = pytest.importorskip("torch")
    cur_lp = torch.tensor(
        [[-0.5, -0.8, -1.2], [-3.0, -4.0, -2.5]],
        dtype=torch.float32,
        requires_grad=True,
    )
    old_lp = cur_lp.detach().clone()
    ref_lp = cur_lp.detach().clone() - 0.1
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    adv = torch.tensor([0.25, 0.60], dtype=torch.float32)
    off_mask = torch.tensor([False, True], dtype=torch.bool)

    loss, stats = compute_cispo_loss(
        cur_lp,
        old_lp,
        ref_lp,
        mask,
        adv,
        is_offpolicy_mask=off_mask,
        eps_low=0.15,
        eps_high=0.28,
        beta_kl=0.01,
        luffy_gamma=0.10,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert cur_lp.grad is not None
    assert torch.isfinite(cur_lp.grad).all()
    # Positive advantage on active tokens should push log_prob UP (negative gradient!)
    assert float(cur_lp.grad[0, 0].item()) < 0.0
    assert float(cur_lp.grad[1, 0].item()) < 0.0
    # Masked pad token must have zero gradient
    assert float(cur_lp.grad[1, 2].item()) == 0.0
    assert stats["kl_mean"] >= 0.0


def test_pbrs_telescopes_exactly_to_terminal_reward() -> None:
    class _DummyTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            vocab = {1: "Ni", 2: "mitz", 3: "tlazohtla", 4: " miac."}
            return "".join(vocab[i] for i in ids)

    item = RLPromptItem(
        prompt_text="Traduce.\nTe quiero mucho.",
        src_text="Te quiero mucho.",
        reference="Nimitztlazohtla miac.",
        src_lang="es",
        tgt_lang="nah",
        variant="nhe",
        source_name="test",
    )
    rews = compute_token_level_pbrs_rewards(
        _DummyTok(), [1, 2, 3, 4], item=item, terminal_reward=0.84, pbrs_scale=0.30
    )
    assert len(rews) == 4
    assert sum(rews) == pytest.approx(0.84, abs=1e-6)
    # Matching prefix tokens should receive positive shaping reward!
    assert rews[2] > 0.0


def test_glm_ppo_gae_and_icepop_loss() -> None:
    torch = pytest.importorskip("torch")
    rews = torch.tensor([[0.1, 0.2, 0.5, 0.0]], dtype=torch.float32)
    vals = torch.tensor([[0.4, 0.5, 0.6, 0.9]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    adv, ret = compute_gae_advantages_and_returns(rews, vals, mask, gamma=1.0, gae_lambda=0.95)
    assert float(adv[0, 3].item()) == 0.0
    assert float(ret[0, 3].item()) == 0.0
    # Terminal step t=2: delta_2 = 0.5 - 0.6 = -0.1, return_2 = 0.5
    assert float(ret[0, 2].item()) == pytest.approx(0.5, abs=1e-5)

    cur_lp = torch.tensor([[-0.5, -0.8, -1.0, -2.0]], dtype=torch.float32, requires_grad=True)
    # Make token 1 an extreme IcePop outlier (ratio = exp(2.0) = 7.39 > 2.0)!
    old_lp = torch.tensor([[-0.5, -2.8, -1.0, -2.0]], dtype=torch.float32)
    ref_lp = old_lp.clone()
    cur_v = torch.tensor([[0.45, 0.55, 0.55, 0.9]], dtype=torch.float32, requires_grad=True)
    a_loss, c_loss, st = compute_glm_ppo_loss(
        cur_lp, old_lp, ref_lp, cur_v, vals, adv, ret, mask, beta_kl=0.0, actor_enabled=True
    )
    (a_loss + c_loss).backward()
    assert torch.isfinite(a_loss)
    assert torch.isfinite(c_loss)
    assert st["icepop_drop"] > 0.2  # outlier token 1 masked by IcePop!
    assert cur_lp.grad is not None
    assert float(cur_lp.grad[0, 1].item()) == 0.0

