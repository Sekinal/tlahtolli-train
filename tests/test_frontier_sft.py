"""Unit tests for Stage-2 Frontier SFT tokenization, bucketing, and DFT/CE loss."""

from __future__ import annotations

from typing import Any

import pytest

from tlahtolli_train.frontier_sft import (
    _is_clean_replay_turn,
    build_bucketed_batches,
    compute_sample_balanced_sft_loss,
    tokenize_sft_examples,
)


class _WordTokenizer:
    eos_token_id = 999

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        return f"<U> {msgs[0]['content']} <A>"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [10 + (abs(hash(tok)) % 500) for tok in text.split()]


def test_tokenize_sft_examples_exact_masking_and_truncation_drop() -> None:
    tok = _WordTokenizer()
    assert tokenize_sft_examples([], tok) == ([], 0)

    msgs: list[list[dict[str, str]]] = [
        [
            {"role": "user", "content": "Traduce al náhuatl\nBuenos días amigo"},
            {"role": "assistant", "content": "Kwalli tonalli noikniw"},
        ],
        [
            {"role": "user", "content": " ".join(["x"] * 50)},
            {"role": "assistant", "content": " ".join(["y"] * 50)},
        ],
    ]
    examples, total_asst = tokenize_sft_examples(msgs, tok, max_seq_len=32)
    assert len(examples) == 1  # Second example > 32 tokens dropped cleanly (never missing EOS!)
    ids, labels = examples[0]
    assert ids[-1] == 999
    assert labels[-1] == 999
    assert total_asst == 4  # 3 answer tokens + 1 EOS
    assert sum(1 for y in labels if y != -100) == 4
    assert all(y == -100 for y in labels[:-4])


def test_is_clean_replay_turn_filters_refusals_and_long_turns() -> None:
    assert _is_clean_replay_turn("¿Qué es un volcán en México?", "Es una abertura terrestre.")
    assert not _is_clean_replay_turn(
        "¿Qué eres tú?", "Como modelo de lenguaje no tengo sentimientos."
    )
    assert not _is_clean_replay_turn("Explain gravity", " ".join(["word"] * 90), max_asst_words=80)


@pytest.mark.torch
def test_bucketed_batches_sdpa_safe_and_loss_modes() -> None:
    torch = pytest.importorskip("torch")
    ex = [([1, 2, 3, 4, 5, 6, 7, 8], [-100, -100, -100, -100, 5, 6, 7, 8])] * 5
    batches = build_bucketed_batches(
        ex, pad_id=0, bs_scale=0.1, drop_last=False, pad_to_fixed_bs=True
    )
    assert len(batches) == 1
    _x, y, m, n_real = batches[0]
    assert n_real == 5
    # Every row (including padded dummy rows if any) must have >=1 attended token for SDPA safety
    assert (m.sum(dim=1) >= 1).all()
    assert (y[n_real:] == -100).all()

    torch.manual_seed(0)
    hidden = torch.randn(2, 10, 16, requires_grad=True)
    lm_w = torch.randn(32, 16, requires_grad=True)
    labels = torch.full((2, 10), -100, dtype=torch.long)
    labels[0, 5:9] = torch.tensor([1, 2, 3, 4])
    labels[1, 7:10] = torch.tensor([5, 6, 7])

    for mode in ("ce", "dft", "dft_smooth"):
        loss = compute_sample_balanced_sft_loss(
            hidden, lm_w, labels, loss_type=mode, sample_balanced=True, chunk_tokens=2
        )
        assert torch.isfinite(loss)
        assert loss.item() > 0.0

    # Empty valid batch must return finite zero loss with grad graph intact
    all_masked = torch.full((2, 10), -100, dtype=torch.long)
    z = compute_sample_balanced_sft_loss(hidden, lm_w, all_masked, loss_type="ce")
    assert z.item() == 0.0
    assert z.requires_grad

    bad_mode: Any = "invalid_loss"
    with pytest.raises(ValueError, match="Unknown loss_type"):
        compute_sample_balanced_sft_loss(hidden, lm_w, labels, loss_type=bad_mode)
