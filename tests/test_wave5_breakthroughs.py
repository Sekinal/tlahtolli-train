"""Wave-5 invariants, with real LeakGuard, SacreBLEU and CPU Qwen3.5 gradients."""

from __future__ import annotations

import json
import random
from collections import Counter
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import polars as pl
import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from tlahtolli_train.leakguard_v4 import LeakGuardV4

if not TYPE_CHECKING:
    pytest.importorskip("torch")
    pytest.importorskip("sacrebleu")

import torch

from tlahtolli_train import frontier_stack as fs
from tlahtolli_train import qwen35_4b_verified_fork_simpo as fork
from tlahtolli_train import v5_balanced_en_nlv as v5
from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora
from tlahtolli_train.qwen35_4b_think_coldstart import Pair

NAH = "Naman nikchiwa se yankuik tlapowali ipan weyi altepetl."
EN = "Today I write a new story in the big city."
ES = "Hoy escribo una nueva historia en la gran ciudad."
DEV = "We cannot allow this evaluation sentence into training."
TEST = "Nochipa nikitta ome kuawitl ipan se weyi kali."
CONTRAST = "Esta oración de contraste se queda fuera del entrenamiento."


@pytest.fixture
def guard(tmp_path: Path) -> LeakGuardV4:
    bench = tmp_path / "bench.json"
    contrasts = tmp_path / "key.jsonl"
    bench.write_text(
        json.dumps(
            {
                "fake_dev_en_to_nah": [{"src": DEV, "tgt": "blocked dev answer"}],
                "fake_test_es_to_nah": [{"src": "blocked test source", "tgt": TEST}],
            }
        )
    )
    contrasts.write_text(
        json.dumps(
            {
                k: {"es_text": CONTRAST, "nah_text": "locked phrase"}
                for k in ("reference", "same_es_row", "changed_es_row")
            }
        )
    )
    return v5.load_guard(bench, contrasts)


def test_human_provenance_and_leakage(guard: LeakGuardV4) -> None:
    def gold(src: str, tgt: str) -> v5.Row:
        return next(v5.sft_rows(Pair(src, tgt, "es", "nah", "azz"), synthetic=False))

    ok = gold(ES, NAH)
    rows = [
        ok,
        gold(DEV.upper(), NAH),
        gold(ES, TEST),
        gold(CONTRAST, NAH),
        gold(ES, "locked phrase"),
        gold(ES, DEV.replace("sentence", "sentences")),
        dict(gold("texto nuevo", NAH), target_is_synthetic=True),
        dict(gold("otro texto", NAH), task="mt_silver_to_nah"),
    ]
    pairs = v5.gold_pairs(rows, guard)
    assert pairs == [Pair(ES, NAH, "es", "nah", "azz")]
    mono: list[v5.Row] = [{"variant": "nhe", "nah_text": NAH, "orthography": "inali"}]
    mono.extend(
        [
            dict(mono[0], nah_text=TEST),
            dict(mono[0], is_synthetic=True),
            dict(mono[0], nah_text="too short"),
            dict(mono[0], source="synthetic"),
        ]
    )
    assert v5.targets(mono, [], guard) == [("nhe", NAH)]
    with pytest.raises(ValueError, match="Unverified"):
        list(v5.validate_sft([dict(ok, target_is_synthetic=True)], pairs, set(), guard))
    with pytest.raises(ValueError, match="Unverified"):
        list(v5.validate_sft([gold(ES, "model invented answer")], pairs, set(), guard))


def test_backtranslate_only_sources_and_check_after_generation(guard: LeakGuardV4) -> None:
    tok = Mock(eos_token_id=2, all_special_ids=[2])
    tok.return_value = {"input_ids": [8]}
    tok.decode.side_effect = [EN, ES, DEV, CONTRAST]
    gen = Mock()
    gen.generate.return_value = [[10, 2], [11, 2]]
    pairs = v5.bt_pairs([("nhe", NAH)], gen, tok, guard)
    assert [(p.src, p.src_lang, p.tgt) for p in pairs] == [(EN, "en", NAH), (ES, "es", NAH)]
    assert not v5.bt_pairs([("nhe", NAH)], gen, tok, guard)
    rows = [r for p in pairs for r in v5.sft_rows(p, synthetic=True)]
    assert len(rows) == 4
    assert "ortografía: inali" in rows[3]["messages"][0]["content"]
    assert "inali orthography" in rows[1]["messages"][0]["content"]
    frame = pl.DataFrame(rows, schema=v5.SCHEMA)
    assert frame.select(list(v5.SFT_SCHEMA)).schema == v5.SFT_SCHEMA
    assert list(v5.validate_sft(frame.to_dicts(), [], {("nhe", NAH)}, guard)) == rows
    for r in rows:
        assert r["messages"][1]["content"] == NAH
        assert r["source_is_synthetic"]
        assert not r["target_is_synthetic"]
        assert r["weight"] == 0.7
    with pytest.raises(ValueError, match="Unverified"):
        list(v5.validate_sft(rows, [], set(), guard))
    with pytest.raises(ValueError, match="Only ES/EN"):
        list(v5.sft_rows(Pair(NAH, EN, "nah", "en", "nhe"), synthetic=True))
    qe = Mock(return_value=torch.tensor([0.9, 0.7, 0.75, 0.84], dtype=torch.float64))
    assert v5.qe_filter(pairs, qe) == pairs[:1]


def test_integrity_and_selection() -> None:
    for hyp in (NAH, NAH.lower(), "Short", EN + " 14", EN + " Alice"):
        assert not v5.integrity(NAH, hyp)
    assert not v5.integrity(NAH + " Pablo", EN)
    pool = [(v, t) for v in ("nhe", "nlv") for t in (NAH, NAH.lower(), "In ce conetl")]
    selected = v5.select_targets(pool, 1, random.Random(42))
    assert len(selected) == 2
    assert v5.inali(selected[0][1])
    assert len({v5.key(t) for _, t in selected}) == 2
    replay = v5.replay([Pair(ES, NAH, "es", "nah", v) for v in v5.VARS], 4, random.Random(42))
    assert sum(r["variant"] == "azz" for r in replay) <= 0.35 * len(replay)
    assert all(r["weight"] == 1 and not r["source_is_synthetic"] for r in replay)


def test_balanced_with_missing_cell_and_disjoint_holdout() -> None:
    gold = []
    for v in v5.VARS:
        for lang in ("es", "en"):
            if v == "nlv" and lang == "en":
                continue
            for char in "abcdefghijklmnop":
                src, tgt = f"source {v} {lang} {char}", f"answer {v} {lang} {char}"
                gold.extend((Pair(src, tgt, lang, "nah", v), Pair(tgt, src, "nah", lang, v)))
    train, val = fork.split_pairs(gold, 4, 2, 42)
    assert len(train) == 32
    assert len(val) == 16
    assert {k for p in train for k in p.dedup_keys()}.isdisjoint(
        k for p in val for k in p.dedup_keys()
    )
    assert Counter(p.variant for p in train) == dict.fromkeys(v5.VARS, 8)
    assert Counter(p.src_lang for p in train) == {"nah": 16, "es": 8, "en": 8}
    assert Counter(p.tgt_lang for p in train) == {"nah": 16, "es": 8, "en": 8}


def test_first_divergence() -> None:
    assert fork.first_divergence([3, 4, 5, 2], [3, 4, 7, 2]) == 2
    assert fork.first_divergence([3, 4, 5, 2], [3, 4, 2]) == 2
    assert fork.first_divergence([3], [4]) == 0
    assert fork.first_divergence([3, 4], [3, 4]) is None
    assert fork.first_divergence([3], [3, 4]) is None


def test_one_forced_token_then_student_only(guard: LeakGuardV4) -> None:
    tok = Mock(eos_token_id=2, all_special_ids=[2])
    texts = {
        (4, 5, 6): "Today the fish swim very far across the lake.",
        (4, 7, 8): EN,
        (4, 7, 9): "Today I write a new story in my city.",
        (4, 7, 10): "Today the fish float very far across the lake.",
    }
    tok.decode.side_effect = lambda ids, **_kw: texts[tuple(ids)]
    pair = Pair(NAH, EN, "nah", "en", "nhe")
    args = ([pair], [[11, 12]], [[4, 5, 6, 2]], [[[4, 7, 8, 2]]], tok, guard)
    judge = Mock(return_value=torch.tensor([1.0, 2.0]))
    assert not fork.winners(*args, judge)
    judge.return_value = torch.tensor([2.0, 1.0])
    choices = fork.winners(*args, judge)
    assert len(choices) == 1
    gen = Mock()
    gen.generate.return_value = [[9, 2]]
    (row,) = fork.verify(choices, gen, tok, guard)
    gen.generate.assert_called_once_with([[11, 12, 4, 7]], 159, temperature=0.0)
    assert row["prefix_ids"] == [4]
    assert (row["good_token"], row["bad_token"]) == (7, 5)
    assert row["good_continuation_ids"] == [9, 2]
    assert row["bad_continuation_ids"] == [6, 2]
    assert row["human_ref"] == EN
    assert 3 <= row["delta_chrf"] < row["proposal_delta_chrf"]
    gen.generate.return_value = [[10, 2]]
    assert not fork.verify(choices, gen, tok, guard)


def test_gain_boundaries(monkeypatch: pytest.MonkeyPatch, guard: LeakGuardV4) -> None:
    pair = Pair(NAH, EN, "nah", "en", "nhe")
    monkeypatch.setattr(fork, "score", lambda text, _ref: 13.0 if text == EN else 10.0)
    assert fork.gain(pair, "bad", EN, 3.0, guard) == 3
    assert fork.gain(pair, "bad", EN, 3.001, guard) is None
    assert fork.gain(pair, "bad", EN, 5.0, guard) is None


def tiny(monkeypatch: pytest.MonkeyPatch) -> Any:
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    for name in (
        "FusedRMSNormGated",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ):
        monkeypatch.setattr(hf, name, None)
    cfg = hf.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        intermediate_size=64,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 0]},
        pad_token_id=0,
        eos_token_id=2,
    )
    torch.manual_seed(7)
    model = hf.Qwen3_5ForCausalLM(cfg).float().train()
    fs.patch_gdn(model, require_triton=False)
    apply_4b_rslora(model, r=16, alpha=32)
    fs.tune_training(model, checkpoint_every=1)
    return model


@pytest.mark.parametrize("pair_only", [False, True])
def test_exact_objective_and_adapter_gradients(
    monkeypatch: pytest.MonkeyPatch, *, pair_only: bool
) -> None:
    model = tiny(monkeypatch)
    item = fork.Fork([3, 4, 10], [5, 7, 9, 2], [5, 6, 2], [13, 14, 15, 16, 2], 1)
    actual = fork.fork_loss(model, [item], pair_only=pair_only)

    # Independent full-vocabulary forward. Check the actual two logits at
    # the shared context, all completion tokens including EOS, and human CE.
    def reference(y: list[int]) -> tuple[Any, Any]:
        logits = model(input_ids=torch.tensor([item.prompt + y]), use_cache=False).logits
        logits = logits[0, len(item.prompt) - 1 : -1]
        return logits, torch.nn.functional.cross_entropy(logits, torch.tensor(y))

    logits, ce_good = reference(item.good)
    _, ce_bad = reference(item.bad)
    _, ce_human = reference(item.human)
    softplus = torch.nn.functional.softplus
    margin = softplus(0.5 - (logits[1, 7] - logits[1, 6]))
    pair = softplus(0.5 - 2 * (ce_bad - ce_good))
    expected = (0.8 * pair if pair_only else 0.5 * margin + 0.3 * pair) + 0.2 * ce_human
    torch.testing.assert_close(actual, expected)
    params = [p for p in model.parameters() if p.requires_grad]
    expected_grads = torch.autograd.grad(expected, params)
    actual.backward()
    for p, g in zip(params, expected_grads, strict=True):
        torch.testing.assert_close(p.grad, g, atol=2e-5, rtol=2e-4)
    assert any(p.grad.abs().sum() > 0 for p in params)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    ce = v5.sft_loss(model, [((item.prompt, item.human), 1.0), ((item.prompt, item.human), 0.7)])
    torch.testing.assert_close(ce, ce_human * 0.85)


def test_disentangle_nhe_ortho_keeps_default_pure_inali() -> None:
    inali_nhe = Pair(
        "El agua es muy buena.",
        "Ni atl tlauel kwali wan xiwitl kenihkatsa onka.",
        "es",
        "nah",
        "nhe",
    )
    ack_nhe = Pair(
        "El hombre fue al pueblo.",
        "Nopa tlacatl yajqui ipan altepetl huan quicojqui cintli.",
        "es",
        "nah",
        "nhe",
    )
    inali_rows = list(v5.sft_rows(inali_nhe, synthetic=False, disentangle_nhe_ortho=True))
    ack_rows = list(v5.sft_rows(ack_nhe, synthetic=False, disentangle_nhe_ortho=True))
    assert len(inali_rows) == 2
    assert "ortografía:" not in inali_rows[0]["messages"][0]["content"]
    assert "ortografía: inali" in inali_rows[1]["messages"][0]["content"]
    assert len(ack_rows) == 1
    assert "ortografía: " in ack_rows[0]["messages"][0]["content"]
    assert ack_rows[0]["messages"][1]["content"] == ack_nhe.tgt
    assert ack_rows[0]["target_is_synthetic"] is False


def test_kl_sdoa_zero_anchor_at_init_and_exact_distill_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tlahtolli_train import qwen35_4b_kl_surgical_inali as kls

    model = tiny(monkeypatch)
    # 1. Anchor item (same prompt, ce_weight=0, kl_weight=1) has ZERO KL at LoRA init!
    anchor = kls.KLItem([3, 4, 10], [3, 4, 10], [5, 7, 2], ce_weight=0.0, kl_weight=1.0)
    loss_anchor = kls.kl_sdoa_loss(model, [anchor])
    torch.testing.assert_close(loss_anchor, torch.tensor(0.0), atol=1e-5, rtol=1e-4)

    # 2. Context-distill item (student_prompt != teacher_prompt) produces exact 0.5 CE + 0.5 KL!
    distill = kls.KLItem([3, 4, 10], [3, 8, 9, 10], [5, 7, 2], ce_weight=0.5, kl_weight=0.5)
    actual = kls.kl_sdoa_loss(model, [distill])
    with torch.no_grad(), kls.adapters_disabled(model):
        t_logits = model(input_ids=torch.tensor([distill.teacher_prompt + distill.target])).logits
        t_logits = t_logits[0, len(distill.teacher_prompt) - 1 : -1].float()
        t_logp = torch.nn.functional.log_softmax(t_logits, dim=-1)
    s_logits = model(input_ids=torch.tensor([distill.student_prompt + distill.target])).logits
    s_logits = s_logits[0, len(distill.student_prompt) - 1 : -1].float()
    s_logp = torch.nn.functional.log_softmax(s_logits, dim=-1)
    ce_ref = torch.nn.functional.cross_entropy(s_logits, torch.tensor(distill.target))
    kl_ref = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()
    expected = 0.5 * ce_ref + 0.5 * kl_ref
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    actual.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
