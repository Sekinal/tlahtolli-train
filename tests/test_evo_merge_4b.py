"""Offline regression tests using real Qwen3.5, safetensors and compact decoding."""

from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

torch = pytest.importorskip("torch")

from tlahtolli_train import evo_merge_4b as evo  # noqa: E402

TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 8


def test_hybrid_groups_and_evolving_boundaries() -> None:
    space = evo.Space(6, 32, True, "dare", "evolve")
    genes = space.encode(np.full((10, 6), 1 / 6))
    assert space.decode(genes).cuts == (8, 16, 24)
    genes[-5:] = [0, 0.5, 1, 0.5, 1]
    g = space.decode(genes)
    assert g.cuts == (5, 16, 27)
    assert g.consensus
    assert g.density == pytest.approx(0.55)
    for key, expected in [
        ("model.language_model.embed_tokens.weight", 0),
        ("model.language_model.layers.4.linear_attn.norm.weight", 1),
        ("model.layers.5.mlp.gate_proj.weight", 3),
        ("language_model.layers.7.self_attn.k_proj.weight", 4),
        ("layers.31.input_layernorm.weight", 8),
        ("model.language_model.norm.weight", 9),
        ("lm_head.weight", 9),
    ]:
        assert evo.block_index(key, TYPES, g.cuts) == expected


def test_task_vector_and_ties() -> None:
    base = torch.tensor([1.0, 2.0, 3.0, 4.0])
    deltas = torch.tensor([[1.0, -3.0, 2.0, 4.0], [-1.0, 2.0, 4.0, -5.0], [0.0, -1.0, -3.0, 1.0]])
    saved = deltas.clone()
    rng = torch.Generator()
    result = evo.merge_tensor(base, deltas, [0.5, -1.0, 0.25], evo.Genome([], scale=2), rng)
    torch.testing.assert_close(result, base + deltas[0] - 2 * deltas[1] + 0.5 * deltas[2])
    # Exact vote tie, negative majority, positive majority, exact vote tie.
    result = evo.merge_tensor(base, deltas, [1.0] * 3, evo.Genome([], consensus=True), rng)
    torch.testing.assert_close(result, base + torch.tensor([0.0, -2.0, 3.0, 0.0]))
    result = evo.merge_tensor(
        base, deltas[:2], [1.0, 1.0], evo.Genome([], trim="ties", density=0.5, consensus=True), rng
    )
    torch.testing.assert_close(result, base + torch.tensor([0.0, -3.0, 4.0, -5.0]))
    torch.testing.assert_close(deltas, saved)


def test_dare_rescaling_repeatability() -> None:
    base = torch.zeros(512)
    g = evo.Genome([], trim="dare", density=0.25)

    def apply() -> Any:
        return evo.merge_tensor(
            base, torch.ones(1, 512), [1.0], g, torch.Generator().manual_seed(13)
        )

    result = apply()
    assert set(result.tolist()) == {0.0, 4.0}
    torch.testing.assert_close(apply(), result)


def _suite(size: int) -> evo.Suite:
    return {
        f"split{k}_dev_{'es_to_nah' if k % 2 else 'nah_to_es'}": [
            {
                "src": f"source {k} {i}",
                "tgt": f"translation {k} {i}",
                "src_lang": "es" if k % 2 else "nah",
                "tgt_lang": "nah" if k % 2 else "es",
            }
            for i in range(size)
        ]
        for k in range(14)
    }


def test_only_dev_decoded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "mixed.json"
    dev = _suite(20)
    locked = {"locked_test_es_to_nah": [{"src": 'locked ] " [', "nested": [[3]]}]}
    path.write_text(json.dumps({**locked, **dev}, indent=2))
    original = json.JSONDecoder.raw_decode

    def watch(self: Any, s: str, idx: int = 0) -> tuple[Any, int]:
        obj, end = original(self, s, idx)
        if isinstance(obj, list):
            assert "locked" not in s[idx:end]
        return obj, end

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", watch)
    assert evo.load_dev(path) == dev
    with pytest.raises(AssertionError, match="non-dev"):
        evo.partition({**dev, "locked_test_es_to_nah": []}, 10, 1)
    path.write_text('{"malformed_dev_test_es_to_nah": []}')
    with pytest.raises(AssertionError, match="non-dev"):
        evo.load_dev(path)


def test_stratified_guard_excludes_reversed_and_duplicate_sides() -> None:
    dev = _suite(20)
    a, b = list(dev)[:2]
    dev[a][1]["src"] = dev[b][0]["tgt"].upper() + "!"
    dev[a][3]["tgt"] = dev[b][4]["src"]
    parts = evo.partition(dev, 10, 42)
    assert sum(map(len, parts.screen.values())) == 140
    assert parts.validation[a] == list(range(5, 20, 2))
    for k in dev:
        assert parts.screen[k] == list(range(0, 20, 2))
        assert set(parts.screen[k]).isdisjoint(parts.validation[k])
        assert len(parts.full[k]) == 20


def test_split_macro_and_inali_scoring() -> None:
    pytest.importorskip("sacrebleu")
    dev = _suite(2)
    reverse, forward, _, second = list(dev)[:4]
    dev = {reverse: dev[reverse][:1], forward: dev[forward][:1], second: dev[second]}
    dev[forward][0]["tgt"] = "cualli tlacatl"
    tokenizer = Mock(return_value={"input_ids": [[1], [2]]})
    evaluator = evo.Evaluator(None, tokenizer, dev, 4, 10)
    predictions = {
        reverse: {0: dev[reverse][0]["tgt"]},
        forward: {0: "kwalli tlakatl"},
        second: {0: "", 1: ""},
    }
    indices = {k: list(range(len(rows))) for k, rows in dev.items()}
    result = evaluator.score(indices, predictions, behavior=True)
    assert result.scores.from_nah == pytest.approx(100)
    assert result.scores.to_nah_inali == pytest.approx(50)
    assert 0 < result.scores.to_nah < 50
    assert result.behavior == pytest.approx([100, 2 * result.scores.to_nah, 0, 0])


def test_attraction_avoids_clone_and_handles_flat_scores() -> None:
    rng = np.random.default_rng(123)
    scores = np.array([[90.0, 0.0], [90.0, 0.0], [0.0, 70.0]])
    pairs = [evo.pair(scores, rng) for _ in range(100)]
    assert all(2 in p and p[0] != p[1] for p in pairs)
    assert {a for a, _ in pairs} == {0, 1, 2}
    a, b = evo.pair(np.zeros((4, 7)), rng)
    assert a != b


def test_non_dominated_sort_and_crowding() -> None:
    scores = np.array(
        [
            [4.0, 0.0, 1.0],
            [2.0, 2.0, 1.0],
            [0.0, 4.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 3.0],
        ]
    )
    assert evo.non_dominated_sort(scores) == [[0, 1, 2, 5], [3], [4]]
    np.testing.assert_allclose(evo.crowding_distance(scores[:3]), [np.inf, 2, np.inf])
    assert evo.non_dominated_sort(np.ones((4, 3))) == [[0, 1, 2, 3]]
    np.testing.assert_array_equal(evo.crowding_distance(np.ones((4, 3))), np.zeros(4))


@pytest.mark.parametrize("algo", ["nsga2", "cmaes"])
def test_search_archive_and_genealogy(algo: str) -> None:
    args = argparse.Namespace(
        population=6, generations=4, algo=algo, seed=112, objective="from_nah", to_weight=0.5
    )
    history: list[evo.Candidate] = []

    def evaluate(g: evo.Genome) -> evo.Evaluation:
        x = g.weights[0][0]
        return evo.Evaluation(evo.Scores(x, 1 - x, 1.0), {}, [abs(x), abs(1 - x)])

    archive = evo.search(evo.Space(2, 32, True, "none", "off"), args, evaluate, history.append)
    assert len(history) == len(archive) == 24
    for c in history[6:]:
        assert len(c.parents) == (2 if algo == "nsga2" else 3)
        assert all(p // 6 < c.generation for p in c.parents)
    weighted = evo.shortlist(archive, 1, "all", to_weight=0.1)
    assert weighted[0].screen.scores.from_nah == max(c.screen.scores.from_nah for c in archive)
    promoted = evo.shortlist(archive, 3, "all")
    for role in evo.ROLES:
        assert max(c.screen.scores.scalar(role) for c in promoted) == max(
            c.screen.scores.scalar(role) for c in archive
        )


def test_cmaes_adapts_to_quadratic() -> None:
    rng = np.random.default_rng(7)
    strategy = evo.CMAES(np.full(5, 0.5), 12)
    for _ in range(55):
        samples = strategy.ask(rng)
        strategy.tell((-np.sum((samples - 0.7) ** 2, axis=1)).tolist())
    np.testing.assert_allclose(strategy.mean, np.full(5, 0.7), atol=0.02)
    assert not np.allclose(strategy.cov, np.diag(strategy.cov.diagonal()))


def _tiny(monkeypatch: pytest.MonkeyPatch) -> Any:
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    monkeypatch.setattr(hf, "FusedRMSNormGated", None)
    config = hf.Qwen3_5Config(
        tie_word_embeddings=True,
        text_config={
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "layer_types": TYPES,
            "tie_word_embeddings": True,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [1, 1, 0],
            },
            "pad_token_id": 0,
            "eos_token_id": 2,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    )
    return hf.Qwen3_5ForConditionalGeneration(config).eval()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_resident_merge_no_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    model = _tiny(monkeypatch).to(device)
    vision = model.model.visual.patch_embed.proj.weight.detach().clone()
    enc = model.model.language_model
    norm = enc.norm.weight.detach().clone()
    embed = enc.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        enc.norm.weight.add_(0.25)
        enc.embed_tokens.weight.add_(0.5)
        enc.save_pretrained(tmp_path)
        enc.norm.weight.copy_(norm)
        enc.embed_tokens.weight.copy_(embed)
    engine = evo.DeltaEngine(model, [str(tmp_path)], 7)
    (tmp_path / "model.safetensors").unlink()
    g = evo.Genome([[1.0]] + [[0.0]] * 8 + [[0.25]], scale=2.0)
    engine.apply(g)
    engine.apply(evo.Genome([[0.0]] * 10))
    torch.testing.assert_close(enc.norm.weight, norm)
    engine.apply(g)
    torch.testing.assert_close(enc.norm.weight, norm + 0.125)
    torch.testing.assert_close(model.lm_head.weight, embed + 1)
    assert enc.embed_tokens.weight is model.lm_head.weight
    torch.testing.assert_close(model.model.visual.patch_embed.proj.weight, vision)


def test_cli_cpu_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sacrebleu")
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        base, specialist, output = (tmp_path / n for n in ("base", "specialist", "run"))
        model = _tiny(monkeypatch)
        model.save_pretrained(base)
        raw = Tokenizer(
            WordLevel({"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "translate": 3}, unk_token="[UNK]")
        )
        raw.pre_tokenizer = Whitespace()
        tok = hf.PreTrainedTokenizerFast(
            tokenizer_object=raw,
            pad_token="[PAD]",
            unk_token="[UNK]",
            eos_token="[EOS]",
            chat_template="{{ 'translate ' + messages[0]['content'] }}",
        )
        tok.save_pretrained(base)
        with torch.no_grad():
            model.model.language_model.norm.weight.add_(0.125)
        model.save_pretrained(specialist)
        bench = tmp_path / "bench.json"
        bench.write_text(json.dumps({**_suite(4), "locked_test_x": [{}]}))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evo",
                "--base",
                str(base),
                "--specialists",
                str(specialist),
                str(base),
                "--benchmarks",
                str(bench),
                "--output-dir",
                str(output),
                "--device",
                "cpu",
                "--generations",
                "1",
                "--population",
                "2",
                "--per-split",
                "1",
                "--top-k",
                "1",
                "--max-new-tokens",
                "2",
            ],
        )
        evo.main()
        result = json.loads((output / "promotion.json").read_text())
        assert set(result["champions"]) == set(evo.ROLES)
        row = result["results"][0]
        assert sum(s["n"] for s in row["validation_splits"].values()) == 28
        assert sum(s["n"] for s in row["full_dev_splits"].values()) == 56
        path = output / row["checkpoint"]
        assert (path / "model.safetensors").is_file()
        restored = hf.AutoModelForImageTextToText.from_pretrained(path)
        assert restored.lm_head.weight is restored.model.language_model.embed_tokens.weight
        assert hf.AutoTokenizer.from_pretrained(path).eos_token_id == 2
        history = [json.loads(s) for s in (output / "genealogy.jsonl").read_text().splitlines()]
        assert len(history) == 2
        assert len(history[0]["screen"]["behavior"]) == 14
        assert json.loads((output / "pareto.json").read_text())["shortlist"] == [row["uid"]]
        expected = model.model.language_model.norm.weight - 0.125 * row["uid"]
        torch.testing.assert_close(restored.model.language_model.norm.weight, expected)
    finally:
        torch.set_num_threads(original_threads)
