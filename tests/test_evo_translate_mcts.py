"""Offline inference tests, including full tiny Qwen checkpoints and learned heads."""

from __future__ import annotations

import io
import json
from importlib import import_module
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

torch = pytest.importorskip("torch")
pytest.importorskip("sacrebleu")
evo = import_module("tlahtolli_train.evo_translate_mcts")

FWD = {
    "src": "Buenos días",
    "src_lang": "es",
    "tgt_lang": "nah",
    "variant": "nhe",
    "tgt": "gold forward",
}
REV = {
    "src": "Cualli",
    "src_lang": "nah",
    "tgt_lang": "es",
    "variant": "nhe",
    "tgt": "gold reverse",
}


def _population() -> Any:
    return evo.Population(evo.Source("small_dev_es_to_nah", 0, "Buenos días", "es", "nah", "nhe"))


def test_complementary_parent_groups() -> None:
    p = _population()
    texts = [
        "cualli tonalli",
        "cualli tonalli!",
        "cualli tonalli.",
        "cualli tonalli?",
        "nimitztlazohtla",
        "xinemi yolik",
    ]
    for i, text in enumerate(texts):
        p.add(text, 0, "seed")
        p.drafts[text].qe = 1 - i * 0.001
        p.drafts[text].logp = -0.01 if i >= 4 else -0.02
    p.add(" cualli tonalli ", 1, "copy")
    p.add("", 1, "empty")
    groups = evo.parent_groups(p, 1)
    assert groups[0][0] == texts[0]
    assert set(texts[4:]) <= set(groups[0])
    assert texts[:4] in groups
    assert any(g[:2] == texts[:2] and set(g[2:]) == set(texts[4:]) for g in groups)
    assert texts[4:] + texts[:2] in groups
    assert all(len(set(g)) == 4 for g in groups)
    p.add("low ranked lineage", 1, "synth")
    assert any("low ranked lineage" in g for g in evo.parent_groups(p, 2))


def test_exact_synth_prompt() -> None:
    base = _population().source.prompt
    assert evo.format_synth_prompt(base, [" uno ", "dos", "tres", "cuatro"]) == (
        "Traduce del español al náhuatl (variante: náhuatl de la Huasteca Oriental (nhe)). "
        "Responde solo con la traducción.\nBuenos días\n\n"
        "Candidate reference drafts (some may contain errors or omissions; synthesize the "
        "single most accurate, natural translation in the requested variety):\n"
        "Draft 1: uno\nDraft 2: dos\nDraft 3: tres\nDraft 4: cuatro\n\nFinal translation:"
    )


def test_antisymmetry_ties_and_prefixes() -> None:
    p = _population()
    for i, text in enumerate(["A", "B", "C"]):
        p.add(text, max(0, i - 1), "seed")
        p.drafts[text].qe = 3 - i

    def biased(prompts: list[str]) -> Any:
        assert prompts == [
            evo.format_judge_text("Buenos días", a, b, "es", "nah", "nhe")
            for a, b in ("AB", "BA", "AC", "CA", "BC", "CB")
        ]
        # Position bias favors A in every ordered comparison, but C wins both swaps.
        return torch.tensor([9.0, 9.0, 7.0, 11.0, 8.0, 10.0])

    out = io.StringIO()
    evo.judge_pool([p], biased, 1, 4, out)
    assert p.predictions == {"gen0_judge": "A", "gen1_judge": "C"}
    pairs = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [(r["chosen"], r["rejected"], r["judge_margin"]) for r in pairs] == [
        ("C", "A", 2.0),
        ("C", "B", 1.0),
    ]
    assert all("tgt" not in r and r["usage"] == "preference_scoring_only" for r in pairs)
    elite = list(p.drafts.values())
    assert evo.champion(elite, {(0, 1): 1.0, (0, 2): -1.0, (1, 2): 1.0}).text == "A"
    # Strict Condorcet winner beats an opponent with a larger soft Borda total.
    assert evo.champion(elite, {(0, 1): -0.01, (0, 2): 8.0, (1, 2): 0.01}).text == "B"


def test_dev_only_guard(tmp_path: Path) -> None:
    path = tmp_path / "bench.json"
    path.write_text(json.dumps({"toy_dev_fwd": [FWD], "toy_test_rev": [REV]}))
    assert evo.parser().get_default("split") == "dev"
    assert list(evo.load_suite(path)) == ["toy_dev_fwd"]
    assert list(evo.load_suite(path, allow_test=True)) == ["toy_dev_fwd"]
    with pytest.raises(ValueError, match="allow-test"):
        evo.load_suite(path, "test")
    with pytest.raises(ValueError, match="allow-test"):
        evo.load_suite(path, "all", allow_test=True)
    assert list(evo.load_suite(path, "test", allow_test=True)) == ["toy_test_rev"]
    path.write_text(json.dumps({"toy_dev_fwd": [dict(FWD, split="test")]}))
    with pytest.raises(ValueError, match="Conflicting"):
        evo.load_suite(path)
    path.write_text('{"toy_dev_fwd": [' + json.dumps(FWD) + '], "toy_test_rev": [INVALID]}')
    assert list(evo.load_suite(path)) == ["toy_dev_fwd"]


def test_no_test_pairs(tmp_path: Path) -> None:
    args = evo.parser().parse_args(
        [
            "--split",
            "test",
            "--allow-test",
            "--output-dir",
            str(tmp_path),
            "--qe-weights",
            "qe",
            "--judge-weights",
            "judge",
            "--export-preferences",
            str(tmp_path / "pairs.jsonl"),
        ]
    )
    with pytest.raises(ValueError, match="cannot export"):
        evo.run(args)
    assert not (tmp_path / "pairs.jsonl").exists()


def test_guard_and_dialect_scope() -> None:
    p = _population()
    p.add("cualli", 0, "base")
    p.add("hola " * 10, 1, "loop")
    p.add("x" * 70, 1, "long")
    unknown = evo.Population(evo.Source("x_dev_fwd", 1, "Hola", "es", "nah", "unknown"))
    unknown.add("pialli", 0, "base")
    rev = evo.Population(evo.Source("x_dev_rev", 0, "Cualli", "nah", "es", "nhe"))
    rev.add("Bueno", 0, "base")

    class Dialect:
        variants = ("azz", "nhe")

        def __call__(self, texts: list[str]) -> Any:
            assert texts in (["cualli"], ["hola " * 9 + "hola", "x" * 70])
            return torch.tensor([[0.0, 1.0]] * len(texts))

    def qe(texts: list[str]) -> Any:
        assert all(t.endswith("\nQuality:") for t in texts)
        return torch.zeros(len(texts))

    fitness = evo.Fitness(qe, variant=Dialect())
    fitness.score([p, unknown, rev], 0)
    fitness.score([p, unknown, rev], 1)
    assert p.drafts["cualli"].logp == pytest.approx(-0.3132617)
    assert unknown.drafts["pialli"].logp is None
    assert rev.drafts["Bueno"].logp is None
    assert [d.text for d in p.survivors()] == ["cualli"]
    evo.judge_pool([p], lambda _: pytest.fail("Only one viable draft"), 1, 4)
    assert p.predictions["gen1_judge"] == "cualli"


def test_oracle_includes_unselected_seed_and_normalizes_separately() -> None:
    p = _population()
    p.add("huitsi", 0, "seed")
    p.add("witsi.", 0, "seed")
    p.add("zzz", 1, "synth")
    p.predictions["greedy"] = "zzz"
    suite = {p.source.split: [dict(FWD, tgt="witsi")]}
    scores = evo.evaluate([p], suite)["progression"]
    assert scores["oracle_at_pool"]["ALL"] == pytest.approx(91.21621621621621)
    assert scores["oracle_at_pool"]["->NAH_INALI"] == pytest.approx(100.0)
    assert scores["greedy"]["->NAH"] == 0.0
    assert p.predictions == {"greedy": "zzz"}


def _checkpoint(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from tlahtolli_train.qwen35_4b_gspo import _save_adapter_state, apply_4b_rslora
    from tlahtolli_train.tlahtolli_variant_id import _build_heads

    monkeypatch.setattr(hf, "FusedRMSNormGated", None)
    config = hf.Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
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
    model = hf.Qwen3_5ForConditionalGeneration(config).eval()
    model.save_pretrained(path)
    words = [
        "[PAD]",
        "[UNK]",
        "[EOS]",
        "translate",
        "Draft",
        "translation",
        "Buenos",
        "días",
        "Cualli",
        "A",
        "B",
        *[f"tok{i}" for i in range(53)],
    ]
    raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
        chat_template="{{ messages[0]['content'] + ' translate' }}",
    )
    tokenizer.save_pretrained(path)
    apply_4b_rslora(model, r=32, alpha=64.0)
    _save_adapter_state(model, path, {})
    nn = torch.nn
    head = nn.Sequential(
        nn.LayerNorm(32), nn.Linear(32, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 1)
    )
    for name in ["qe_head.pt", "best_head.pt"]:
        torch.save(head.state_dict(), path / name)
    metadata = {
        "pool": "last",
        "prefix": "translate ",
        "variants": ["azz", "nhe"],
        "orthos": ["inali"],
    }
    for name in ["embed_meta.json", "label_map.json"]:
        (path / name).write_text(json.dumps(metadata))
    torch.save(_build_heads(32, 2, 1).state_dict(), path / "classifier_heads.pt")


def test_two_generations_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "tiny"
    bench = tmp_path / "bench.json"
    bench.write_text(
        json.dumps({"toy_dev_fwd": [FWD], "toy_dev_rev": [REV], "locked_test_x": [{}]})
    )
    output = tmp_path / "run"
    weights = str(base)
    args = evo.parser().parse_args(
        [
            "--benchmarks",
            str(bench),
            "--device",
            "cpu",
            "--generators",
            f"{base}:6:0",
            f"{base}:0:6",
            "--synth-model",
            weights,
            "--qe-backbone",
            weights,
            "--qe-weights",
            weights,
            "--judge-weights",
            weights,
            "--embed-model",
            weights,
            "--variant-model",
            weights,
            "--max-new-tokens",
            "4",
            "--batch-size",
            "8",
            "--output-dir",
            str(output),
            "--export-preferences",
            str(output / "pairs.jsonl"),
        ]
    )
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.manual_seed(13)
            _checkpoint(base, monkeypatch)
            evo.run(args)
        finally:
            torch.set_num_threads(threads)
    report = json.loads((output / "report.json").read_text())
    assert report["counts"] == {"toy_dev_fwd": 1, "toy_dev_rev": 1}
    assert list(report["progression"]) == [
        "greedy",
        "gen0_qe",
        "gen0_judge",
        "gen1_judge",
        "gen2_judge",
        "oracle_at_pool",
    ]
    for row in report["progression"].values():
        assert row["ALL"] == pytest.approx((row["->NAH"] + row["NAH->"]) / 2)
        assert row["->NAH_INALI"] is not None
    lines = (output / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        assert "gold" not in line
        record = json.loads(line)
        pool = record["pool"]
        assert {d["generation"] for d in pool} == {0, 1, 2}
        assert all(d["cosine"] is not None for d in pool)
        for d in pool:
            assert (d["logp"] is not None) == (record["tgt_lang"] == "nah")
        for g in range(3):
            assert record["predictions"][f"gen{g}_judge"] in {
                d["text"] for d in pool if d["generation"] <= g
            }
    assert "gold" not in (output / "pairs.jsonl").read_text()
