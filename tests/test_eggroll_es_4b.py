"""CPU invariants and a tiny offline hybrid LM integration test."""

from __future__ import annotations

import json
import math
from importlib import import_module
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

torch = pytest.importorskip("torch")
es = import_module("tlahtolli_train.eggroll_es_4b")


@pytest.fixture(autouse=True)
def seeded() -> Iterator[None]:
    old = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            torch.manual_seed(1101)
            yield
        finally:
            torch.set_num_threads(old)


@pytest.mark.parametrize("rank", [1, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_perturb_and_restore(rank: int, dtype: Any) -> None:
    w = torch.randn(13, 11).to(dtype)
    base = w.float().clone()
    opt = es.Eggroll({"layer": w}, seed=123, rank=rank, sigma=0.05)
    rng = torch.get_rng_state()
    a, b = es.factors(w, rank, 123, 5, 7, "layer")
    assert a.shape == (13, rank)
    assert b.shape == (11, rank)
    noise = a @ b.T
    assert torch.linalg.matrix_rank(noise) == rank
    for seed, step, pair, name in [
        (123, 5, 7, "other"),
        (123, 5, 6, "layer"),
        (123, 4, 7, "layer"),
        (124, 5, 7, "layer"),
    ]:
        assert not torch.equal(a, es.factors(w, rank, seed, step, pair, name)[0])
    for sign in [1, -1] * 3:
        opt.perturb(5, 7, sign)
        expected = (base + sign * 0.05 * noise / math.sqrt(rank)).to(dtype)
        torch.testing.assert_close(w, expected)
        assert torch.equal(opt.master["layer"], base)
    opt.restore()
    assert torch.equal(w.float(), base)
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(ZeroDivisionError):
        opt.rollout(6, 4, lambda: 1 / 0)
    assert torch.equal(w.float(), base)


def test_exact_gradient_and_quadratic_convergence() -> None:
    w = torch.zeros(2, 3)
    target = torch.randn_like(w)
    opt = es.Eggroll({"w": w}, seed=73, sigma=0.03, lr=0.5, rank=3)
    population = 72

    def fitness() -> float:
        return -float((w - target).square().sum())

    for step in range(16):
        before = w.clone()
        scores = opt.rollout(step, population, fitness)
        assert torch.equal(w, before)
        terms = []
        for i in range(population // 2):
            a, b = es.factors(w, 3, 73, step, i, "w")
            eps = (a @ b.T) / math.sqrt(3)
            d = (scores[2 * i] - scores[2 * i + 1]) / 2
            assert d == pytest.approx(2 * 0.03 * ((target - before) * eps).sum().item(), abs=2e-6)
            terms.append(d * eps)
        expected = before + (0.5 / (population * 0.03)) * torch.stack(terms).sum(0)
        opt.update(step, scores, "raw")
        torch.testing.assert_close(w, expected, atol=1e-6, rtol=1e-6)
    assert (w - target).norm() < 0.002
    assert w.grad is None


def test_shaping_ties_and_clip() -> None:
    assert es.differences([0.0, 0.0, 0.0, 0.0], "rank") == [0.0, 0.0]
    assert es.differences([1.0, 2.0, 2.0, 1.0], "rank") == pytest.approx([-1 / 3, 1 / 3])
    assert es.differences([1.0, 2.0, 2.0, 1.0], "zscore") == [-1.0, 1.0]
    with pytest.raises(ValueError, match="even"):
        es.differences([1.0], "raw")
    w = torch.ones(2, 4)
    opt = es.Eggroll({"w": w}, seed=9, lr=1, momentum=0.9, max_relative_step=0.01)
    for i, scores in enumerate([[1.0, 0.0], [0.0, 0.0]]):
        before = w.clone()
        opt.update(i, scores)
        assert (w - before).norm() / before.norm() == pytest.approx(0.01, abs=1e-6)


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> Any:
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    for key in (
        "FusedRMSNormGated",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ):
        monkeypatch.setattr(hf, key, None)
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
    return hf.Qwen3_5ForCausalLM(cfg).eval().requires_grad_(False)


def test_hybrid_rollout_and_lm_objective(tiny: Any) -> None:
    es.fs.patch_gdn(tiny, require_triton=False)
    weights = es.projections(tiny, "all")
    assert len(weights) == 15
    assert [len(es.projections(tiny, k)) for k in ("attn", "gdn", "mlp")] == [4, 5, 6]
    generator = es.fs.FastCompactingGenerator(tiny, pad=0, eos=2)
    ids = [[3, 4, 5], [5, 9]]
    initial = generator.generate(ids, 3)
    opt = es.Eggroll(weights, seed=9, sigma=1e-4, lr=1e-6)
    assert len(opt.rollout(1, 4, lambda: generator.generate(ids, 3))) == 4
    assert generator.generate(ids, 3) == initial
    tokens = torch.tensor([ids[0]])

    def likelihood() -> float:
        return tiny(input_ids=tokens).logits[0, -1].log_softmax(0)[13].item()

    before = likelihood()
    scores = opt.rollout(2, 16, likelihood)
    opt.update(2, scores, "raw")
    assert likelihood() > before
    assert all(w.grad is None for w in tiny.parameters())


class Stub:
    variants = ("azz", "nhe")

    def __init__(self, values: list[Any]):
        self.values = values
        self.inputs: list[str] = []

    def __call__(self, inputs: list[str]) -> Any:
        self.inputs.extend(inputs)
        assert len(inputs) == len(self.values)
        return torch.tensor(self.values, dtype=torch.float32)


def test_oracles_and_hacks() -> None:
    to = es.Pair("Buenos días a todos", "Pialli nochimeh", "es", "nah", "nhe")
    back = es.Pair(to.tgt, to.src, "nah", "es", "nhe")
    qe = Stub([3, -1, 2, 0])
    judge = Stub([2, 0, 0, 2])
    embed = Stub([[1, 0], [0, 1], [1, 0], [1, 0]])
    dialect = Stub([[1, 2]])
    suite = es.Fitness(qe, judge, embed, dialect)
    hacks = ["", to.src, "x", "tla " * 20, "tlatla" * 20, "<COMPARE>"]
    scores = suite.score(
        [to, back] + [to] * len(hacks), [to.tgt, back.tgt, *hacks], ["baseline"] * (2 + len(hacks))
    )
    assert scores["gold"][:2].tolist() == pytest.approx([1, 1])
    assert scores["qe_logit"][:2].tolist() == [1, 1]
    assert "es->nah" in qe.inputs[0]
    assert "nah->es" in qe.inputs[1]
    assert judge.inputs[0].index(to.tgt) < judge.inputs[0].index("baseline")
    assert judge.inputs[1].index(to.tgt) > judge.inputs[1].index("baseline")
    assert scores["judge_margin"][:2].tolist() == pytest.approx([math.tanh(0.5), -math.tanh(0.5)])
    assert scores["cosine"][:2].tolist() == [1, 0]
    assert dialect.inputs == [to.tgt]
    assert scores["dialect_logp"][:2].tolist() == pytest.approx([-math.log1p(math.exp(-1)), 0])
    assert scores["fitness"][2:].max() < 0
    assert 0 < es.penalty(to, "Pialli") < 2
    assert es.penalty(to, to.tgt) == 0


def test_pass8_and_diversity() -> None:
    pytest.importorskip("sacrebleu")
    p = es.Pair("Buenos días a todos", "Pialli nochimeh", "es", "nah", "nhe")
    same = es.metrics([p], [p.tgt], [p.tgt] * 8, 50)
    assert same["pass_at_1"] == same["pass_at_8"] == 1
    assert same["pairwise_diversity"] == 0
    varied = es.metrics([p], ["xyz"], ["xyz"] * 7 + [p.tgt], 50)
    assert varied["pass_at_1"] == 0
    assert varied["pass_at_8"] == 1
    assert varied["oracle8_chrfpp"] == pytest.approx(100)
    assert varied["pairwise_diversity"] == pytest.approx(25)


@pytest.fixture
def corpus(tmp_path: Path) -> Any:
    def row(src: str, tgt: str) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": f"Traduce al náhuatl:\n{src}"},
                {"role": "assistant", "content": tgt},
            ],
            "task": "mt_gold_to_nah",
            "variant": "nhe",
            "synthetic": False,
        }

    args = es.parser().parse_args(
        [
            "--actor-model",
            "local",
            "--qe-weights",
            "local",
            "--output-dir",
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--population",
            "2",
            "--prompts-per-step",
            "1",
            "--sentinel-samples",
            "1",
            "--dev-samples",
            "1",
            "--steps",
            "1",
            "--max-new-tokens",
            "3",
        ]
    )
    args.sft_parquet = tmp_path / "stage2.parquet"
    args.sentinel_parquet = tmp_path / "val.parquet"
    args.benchmarks = tmp_path / "bench.json"
    args.contrasts = tmp_path / "key.jsonl"
    protected = "Esta es una oración protegida que no debe aparecer en el entrenamiento"
    sentinel = "Esta oración pertenece al grupo de validación interna"
    dev = {
        "src": "Buenos días a todos",
        "tgt": "Pialli nochimeh",
        "src_lang": "es",
        "tgt_lang": "nah",
        "variant": "nhe",
    }
    args.benchmarks.write_text(
        json.dumps(
            {
                "bouquet_dev_es_to_nhe": [dev],
                "bouquet_test_es_to_nhe": [{"src": protected, "tgt": "Locked reference"}],
            }
        )
    )
    args.contrasts.write_text(json.dumps({"same_es_row": {"nah_text": "Protected contrast"}}))
    pl.DataFrame([{**row(sentinel, "Internal holdout"), "bucket": "secular_mt"}]).write_parquet(
        args.sentinel_parquet
    )
    pl.DataFrame(
        [
            row("Clean source", "Clean reference"),
            row(protected + "s", "Near duplicate"),
            row("Another example", "PROTECTED contrast!"),
            row("Leaked reverse", sentinel),
            row(dev["src"], "Development example"),
            {**row("Bad source", "Bad output"), "synthetic": True},
            {**row("Silver example", "Bad silver output"), "task": "mt_silver_to_nah"},
        ]
    ).write_parquet(args.sft_parquet)
    return args


def test_leakguard_exclusions(corpus: Any) -> None:
    train, dev = es.datasets(corpus)
    assert [p.src for p in train] == ["Clean source"]
    assert set(dev) == {"sentinel", "bouquet_dev_es_to_nhe"}
    corpus.contrasts.unlink()
    with pytest.raises(ValueError, match="exclusion"):
        es.datasets(corpus)


def test_offline_training(tiny: Any, corpus: Any, tmp_path: Path) -> None:
    """Create all four HF/rsLoRA artifacts locally and exercise the real loader and decoder."""
    pytest.importorskip("sacrebleu")
    transformers = import_module("transformers")
    tokenizers = import_module("tokenizers")
    gspo = import_module("tlahtolli_train.qwen35_4b_gspo")
    directory = tmp_path / "model"
    tiny.save_pretrained(directory)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, **{f"token{i}": i for i in range(3, 64)}}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
        chat_template="token3 token4 token5",
    )
    tok.save_pretrained(directory)
    gspo.apply_4b_rslora(tiny, r=32, alpha=64.0)
    gspo._save_adapter_state(tiny, directory, {})
    nn = torch.nn
    scalar = nn.Sequential(
        nn.LayerNorm(32), nn.Linear(32, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 1)
    )
    for file in ("qe_head.pt", "best_head.pt"):
        torch.save(scalar.state_dict(), directory / file)
    (directory / "embed_meta.json").write_text(json.dumps({"pool": "last", "prefix": ""}))
    (directory / "label_map.json").write_text(
        json.dumps({"pool": "last", "variants": ["azz", "nhe"], "orthos": ["inali", "other"]})
    )
    torch.save(es._build_heads(32, 2, 2).state_dict(), directory / "classifier_heads.pt")
    for field in (
        "actor_model",
        "qe_backbone",
        "qe_weights",
        "judge_weights",
        "embed_model",
        "variant_model",
    ):
        setattr(corpus, field, str(directory))
    es.train(corpus)
    report = json.loads((corpus.output_dir / "telemetry.json").read_text())
    assert len(report["steps"]) == 2
    assert report["best_step"] in (0, 1)
    step = report["steps"][1]
    assert set(step["population"]) == {
        "fitness",
        "penalty",
        "qe_logit",
        "judge_margin",
        "cosine",
        "gold",
        "dialect_logp",
    }
    assert len(step["differences"]) == 1
    assert "pass_at_8" in step["evaluation"]["bouquet_macro"]
    best = corpus.output_dir / "best_merged"
    assert (best / "model.safetensors").is_file()
    assert (best / "tokenizer.json").is_file()
    restored = type(tiny).from_pretrained(best)
    assert len(es.projections(restored, "all")) == 15
