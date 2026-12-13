"""Numerical and training-boundary checks on real, randomly initialized Qwen3.5 layers."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

import pytest
import torch

from tlahtolli_train import mech_interp_oracle32 as oracle
from tlahtolli_train import qwen35_4b_verified_fork_simpo as simpo

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from torch import Tensor

CONTEXT = [4, 9, 11, 7, 3]


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Generator[Any]:
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    for name in (
        "FusedRMSNormGated",
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ):
        monkeypatch.setattr(hf, name, None)
    rope: dict[str, Any] = {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "mrope_section": [1, 1, 0],
    }
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"] * 2,
        rope_parameters=rope,
        pad_token_id=0,
        eos_token_id=2,
    )
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            torch.manual_seed(337)
            net: Any = hf.Qwen3_5ForCausalLM(cfg).cpu().float().eval()
            oracle.fs.patch_gdn(net, require_triton=False)
            with torch.no_grad():
                net.model.norm.weight.uniform_(-0.4, 0.6)
            yield net
        finally:
            torch.set_num_threads(threads)


def test_exact_fork_margin_and_lens(model: Any) -> None:
    seen: list[list[int]] = []

    def observe(module: Any, args: Any, kwargs: Any) -> None:
        seen.extend(kwargs["input_ids"].tolist())

    with model.register_forward_pre_hook(observe, with_kwargs=True):
        attr = oracle.attribute(model, CONTEXT, 19, 5)
    assert seen == [CONTEXT]
    out = model(input_ids=torch.tensor([CONTEXT]), output_hidden_states=True, use_cache=False)
    margin = out.logits[0, -1, 19] - out.logits[0, -1, 5]
    total = attr.embed_dla + (attr.mixer_dla + attr.mlp_dla).sum()
    torch.testing.assert_close(total, margin, atol=1e-4, rtol=0)
    torch.testing.assert_close(attr.margin, margin, atol=1e-6, rtol=0)
    for i, h in enumerate(out.hidden_states[:-1]):
        logits = model.lm_head(model.model.norm(h[0, -1]))
        torch.testing.assert_close(attr.lens[i], logits[19] - logits[5], atol=1e-6, rtol=0)


def test_query_head_additivity(model: Any) -> None:
    attr = oracle.attribute(model, CONTEXT, 19, 5)
    assert set(attr.head_dla) == {1, 3}
    for i, scores in attr.head_dla.items():
        assert scores.shape == (3,)
        assert scores.abs().sum() > 1e-4
        torch.testing.assert_close(scores.sum(), attr.mixer_dla[i], atol=1e-4, rtol=0)


@pytest.mark.parametrize("scale", oracle.SCALES)
def test_weight_damping_matches_runtime_and_restores(model: Any, scale: float) -> None:
    proj = model.model.layers[1].self_attn.o_proj
    orig = proj.weight.detach().clone()
    ids = torch.tensor([CONTEXT])

    def runtime(module: Any, inputs: tuple[Tensor]) -> Tensor:
        x = inputs[0].clone()
        x[..., 16:32] *= scale
        return x

    with proj.register_forward_pre_hook(runtime):
        expected = model(input_ids=ids, use_cache=False).logits
    with oracle.damp(model, [{"layer": 1, "head": 1}], scale):
        actual = model(input_ids=ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        assert not torch.equal(proj.weight, orig)
    assert torch.equal(proj.weight, orig)


def test_sparse_rslora_fork_gradients(model: Any) -> None:
    selected = {1, 2}
    oracle.attach_targeted_lora(model, sorted(selected))
    model.train()
    active = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert active
    assert {int(n.split(".")[2]) for n in active} == selected
    assert all(n.startswith("model.layers.") and n.endswith(("lora_A", "lora_B")) for n in active)
    assert all(p.shape[0 if n.endswith("lora_A") else 1] == 16 for n, p in active.items())
    fork = simpo.Fork([4, 9], [11, 7, 19, 2], [11, 7, 5, 8, 2], [33, 7, 2], 2)
    loss = simpo.fork_loss(model, [fork])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in active.values())
    for i in selected:
        assert any(
            p.grad.abs().sum() > 0 for n, p in active.items() if n.startswith(f"model.layers.{i}.")
        )
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


def test_steering_is_local_lens_gradient(model: Any) -> None:
    attr = oracle.attribute(model, CONTEXT, 19, 5)
    ids = torch.tensor([CONTEXT])
    out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    for i, state in enumerate(out.hidden_states[:-1]):
        h = state[0, -1].detach().requires_grad_()
        logits = model.lm_head(model.model.norm(h))
        (grad,) = torch.autograd.grad(logits[19] - logits[5], h)
        torch.testing.assert_close(attr.vectors[i], grad / grad.norm(), atol=1e-6, rtol=0)
    with oracle.steer(model, [1, 2], attr.vectors, 0.5):
        changed = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(out.logits[:, :-1], changed[:, :-1])
    assert not torch.allclose(out.logits[:, -1], changed[:, -1])
    torch.testing.assert_close(out.logits, model(input_ids=ids, use_cache=False).logits)


class _Tokenizer:
    eos_token_id = 2
    all_special_ids = (2,)

    def save_pretrained(self, path: Path) -> None:
        (path / "tokenizer.json").write_text("{}")

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
        return messages[0]["content"]

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        return {"input_ids": [4, 9]}

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        prefix, token = ids
        assert prefix == 11
        return {19: "nimitztlazohtla", 5: "totomeh"}[token]

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return [11, 19]


@pytest.fixture
def mined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: Any) -> argparse.Namespace:
    from tlahtolli_train.leakguard_v4 import LeakGuardV4

    tok = _Tokenizer()
    benchmarks = tmp_path / "bench.json"
    dev = {
        f"bench_{i}_dev_{suffix}": [{"tgt_lang": lang}]
        for i in range(7)
        for suffix, lang in (("to_nah", "nah"), ("to_es", "es"))
    }
    benchmarks.write_text(json.dumps({**dev, "locked_test_to_es": [{"src": "protected"}]}))
    guard = LeakGuardV4.from_paths(benchmarks)
    pair = simpo.Pair("te quiero", "nimitztlazohtla", "es", "nah", "nhe")
    val = simpo.Pair("buenos dias", "pialli", "es", "nah", "azz")
    bad, winner = [11, 5, 2], [11, 19, 2]
    delta = simpo.gain(pair, "totomeh", pair.tgt, 5.0, guard)
    assert delta is not None
    row = simpo.verified_row(simpo.Candidate(pair, [4, 9], bad, winner, 1, delta), [2], tok, guard)
    assert row is not None
    path = tmp_path / "verified_forks.jsonl"
    path.write_text(json.dumps(row) + "\n")
    meta = {"sha256": oracle.file_hash(path), "val": [vars(val)], "student": "tiny"}
    (tmp_path / "split.json").write_text(json.dumps(meta))

    def inputs(args: argparse.Namespace) -> tuple[LeakGuardV4, list[simpo.Pair]]:
        return LeakGuardV4.from_paths(args.benchmarks), [pair, val]

    monkeypatch.setattr(oracle.v5, "inputs", inputs)
    monkeypatch.setattr(oracle.v5, "BENCH_HASH", oracle.file_hash(benchmarks))
    monkeypatch.setattr(oracle, "_load", lambda *_args, **_kwargs: (model, tok))
    return argparse.Namespace(
        forks=path,
        benchmarks=benchmarks,
        model="tiny",
        fork_student=None,
        output_dir=tmp_path,
        report=tmp_path / "mech_interp_report.json",
        vectors=tmp_path / "steering_vectors.pt",
        mode="damp",
        target="heads",
        top_k=1,
        direction_conditioned=False,
        dev_samples=150,
        eval_batch_size=4,
        export_best=True,
    )


def test_probe_rejects_leak_and_tampering(mined: argparse.Namespace) -> None:
    mined.benchmarks.write_text(json.dumps({"locked_test": [{"tgt": "totomeh"}]}))
    with pytest.raises(ValueError, match="Invalid verified fork"):
        oracle.probe(mined)
    mined.forks.write_text(mined.forks.read_text() + "\n")
    with pytest.raises(ValueError, match="fork file changed"):
        oracle.probe(mined)
    assert not mined.report.exists()
    assert not mined.vectors.exists()


def test_verified_probe_and_dev_sweep(
    mined: argparse.Namespace, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    oracle.probe(mined)
    groups = json.loads(mined.report.read_text())["groups"]
    assert groups["all"] == groups["->NAH"] == groups["nhe"] == groups["->NAH/nhe"]
    assert groups["NAH->"]["count"] == 0
    assert groups["all"]["max_additivity_error"] < 1e-4
    assert groups["all"]["max_head_error"] < 1e-4
    expected = oracle.attribute(model, [4, 9, 11], 19, 5)
    vectors = torch.load(mined.vectors, weights_only=True)
    torch.testing.assert_close(vectors["all"], expected.vectors)
    torch.testing.assert_close(vectors["->NAH"], expected.vectors)
    target = groups["all"]["heads"]["anti_oracle"][0]
    start = target["head"] * 16
    w = model.model.layers[target["layer"]].self_attn.o_proj.weight[:, start : start + 16]
    original = w.detach().clone()

    def evaluate(net: Any, tok: Any, dev: Any, *, bench_keys: list[str], **kwargs: Any) -> Any:
        assert len(dev) == 14
        assert all("_dev_" in k and "_test_" not in k for k in dev)
        scale = float(w.detach().norm() / original.norm())
        score = round(40 - 10 * abs(0.7 - scale), 2)
        return {
            "benchmarks": {k: {"chrfpp": score} for k in bench_keys},
            "mean_chrfpp_to_nah": score,
            "mean_chrfpp_from_nah": score,
            "mean_chrfpp_to_nah_inali": score,
        }

    monkeypatch.setattr(oracle, "evaluate_suite", evaluate)
    oracle.causal_eval(mined)
    table = json.loads((mined.output_dir / "causal_eval.json").read_text())
    assert [r["dev_samples"] for r in table["sweep"]] == [50] * 5 + [150, 150]
    assert table["best_intervention"]["scale"] == 0.7
    assert table["delta_chrfpp_all"] == 3
    assert torch.equal(w, original)
    assert table["exported"] == "merged"
    reloaded = type(model).from_pretrained(mined.output_dir / "merged")
    folded = reloaded.model.layers[target["layer"]].self_attn.o_proj.weight
    torch.testing.assert_close(folded[:, start : start + 16], original * 0.7)
    mined.vectors.write_bytes(b"changed")
    with pytest.raises(ValueError, match="do not match"):
        oracle.causal_eval(mined)


def test_sparse_training_restores_peak_dev(
    mined: argparse.Namespace, model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    oracle.probe(mined)
    mined.seed = 5
    mined.top_layers = 2
    mined.lr = 0.001
    mined.batch_size = mined.micro_batch = mined.eval_every = 1
    mined.max_steps = mined.epochs = 2
    predictions: list[Tensor] = []

    def score(net: Any, tok: Any, dev: Any, **kwargs: Any) -> dict[str, float]:
        assert len(dev) == 14
        assert all("_dev_" in k and "_test_" not in k for k in dev)
        predictions.append(net(input_ids=torch.tensor([CONTEXT]), use_cache=False).logits)
        return {"mean_chrfpp_all": 40.0 - len(predictions)}

    monkeypatch.setattr(oracle.v5, "evaluate_suite", score)
    oracle.train(mined)
    assert len(predictions) == 2
    assert not torch.allclose(predictions[0], predictions[1])
    assert json.loads((mined.output_dir / "best_meta.json").read_text())["best_step"] == 1
    merged = type(model).from_pretrained(mined.output_dir / "merged")
    logits = merged(input_ids=torch.tensor([CONTEXT]), use_cache=False).logits
    torch.testing.assert_close(logits, predictions[0], atol=1e-5, rtol=0)
