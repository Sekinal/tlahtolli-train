"""Numerical and protocol tests. CUDA hosts additionally exercise the real FLA kernels."""

from __future__ import annotations

import json
import sys
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

torch = pytest.importorskip("torch")
F = torch.nn.functional
fs = import_module("tlahtolli_train.frontier_stack")
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.fixture(autouse=True)
def _seed() -> Iterator[None]:
    threads = torch.get_num_threads()
    with torch.random.fork_rng():
        torch.set_num_threads(1)
        torch.manual_seed(531)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("train_head", [True, False])
def test_chunked_ce_and_grads(device: str, reduction: str, train_head: bool) -> None:
    h = torch.randn(3, 9, 13, device=device, requires_grad=True)
    w = torch.randn(53, 13, device=device, requires_grad=train_head)
    b = torch.randn(53, device=device, requires_grad=train_head)
    targets = torch.randint(0, 53, (3, 8), device=device)
    targets[:, ::4] = -100
    params = [h, w, b] if train_head else [h]
    expected = F.cross_entropy(
        F.linear(h[:, :-1], w, b).transpose(1, 2), targets, reduction=reduction
    )
    actual = fs.chunked_cross_entropy(h[:, :-1], w, targets, b, chunk_tokens=5, reduction=reduction)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, params, upstream)
    reference = torch.autograd.grad(expected, params, upstream)
    for g, ref in zip(grads, reference, strict=True):
        torch.testing.assert_close(g, ref, atol=1e-5, rtol=1e-5)


def test_projected_rows_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    orig = F.linear
    sizes: list[int] = []

    def record(h: Any, w: Any, b: Any) -> Any:
        sizes.append(h.size(0))
        return orig(h, w, b)

    monkeypatch.setattr(F, "linear", record)
    h = torch.randn(15, 4, requires_grad=True)
    y = torch.arange(15)
    y[0] = -100
    fs.chunked_cross_entropy(h, torch.randn(100, 4), y, chunk_tokens=4).backward()
    assert sizes[:4] == [4, 4, 4, 2]
    assert max(sizes) == 4
    assert h.grad[0].count_nonzero() == 0


def test_ce_all_ignored() -> None:
    h = torch.randn(3, 5, requires_grad=True)
    w = torch.randn(10, 5, requires_grad=True)
    y = torch.full((3,), -100)
    assert fs.chunked_cross_entropy(h, w, y).isnan()
    loss = fs.chunked_cross_entropy(h, w, y, reduction="sum")
    loss.backward()
    assert loss == 0
    assert h.grad.count_nonzero() == w.grad.count_nonzero() == 0
    with pytest.raises(ValueError, match="Invalid CE"):
        fs.chunked_cross_entropy(h, w, y, chunk_tokens=0)


def _reference(x: Any, w: Any, b: Any, activation: str | None) -> Any:
    windows = F.pad(x.float(), (w.size(1) - 1, 0)).unfold(2, w.size(1), 1)
    out = (windows * w.float()[None, :, None, :]).sum(-1)
    if b is not None:
        out = out + b.float()[None, :, None]
    return (F.silu(out) if activation else out).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("activation", "width", "bias"), [(None, 3, False), ("silu", 4, True), ("swish", 4, False)]
)
def test_conv_and_update(
    device: str, dtype: Any, activation: str | None, width: int, bias: bool
) -> None:
    if device == "cuda":
        assert fs._fla_conv() is not None

    def rand(*shape: int) -> Any:
        return (torch.randn(*shape, device=device) * 0.25).to(dtype)

    x = rand(3, 17, 37).transpose(1, 2)
    w = rand(37, width)
    b = rand(37) if bias else None
    expected = _reference(x, w, b, activation)
    tol = 1e-3 if dtype == torch.bfloat16 else 1e-5
    with torch.inference_mode():
        y = fs.causal_conv1d_fn(x, w, b, activation, seq_idx=None)
        assert (y.float() - expected.float()).abs().max() < tol
        state = torch.zeros(3, width, 37, device=device, dtype=dtype).transpose(1, 2)
        ptr = state.data_ptr()
        steps: list[Any] = []
        for i in range(x.size(-1)):
            xi = x[:, :, i] if i % 2 else x[:, :, i : i + 1]
            step = fs.causal_conv1d_update(xi, state, w, b, activation)
            assert step.shape == xi.shape
            steps.append(step.view(3, 37, 1))
        assert state.data_ptr() == ptr
        torch.testing.assert_close(state, x[:, :, -width:], atol=0, rtol=0)
        assert (torch.cat(steps, 2).float() - expected.float()).abs().max() < tol
        state.zero_()
        many = fs.causal_conv1d_update(x, state, w, b, activation)
        assert (many.float() - expected.float()).abs().max() < tol


@pytest.mark.parametrize("device", DEVICES)
def test_conv_backward(device: str) -> None:
    x = torch.randn(2, 32, 11, device=device, requires_grad=True)
    w = torch.randn(32, 4, device=device, requires_grad=True)
    b = torch.randn(32, device=device, requires_grad=True)
    y = fs.causal_conv1d_fn(x, w, b, "silu")
    ref = _reference(x, w, b, "silu")
    for g, e in zip(
        torch.autograd.grad(y.sum(), [x, w, b]),
        torch.autograd.grad(ref.sum(), [x, w, b]),
        strict=True,
    ):
        torch.testing.assert_close(g, e, atol=1e-5, rtol=1e-5)


def test_bucket_limits_and_restore() -> None:
    batcher = fs.LengthBucketedBatcher(3, 10)
    lengths = [5, 1, 4, 5, 2, 1, 6]
    assert list(batcher(lengths)) == [[1, 5, 4], [2, 0], [3], [6]]
    assert batcher.map(list(range(7)), lengths, lambda rows: [i * 2 for i in rows]) == list(
        range(0, 14, 2)
    )
    assert list(batcher([])) == []
    with pytest.raises(ValueError, match="budget"):
        list(batcher([11]))
    with pytest.raises(ValueError, match="zip"):
        batcher.map(["x"], [1], lambda _: [])


def _tiny(monkeypatch: pytest.MonkeyPatch, device: str = "cpu") -> Any:
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    if device == "cpu":
        for key in (
            "FusedRMSNormGated",
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
        ):
            monkeypatch.setattr(hf, key, None)
    dim = 128 if device == "cuda" else 16
    cfg = hf.Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=dim,
        linear_value_head_dim=dim,
        intermediate_size=64,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 0]},
        pad_token_id=0,
        eos_token_id=2,
    )
    return (
        hf.Qwen3_5ForCausalLM(cfg)
        .to(device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
        .eval()
    )


def test_patch_is_local_and_preserves_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny(monkeypatch)
    other = _tiny(monkeypatch)
    ids = torch.tensor([[3, 4, 5, 6, 8]])
    before = model(input_ids=ids).logits
    with pytest.raises(RuntimeError, match="CUDA"):
        fs.patch_gdn(model)
    assert fs.patch_gdn(model, require_triton=False)["layers"] == 1
    assert other.model.layers[0].linear_attn.causal_conv1d_fn is None
    assert model.model.layers[0].linear_attn.causal_conv1d_fn is fs.causal_conv1d_fn
    torch.testing.assert_close(model(input_ids=ids).logits, before)
    mask = torch.tensor([[1, 0, 0, 1]])
    lp = fs.token_logprobs(model, ids, token_mask=mask, need_grad=False)
    ref = before[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(lp, mask * ref)
    assert not lp.requires_grad


@pytest.mark.parametrize("device", DEVICES)
def test_segment_isolation_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    model = _tiny(monkeypatch, device).train()
    rows = [[3, 4, 5], [6, 7, 8, 9], [9, 11]]
    pack = fs.PackedSequenceCollator(device=device)(rows)
    assert pack.positions.tolist() == [[0, 1, 2, 0, 1, 2, 3, 0, 1]]
    assert pack.labels.tolist() == [[-100, 4, 5, -100, 7, 8, 9, -100, 11]]
    assert pack.offsets.tolist() == [0, 3, 7, 9]
    with pytest.raises(ValueError, match="patch_gdn"):
        pack.forward(model)
    fs.patch_gdn(model, require_triton=device == "cuda")
    ref = torch.cat(
        [
            model.model(
                input_ids=torch.tensor([r], device=device), use_cache=False
            ).last_hidden_state
            for r in rows
        ],
        1,
    )
    actual = pack.forward(model)
    tol = 0.04 if device == "cuda" else 1e-5
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
    param = model.model.layers[0].linear_attn.conv1d.weight
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, param, grad)[0],
        torch.autograd.grad(ref, param, grad)[0],
        atol=tol,
        rtol=tol,
    )
    model.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="checkpoint"):
        pack.forward(model)


def test_scoring_preserves_order(monkeypatch: pytest.MonkeyPatch) -> None:
    body = _tiny(monkeypatch).model
    rows = [[3, 4, 5, 6], [8], [9, 11], [5, 4, 3]]
    head = torch.nn.Linear(32, 1)
    for pool in ("mean", "last"):
        for scorer in (head, None):
            actual = fs.score_tokens(body, rows, pad=0, head=scorer, batch_size=2, pool=pool)
            expected = fs.score_tokens(
                body, rows, pad=0, head=scorer, batch_size=1, pool=pool, bucket=False
            )
            assert not actual.requires_grad
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def _uncached(model: Any, prefix: list[int], stop: int, limit: int) -> list[int]:
    out: list[int] = []
    with torch.inference_mode():
        for _ in range(limit):
            logits = model(
                input_ids=torch.tensor([prefix + out], device=model.device), use_cache=False
            ).logits
            out.append(int(logits[0, -1].argmax()))
            if out[-1] == stop:
                break
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_greedy_compaction_and_prefix_fork(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    model = _tiny(monkeypatch, device)
    fs.patch_gdn(model, require_triton=device == "cuda")
    rows = [[7, 8, 9], [5, 6], [7, 8, 9], [12, 10, 13, 15]]
    eos = _uncached(model, rows[0], -1, 1)[0]
    expected = [_uncached(model, r, eos, 5) for r in rows]
    assert any(len(r) > 1 for r in expected)
    sizes: list[tuple[int, int]] = []

    def record(_m: Any, _args: Any, kwargs: Any) -> None:
        sizes.append(tuple(kwargs["input_ids"].shape))

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    gen = fs.FastCompactingGenerator(model, pad=0, eos=eos)
    actual = gen.generate(rows, 5)
    hook.remove()
    assert actual == expected
    assert sizes[0] == (3, 4)
    assert sizes[1:] == [
        (sum(len(r) > i for r in expected), 1) for i in range(1, max(map(len, expected)))
    ]
    assert gen.generate([rows[0]] * 32, 2) == [expected[0][:2]] * 32


def test_factored_mixed_closures_match_fresh_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny(monkeypatch)
    fs.patch_gdn(model, require_triton=False)
    prompt, close, sep = [9, 4, 11], [30, 31], [18, 19]
    gen = fs.FastCompactingGenerator(model, pad=0, eos=2)
    script = iter([[7, 30, 8, 30], [30, 31, 8, 31], [31, 9]])
    greedy = fs._sample

    def sample(logits: Any, temp: float, p: float, suppress: list[int]) -> Any:
        if suppress:
            return torch.tensor(next(script))
        return greedy(logits, temp, p, suppress)

    monkeypatch.setattr(fs, "_sample", sample)
    sizes: list[tuple[int, int]] = []

    def record(_m: Any, _args: Any, kwargs: Any) -> None:
        sizes.append(tuple(kwargs["input_ids"].shape))

    hook = model.register_forward_pre_hook(record, with_kwargs=True)
    plans, answers = gen.factored(
        prompt, close, sep, plan_limit=3, answer_limit=4, answer_temperature=0
    )
    hook.remove()
    assert plans == [[7, 30, 31], [30, 31], [8, 8, 9], [30, 31]]
    assert sizes[0] == (1, len(prompt))
    assert all(width == 1 for _, width in sizes[1:])
    expected: list[list[int]] = []
    for plan in plans:
        prefix = prompt + plan + ([] if plan[-2:] == close else close) + sep
        expected.extend([_uncached(model, prefix, 2, 4)] * 2)
    assert answers == expected


def test_adapter_gradients_export_and_reference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from safetensors.torch import load_file

    from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, disable_4b_rslora

    model = _tiny(monkeypatch)
    ids = torch.tensor([[3, 4, 5]])
    base = model(input_ids=ids).logits
    stats = apply_4b_rslora(model, r=4, alpha=3.0)
    for name, p in model.named_parameters():
        if name.endswith("lora_B"):
            torch.nn.init.normal_(p, std=0.01)
    params = [p for p in model.parameters() if p.requires_grad]
    before = model(input_ids=ids, use_cache=False).logits
    expected = torch.autograd.grad(before.sum(), params)
    assert fs.tune_training(model, checkpoint_every=2) == stats["wrapped_linears"]
    model.train()
    after = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(after, before)
    for g, ref in zip(torch.autograd.grad(after.sum(), params), expected, strict=True):
        torch.testing.assert_close(g, ref, atol=2e-5, rtol=2e-5)
    with disable_4b_rslora(model):
        torch.testing.assert_close(model(input_ids=ids, use_cache=False).logits, base)
    path = tmp_path / "step-3"
    fs.export_peft(model, path, "tiny")
    config = json.loads((path / "adapter_config.json").read_text())
    assert config["r"] == config["lora_alpha"] == 4
    weights = load_file(path / "adapter_model.safetensors")
    for name, p in model.named_parameters():
        if p.requires_grad:
            scale = 1.5 if name.endswith("lora_B") else 1.0
            torch.testing.assert_close(weights["base_model.model." + name + ".weight"], p * scale)


def test_bridge_sync_order_and_failover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = fs.FastCompactingGenerator(_tiny(monkeypatch), pad=0, eos=2)
    bridge = fs.VLLMRolloutBridge(local, "base")
    events: list[str] = []

    def post(path: str, payload: dict[str, Any]) -> bytes:
        events.append(path)
        if path == "/v1/completions":
            assert payload["model"] == "step3"
            return json.dumps(
                {
                    "choices": [
                        {"index": i, "token_ids": [i + 1], "finish_reason": "length"}
                        for i in (1, 0)
                    ]
                }
            ).encode()
        return b"OK"

    monkeypatch.setattr(bridge, "_post", post)
    bridge.sleep()
    bridge.wake()
    bridge.sync_lora("step3", tmp_path)
    prompts = [[3], [4]]
    assert bridge.generate(prompts, 1) == [[1], [2]]
    assert events == ["/sleep?level=1", "/wake_up", "/v1/load_lora_adapter", "/v1/completions"]

    def fail(path: str, payload: dict[str, Any]) -> bytes:
        raise ConnectionError("offline")

    monkeypatch.setattr(bridge, "_post", fail)
    with pytest.warns(RuntimeWarning, match="decoding locally"):
        assert bridge.generate(prompts, 1) == local.generate(prompts, 1)
    with pytest.raises(ConnectionError):
        bridge.sync_lora("step4", tmp_path)
    assert bridge.generate(prompts, 1) == local.generate(prompts, 1)


def test_bench_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _tiny(monkeypatch)
    model.save_pretrained(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "frontier_stack",
            "bench",
            "--model",
            str(tmp_path),
            "--device",
            "cpu",
            "--length",
            "8",
            "--batch-size",
            "2",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--decode",
            "2",
            "--fanout",
            "2",
        ],
    )
    fs.main()
    logs = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    results = [r for r in logs if "workload" in r]
    assert {(r["variant"], r["workload"]) for r in results} == {
        (variant, name)
        for variant in ("baseline", "optimized")
        for name in ("prefill", "decode", "qe", "sft")
    }
    assert all(r["tokens_per_second"] > 0 and r["peak_allocated_bytes"] is None for r in results)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["adamw", "muon"])
def test_batched_master_matches_existing(device: str, kind: Literal["muon", "adamw"]) -> None:
    from copy import deepcopy

    from tlahtolli_train.b300_engine import build_frontier_optimizers

    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.layers = torch.nn.Sequential(torch.nn.Linear(64, 64)).to(
        device=device, dtype=torch.bfloat16
    )
    model.head = torch.nn.Linear(64, 1).to(device)
    other = deepcopy(model)
    ref, stats = build_frontier_optimizers(model, optimizer=kind)
    assert stats["muon_tensors"] == int(kind == "muon")
    wrapped = fs.BatchedMasterStep(
        build_frontier_optimizers(other, optimizer=kind)[0], capturable_adam=device == "cuda"
    )
    for i in range(3):
        for p, q in zip(model.parameters(), other.parameters(), strict=True):
            if i == 1 and p.ndim == 1:
                continue
            p.grad = torch.randn_like(p)
            if i == 2:
                p.grad.fill_(float("nan"))
            q.grad = p.grad.clone()
        ref.set_lr_multiplier(0.8)
        wrapped.set_lr_multiplier(0.8)
        torch.testing.assert_close(wrapped.step(), ref.step(), equal_nan=True)
        for p, q in zip(model.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(p, q)
            assert q.grad is None


def test_multimodal_wrapper_text_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    text = _tiny(monkeypatch).config.to_dict()
    from transformers import Qwen3_5Config

    cfg = Qwen3_5Config(
        text_config=text,
        vision_config={
            "hidden_size": 32,
            "depth": 1,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
    )
    model: Any = hf.Qwen3_5ForConditionalGeneration(cfg).eval()
    model.config.text_config.use_cache = False
    fs.patch_gdn(model, require_triton=False)
    gen = fs.FastCompactingGenerator(model, pad=0, eos=2)
    rows = [[8, 3], [10, 11, 9, 4]]
    assert gen.generate(rows, 4) == [_uncached(model, r, 2, 4) for r in rows]


def test_policy_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tlahtolli_train.qwen35_4b_think_coldstart import Controller

    actor: Any = SimpleNamespace(
        model=_tiny(monkeypatch),
        limit=3,
        answer_limit=5,
        pad=0,
        eos=2,
        close=[31],
        separator=[20],
        tok=SimpleNamespace(decode=lambda ids, **_kwargs: "<think>" if ids == [6] else "hola"),
    )
    plans = [[31], [4, 5, 6]]
    samples = [[5, 2], [6, 2], [5, 2], [5, 2]]

    def stub(*args: Any, **kwargs: Any) -> Any:
        return plans, samples

    monkeypatch.setattr(fs.FastCompactingGenerator, "factored", stub)
    split, prefixes, answers = fs.factored_samples(actor, [10], 2, 2)
    assert [p.forced for p in split] == [False, True]
    assert prefixes == [[10, 31, 20]] * 2 + [[10, 4, 5, 6, 31, 20]] * 2
    actor.generate = lambda *_args, **_kwargs: samples
    assert answers == Controller.answers(actor, prefixes)
    assert fs.controller_generate(actor, [[10]], 0.0, thinking=False) == [
        _uncached(actor.model, [10], 2, 5)
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_full_vocab_bf16_frozen_head(device: str) -> None:
    h = torch.randn(2, 5, 16, dtype=torch.bfloat16, device=device, requires_grad=True)
    w = torch.randn(248320, 16, dtype=torch.bfloat16, device=device) * 0.125
    y = torch.tensor([[248319, -100, 3, 2, 1], [10, 42, 248044, 123456, 4500]], device=device)
    actual = fs.chunked_cross_entropy(h, w, y, chunk_tokens=2)
    expected = F.cross_entropy(F.linear(h, w).float().flatten(0, 1), y.flatten())
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    grad = torch.autograd.grad(actual, h)[0]
    reference = torch.autograd.grad(expected, h)[0]
    torch.testing.assert_close(grad, reference, rtol=0.01, atol=5e-4)
