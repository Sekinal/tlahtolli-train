"""Training-only Qwen3.5 fork attribution, dev interventions and sparse Fork-SimPO.

Use the verified fork miner's JSONL and sibling split.json. For transfer from
another student specify --fork-student explicitly. Prompts and continuations
must still pass verification with the target tokenizer.

Layer indices are zero-based. Lens point l is the input to layer l. The last
point is the actual output margin. DLA freezes the *final* RMS denominator.
Steering uses the normalized gradient of the *local* lens margin, averaged
over training forks. This single-pass contrast needs no future tokens.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

from tlahtolli_train import frontier_stack as fs
from tlahtolli_train import qwen35_4b_verified_fork_simpo as simpo
from tlahtolli_train import v5_balanced_en_nlv as v5
from tlahtolli_train.eval_chrf import evaluate_suite
from tlahtolli_train.qwen35_4b_gspo import (
    _get_text_backbone_and_head,
    _set_use_cache,
    apply_4b_rslora,
    load_qwen35_4b,
)
from tlahtolli_train.v4_pdf_extract import file_hash

if TYPE_CHECKING:
    from collections.abc import Generator

    from torch import Tensor

type Row = dict[str, Any]
DIRECTIONS = ("->NAH", "NAH->")
SCALES = (0.85, 0.70, 0.50, 0.0)
ALPHAS = (-0.5, 0.25, 0.5, 1.0, 2.0)
PROTECTION = {
    "split": "train",
    "guard": "LeakGuardV4",
    "benchmarks": v5.BENCH_HASH,
    "contrasts": v5.CONTRAST_HASH,
    "gold": v5.GOLD_HASH,
}


def _write(path: Path, data: Row) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _gdn_input(_module: Any, _args: Any, kwargs: Row) -> None:
    # FLA consumes low-precision Q/K/V. The skip connection stays FP32.
    kwargs["hidden_states"] = kwargs["hidden_states"].bfloat16()


def _load(model_id: str, *, probe: bool = False) -> tuple[Any, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, tok = load_qwen35_4b(model_id, device=device, grad_ckpt=False)
    # BF16 residual additions, projections and logits round independently.
    if probe or device == "cpu":
        model.float()
        torch.set_float32_matmul_precision("highest")
    fs.patch_gdn(model, require_triton=device != "cpu")
    if probe and device != "cpu":
        body, _ = _get_text_backbone_and_head(model)
        for layer in body.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.bfloat16().register_forward_pre_hook(_gdn_input, with_kwargs=True)
    model.eval().requires_grad_(False)
    return model, tok


def _training_forks(
    args: argparse.Namespace, tok: Any
) -> tuple[list[simpo.Fork], list[tuple[str, str]], Row]:
    path: Path = args.forks
    if path.is_dir():
        path /= "verified_forks.jsonl"
    if path.name != "verified_forks.jsonl":
        raise ValueError("Expected the miner's verified_forks.jsonl and adjacent split.json")
    student = args.fork_student or args.model
    digest = file_hash(path)
    guard, gold = v5.inputs(args)
    items, _ = simpo.load_forks(
        argparse.Namespace(forks=path.parent, student=student), tok, guard, set(gold)
    )
    # Read only the grouping labels from the same verified bytes.
    labels: list[tuple[str, str]] = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        labels.append(("->NAH" if row["tgt_lang"] == "nah" else "NAH->", row["variant"]))
    if not items or len(labels) != len(items) or digest != file_hash(path):
        raise ValueError("Empty or changed training forks")
    provenance = {**PROTECTION, "student": student, "fork_sha256": digest, "count": len(items)}
    return items, labels, provenance


@dataclass
class Attribution:
    embed_dla: Tensor
    mixer_dla: Tensor
    mlp_dla: Tensor
    head_dla: dict[int, Tensor]
    lens: Tensor
    vectors: Tensor
    greedy_bad: Tensor

    @property
    def margin(self) -> Tensor:
        return self.lens[-1]


@torch.inference_mode()
def attribute(model: Any, context: list[int], good: int, bad: int) -> Attribution:
    """One batch-of-one forward. Only the last position of each hook is retained."""
    body, unembed = _get_text_backbone_and_head(model)
    if (
        not context
        or good == bad
        or not 0 <= min(good, bad) <= max(good, bad) < len(unembed.weight)
    ):
        raise ValueError("Expected context and distinct in-vocabulary fork tokens")
    if unembed.bias is not None:
        raise ValueError("Expected a bias-free Qwen3.5 unembedding")
    residuals: list[Tensor] = []
    mixers: list[Tensor] = []
    mlps: list[Tensor] = []
    head_inputs: list[Tensor] = []
    attention: dict[int, Any] = {}

    def capture_input(_module: Any, inputs: tuple[Tensor, ...]) -> None:
        residuals.append(inputs[0][0, -1].float().clone())

    def capture_heads(_module: Any, inputs: tuple[Tensor, ...]) -> None:
        head_inputs.append(inputs[0][0, -1].float().clone())

    def capture_mixer(_module: Any, _inputs: Any, output: Any) -> None:
        delta = output[0] if isinstance(output, tuple) else output
        mixers.append(delta[0, -1].float().clone())

    def capture_mlp(_module: Any, _inputs: Any, output: Tensor) -> None:
        mlps.append(output[0, -1].float().clone())

    with ExitStack() as hooks:
        for i, layer in enumerate(body.layers):
            hooks.callback(layer.register_forward_pre_hook(capture_input).remove)
            if hasattr(layer, "self_attn"):
                mixer = attention[i] = layer.self_attn
                if mixer.o_proj.bias is not None:
                    raise ValueError("Bias cannot be attributed to individual heads")
                hooks.callback(mixer.o_proj.register_forward_pre_hook(capture_heads).remove)
            else:
                mixer = layer.linear_attn
            hooks.callback(mixer.register_forward_hook(capture_mixer).remove)
            hooks.callback(layer.mlp.register_forward_hook(capture_mlp).remove)
        hooks.callback(body.norm.register_forward_pre_hook(capture_input).remove)
        ids = torch.tensor([context], device=unembed.weight.device)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    # Qwen3_5RMSNorm stores the offset from one, initialized at zero.
    readout = (unembed.weight[good].float() - unembed.weight[bad].float()) * (
        1 + body.norm.weight.float()
    )
    states = torch.stack(residuals)
    inv_rms = torch.rsqrt(states.square().mean(-1) + body.norm.eps)
    direction = readout * inv_rms[-1]
    heads: dict[int, Tensor] = {}
    for (index, attn), x in zip(attention.items(), head_inputs, strict=True):
        # x already includes the query-dependent sigmoid gate. Apply W_o.T
        # once to the readout, then contract over each query head's columns.
        projected = attn.o_proj.weight.float().T @ direction
        heads[index] = (x * projected).view(-1, attn.head_dim).sum(-1)

    h = states[:-1]
    scale = inv_rms[:-1]
    lens = (h @ readout) * scale
    # d[(h.u)/rms(h)]/dh, including the radial term and RMSNorm epsilon.
    gradients = scale[:, None] * readout - h * (lens * scale.square() / h.size(-1))[:, None]
    return Attribution(
        states[0] @ direction,
        torch.stack(mixers) @ direction,
        torch.stack(mlps) @ direction,
        heads,
        torch.cat((lens, (logits[good] - logits[bad]).view(1))),
        F.normalize(gradients, dim=-1),
        logits.argmax() == bad,
    )


def _rank(rows: list[Row]) -> Row:
    order = sorted(rows, key=lambda r: r["dla"])
    return {
        "pro_oracle": [r for r in reversed(order) if r["dla"] > 0],
        "anti_oracle": [r for r in order if r["dla"] < 0],
    }


def _summary(rows: list[Attribution]) -> Row:
    if not rows:
        return {"count": 0}
    mixer = torch.stack([r.mixer_dla for r in rows]).double()
    mlp = torch.stack([r.mlp_dla for r in rows]).double()
    embed = torch.stack([r.embed_dla for r in rows]).double()
    lens = torch.stack([r.lens for r in rows]).double()
    positive = lens > 0
    first = positive & (positive.long().cumsum(1) == 1)
    suppressed = positive[:, :-1] & (lens[:, 1:] < 0)
    total = mixer + mlp
    layers: list[Row] = []
    blocks: list[Row] = []
    heads: list[Row] = []
    head_error = 0.0
    for i in range(total.size(1)):
        full = i in rows[0].head_dla
        layers.append(
            {
                "layer": i,
                "dla": total[:, i].mean().item(),
                "mean_abs_dla": total[:, i].abs().mean().item(),
            }
        )
        for kind, values in (("self_attn" if full else "linear_attn", mixer), ("mlp", mlp)):
            blocks.append({"layer": i, "kind": kind, "dla": values[:, i].mean().item()})
        if full:
            scores = torch.stack([r.head_dla[i] for r in rows]).double()
            head_error = max(head_error, (scores.sum(1) - mixer[:, i]).abs().max().item())
            heads.extend(
                {"layer": i, "head": j, "dla": x} for j, x in enumerate(scores.mean(0).tolist())
            )
    return {
        "count": len(rows),
        "greedy_bad_fraction": torch.stack([r.greedy_bad for r in rows]).double().mean().item(),
        "embed_dla": embed.mean().item(),
        "final_margin": lens[:, -1].mean().item(),
        "max_additivity_error": (embed + total.sum(1) - lens[:, -1]).abs().max().item(),
        "max_head_error": head_error,
        "lens_positive_fraction": positive[:, :-1].double().mean(0).tolist(),
        "final_positive_fraction": positive[:, -1].double().mean().item(),
        "first_positive_counts": first.sum(0).tolist(),
        "suppressed_by_layer_counts": suppressed.sum(0).tolist(),
        "override_fraction": (positive[:, :-1].any(1) & (lens[:, -1] < 0)).double().mean().item(),
        "layers": {**_rank(layers), "by_abs_dla": sorted(layers, key=lambda r: -abs(r["dla"]))},
        "blocks": _rank(blocks),
        "heads": _rank(heads),
    }


def probe(args: argparse.Namespace) -> None:
    model, tok = _load(args.model, probe=True)
    items, labels, provenance = _training_forks(args, tok)
    groups: dict[str, list[Attribution]] = defaultdict(list)
    sums: dict[str, Tensor] = {}
    for fork, (direction, variant) in zip(items, labels, strict=True):
        t = fork.index
        result = attribute(model, fork.prompt + fork.good[:t], fork.good[t], fork.bad[t])
        for key in ("all", direction):
            if key not in sums:
                sums[key] = torch.zeros_like(result.vectors)
            sums[key].add_(result.vectors)
        # Retain only small scalar diagnostics per fork.
        result.vectors = torch.empty(0)
        for key in ("all", direction, variant, f"{direction}/{variant}"):
            groups[key].append(result)

    keys = ["all", *DIRECTIONS, *v5.VARS, *(f"{d}/{v}" for d in DIRECTIONS for v in v5.VARS)]
    summaries = {key: _summary(groups[key]) for key in keys}
    # Keep transitions traceable to the verified JSONL without copying any text.
    curves = torch.stack([r.lens for r in groups["all"]]).tolist()
    transitions: list[Row] = []
    for n, (fork, curve) in enumerate(zip(items, curves, strict=True), start=1):
        transitions.append(
            {
                "line": n,
                "t_star": fork.index,
                "first_positive_point": next((i for i, m in enumerate(curve) if m > 0), None),
                "suppression_layers": [
                    i for i, (before, after) in enumerate(pairwise(curve)) if before > 0 > after
                ],
                "final_margin": curve[-1],
            }
        )
    vectors = {key: (value / len(groups[key])).cpu() for key, value in sums.items()}
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / "steering_vectors.pt"
    torch.save(vectors, path)
    _write(
        out / "mech_interp_report.json",
        {
            "model": args.model,
            "training": provenance,
            "groups": summaries,
            "lens_points": "Zero-based pre-block inputs followed by the final logits",
            "transitions": transitions,
            "steering": {
                "method": "mean unit gradient of pre-block RMSNorm good-minus-bad lens margin",
                "shape": list(vectors["all"].shape),
                "counts": {k: len(groups[k]) for k in vectors},
                "file": path.name,
                "sha256": file_hash(path),
            },
        },
    )


def _report(args: argparse.Namespace) -> Row:
    report = json.loads(args.report.read_text())
    training = report["training"]
    if (
        report["model"] != args.model
        or any(training.get(k) != v for k, v in PROTECTION.items())
        or not training.get("fork_sha256")
        or training["count"] <= 0
        or training["count"] != report["groups"]["all"]["count"]
    ):
        raise ValueError("Model or verified training provenance mismatch")
    return report


def _top_layers(report: Row, k: int) -> list[int]:
    ranking = report["groups"]["all"]["layers"]["by_abs_dla"]
    if not 1 <= k <= len(ranking):
        raise ValueError("Invalid number of target layers")
    return [r["layer"] for r in ranking[:k]]


@contextmanager
def damp(model: Any, targets: list[Row], scale: float) -> Generator[None]:
    """Temporary weight fold. Restore from exact copies even for scale zero or exceptions."""
    body, _ = _get_text_backbone_and_head(model)
    if not 0 <= scale <= 1:
        raise ValueError("Invalid damping scale")
    with torch.no_grad(), ExitStack() as restore:
        for target in targets:
            layer = body.layers[target["layer"]]
            if "head" in target:
                attn = layer.self_attn
                width = attn.head_dim
                start = target["head"] * width
                weight = attn.o_proj.weight[:, start : start + width]
                if weight.size(1) != width or start < 0:
                    raise ValueError("Invalid query head")
            elif target["kind"] == "linear_attn":
                weight = layer.linear_attn.out_proj.weight
            elif target["kind"] == "mlp":
                weight = layer.mlp.down_proj.weight
            else:
                raise ValueError("Expected query head, GDN or MLP")
            restore.callback(weight.copy_, weight.clone())
            weight.mul_(scale)
        yield


@contextmanager
def steer(model: Any, layers: list[int], vectors: Tensor, alpha: float) -> Generator[None]:
    """Add to the predicting token during prefill and every cached decoding step."""
    body, _ = _get_text_backbone_and_head(model)

    def hook(_module: Any, inputs: tuple[Tensor, ...], *, delta: Tensor) -> tuple[Tensor, ...]:
        h = inputs[0].clone()
        h[:, -1].add_(delta)
        return (h, *inputs[1:])

    with ExitStack() as hooks:
        for index in layers:
            delta = (vectors[index] * alpha).to(body.norm.weight)
            handle = body.layers[index].register_forward_pre_hook(partial(hook, delta=delta))
            hooks.callback(handle.remove)
        yield


def _configs(args: argparse.Namespace, report: Row) -> list[Row]:
    if args.mode == "steer":
        layers = _top_layers(report, args.top_layers)
        sets = [[i] for i in layers]
        if len(layers) > 1:
            sets.append(layers)
        return [
            {
                "mode": "steer",
                "layers": indices,
                "alpha": alpha,
                "direction_conditioned": args.direction_conditioned,
            }
            for indices in sets
            for alpha in ALPHAS
        ]
    group = report["groups"]["all"]
    if args.target == "heads":
        ranked = group["heads"]["anti_oracle"]
    else:
        kinds = {"blocks": {"linear_attn", "mlp"}, "gdn": {"linear_attn"}, "mlp": {"mlp"}}
        ranked = [r for r in group["blocks"]["anti_oracle"] if r["kind"] in kinds[args.target]]
    if args.top_k < 1 or not ranked:
        raise ValueError("Need positive top-k and at least one negative-DLA target")
    return [{"mode": "damp", "targets": ranked[: args.top_k], "scale": s} for s in SCALES]


def _evaluate(
    model: Any,
    tok: Any,
    dev: Row,
    vectors: dict[str, Tensor],
    config: Row,
    samples: int,
    batch_size: int,
) -> Row:
    # A direction-conditioned batch must be homogeneous. Combine at the
    # benchmark level, preserving evaluate_suite's unweighted split macro-mean.
    results: Row = {}
    means: Row = {}
    for direction in DIRECTIONS:
        keys = sorted(
            k for k, rows in dev.items() if (rows[0]["tgt_lang"] == "nah") == (direction == "->NAH")
        )
        with ExitStack() as intervention:
            if config["mode"] == "damp":
                intervention.enter_context(damp(model, config["targets"], config["scale"]))
            elif config["mode"] == "steer":
                key = direction if config["direction_conditioned"] else "all"
                intervention.enter_context(
                    steer(model, config["layers"], vectors[key], config["alpha"])
                )
            metrics = evaluate_suite(
                model,
                tok,
                dev,
                bench_keys=keys,
                max_samples=samples,
                batch_size=batch_size,
                max_new_tokens=simpo.LIMIT,
            )
        results.update({k: v["chrfpp"] for k, v in metrics["benchmarks"].items()})
        if direction == "->NAH":
            means["mean_chrfpp_to_nah"] = metrics["mean_chrfpp_to_nah"]
            means["mean_chrfpp_to_nah_inali"] = metrics["mean_chrfpp_to_nah_inali"]
        else:
            means["mean_chrfpp_from_nah"] = metrics["mean_chrfpp_from_nah"]
    return {
        "config": config,
        "dev_samples": samples,
        "mean_chrfpp_all": round(sum(results.values()) / len(results), 2),
        **means,
        "benchmarks": results,
    }


def causal_eval(args: argparse.Namespace) -> None:
    report = _report(args)
    if file_hash(args.vectors) != report["steering"]["sha256"]:
        raise ValueError("Steering vectors do not match this report")
    vectors = torch.load(args.vectors, map_location="cpu", weights_only=True)
    configs = _configs(args, report)
    if args.direction_conditioned and (
        args.mode != "steer" or not set(DIRECTIONS) <= vectors.keys()
    ):
        raise ValueError("Directional steering requires verified forks in both directions")
    data = json.loads(v5.checked(args.benchmarks, v5.BENCH_HASH).read_text())
    dev = {k: v for k, v in data.items() if "_dev_" in k and "_test_" not in k}
    if len(dev) != 14 or min(args.dev_samples, args.eval_batch_size) < 1:
        raise ValueError("Need 14 dev splits and positive sample and batch sizes")
    model, tok = _load(args.model)
    _set_use_cache(model, True)
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    table: list[Row] = []
    result: Row = {"model": args.model, "training": report["training"], "sweep": table}

    def run(config: Row, n: int) -> Row:
        row = _evaluate(model, tok, dev, vectors, config, n, args.eval_batch_size)
        table.append(row)
        _write(out / "causal_eval.json", result)
        return row

    limit = min(50, args.dev_samples)
    base = run({"mode": "baseline"}, limit)
    best = max((run(c, limit) for c in configs), key=lambda r: r["mean_chrfpp_all"])
    config = best["config"]
    if limit < args.dev_samples:
        base = run(base["config"], args.dev_samples)
        best = run(config, args.dev_samples)
    gain = round(best["mean_chrfpp_all"] - base["mean_chrfpp_all"], 2)
    result.update(best_intervention=config, delta_chrfpp_all=gain, exported=None)
    if args.export_best and gain > 0:
        if args.mode == "damp":
            with damp(model, config["targets"], config["scale"]):
                model.save_pretrained(out / "merged")
                tok.save_pretrained(out / "merged")
            result["exported"] = "merged"
        else:
            result["export_reason"] = "Last-token steering cannot fold into bias-free Qwen3.5"
    _write(out / "causal_eval.json", result)


def attach_targeted_lora(model: Any, layers: list[int]) -> None:
    body, _ = _get_text_backbone_and_head(model)
    if (
        not layers
        or len(layers) != len(set(layers))
        or not set(layers) <= set(range(len(body.layers)))
    ):
        raise ValueError("Invalid selected layers")
    model.requires_grad_(False)
    for index in layers:
        stats = apply_4b_rslora(body.layers[index], r=16, alpha=32)
        if not stats["trainable_params"]:
            raise ValueError(f"No adapter targets in layer {index}")
    fs.tune_training(model, checkpoint_every=1)
    _set_use_cache(model, False)


def train(args: argparse.Namespace) -> None:
    report = _report(args)
    layers = _top_layers(report, args.top_layers)
    torch.manual_seed(args.seed)
    model, tok = _load(args.model)
    items, _, provenance = _training_forks(args, tok)
    if provenance != report["training"]:
        raise ValueError("Training forks do not match attribution report")
    attach_targeted_lora(model, layers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write(
        args.output_dir / "selection.json",
        {
            "model": args.model,
            "layers": layers,
            "training": provenance,
        },
    )
    v5.fit(args, model, tok, items, simpo.fork_loss)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    probe_cmd = sub.add_parser("dla-probe")
    evaluate = sub.add_parser("causal-eval")
    learner = sub.add_parser("dla-targeted-lora")
    for cmd, run in ((probe_cmd, probe), (evaluate, causal_eval), (learner, train)):
        cmd.set_defaults(run=run)
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--output-dir", type=Path, required=True)
    for cmd in (probe_cmd, learner):
        v5.common(cmd)
        cmd.add_argument("--forks", required=True, type=Path)
        cmd.add_argument("--fork-student", help="Mining checkpoint if different from --model")
    for cmd in (evaluate, learner):
        cmd.add_argument("--report", type=Path, required=True)
        cmd.add_argument("--top-layers", type=int, default=6 if cmd is learner else 1)
        cmd.add_argument("--eval-batch-size", type=int, default=16)
        cmd.add_argument(
            "--dev-samples",
            type=int,
            default=150,
            help="Per split. Causal sweep uses up to 50 then confirms up to this cap.",
        )
    evaluate.add_argument("--vectors", type=Path, required=True)
    evaluate.add_argument("--benchmarks", type=Path, default=v5.BENCH)
    evaluate.add_argument("--mode", choices=("damp", "steer"), required=True)
    evaluate.add_argument("--target", choices=("heads", "blocks", "gdn", "mlp"), default="heads")
    evaluate.add_argument("--top-k", type=int, default=4)
    evaluate.add_argument("--direction-conditioned", action="store_true")
    evaluate.add_argument("--export-best", action="store_true")
    learner.add_argument("--lr", type=float, default=1e-6)
    learner.add_argument("--batch-size", type=int, default=16)
    learner.add_argument("--micro-batch", type=int, default=2)
    learner.add_argument("--epochs", type=int, default=2)
    learner.add_argument("--max-steps", type=int, default=64)
    learner.add_argument("--eval-every", type=int, default=32)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
