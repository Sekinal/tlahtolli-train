r"""Resident evolutionary task-vector search for the Qwen3.5-4B fleet.

    uv run python -m tlahtolli_train.evo_merge_4b --output-dir runs/evo1
    uv run python -m tlahtolli_train.evo_merge_4b --algo cmaes --objective to_nah \
        --variant-id checkpoints/Tlahtolli-VariantID-4B --output-dir runs/evo2

Use the frontier_stack environment (Transformers 5.2, torch, FLA and SacreBLEU).
On CUDA the live model, immutable text base and all BF16 deltas stay in VRAM.
The default dense path fuses accumulation and rounding in a single Triton pass.
The CPU path is a reference for small models. Vision stays at the base weights.
Only the screen drives evolution. The frozen shortlist gets one full decode each,
from which we report both disjoint validation and inclusive full-dev metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from safetensors import safe_open

from tlahtolli_train import frontier_stack as fs
from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key, to_inali_norm

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from torch import Tensor

type Array = np.ndarray[Any, np.dtype[np.float64]]
type Row = dict[str, str]
type Suite = dict[str, list[Row]]
type Indices = dict[str, list[int]]

_PREFIX = "Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b"
BASE = _PREFIX + "-preview"
SPECIALISTS = (
    _PREFIX + "-rl11-preview",
    _PREFIX + "-fork-fwd-preview",
    _PREFIX + "-fork-rev-preview",
    "Thermostatic/tlahtolli-synth-4b-preview",
    "Thermostatic/tlahtolli-embed-4b-preview",
)
BLOCKS = (
    "embed_tokens",
    *(f"depth_{i}_{kind}" for i in range(4) for kind in ("gdn", "full")),
    "final_norm_lm_head",
)
ROLES = ("all", "to_nah", "from_nah")


@dataclass(frozen=True)
class Genome:
    weights: list[list[float]]
    scale: float = 1.0
    cuts: tuple[int, int, int] = (8, 16, 24)
    trim: str = "none"
    density: float = 1.0
    consensus: bool = False


@dataclass(frozen=True)
class Space:
    """Unit-cube genes encode weights in [-0.5, 1.5], scale in [0, 2],
    cuts up to three layers either side of a quartile, and optional sparsity.
    """

    models: int
    depth: int
    dynamic: bool
    trim: str
    signs: str

    def encode(self, weights: Array) -> Array:
        genes = [*((weights.ravel() + 0.5) / 2), 0.5]
        if self.dynamic:
            genes.extend([0.5] * 3)
        if self.trim != "none":
            genes.append(1.0)
        if self.signs == "evolve":
            genes.append(0.25)
        return np.array(genes)

    def decode(self, genes: Array) -> Genome:
        # Each moving cut stays within its own interval, with no permutation ambiguity.
        n = len(BLOCKS) * self.models
        weights = (2 * genes[:n] - 0.5).reshape(-1, self.models).tolist()
        scale = float(2 * genes[n])
        i = n + 1
        radius = max(0, self.depth // 8 - 1)

        def cut(j: int) -> int:
            offset = round(float(2 * genes[i + j] - 1) * radius) if self.dynamic else 0
            return (j + 1) * self.depth // 4 + offset

        cuts = (cut(0), cut(1), cut(2))
        i += 3 * self.dynamic
        density = float(0.1 + 0.9 * genes[i]) if self.trim != "none" else 1.0
        signs = bool(genes[-1] >= 0.5) if self.signs == "evolve" else self.signs == "on"
        return Genome(weights, scale, cuts, self.trim, density, signs)


def text_key(name: str) -> str:
    """Canonicalize conditional LM, causal LM and bare AutoModel encoder keys."""
    return name.removeprefix("model.").removeprefix("language_model.")


def block_index(name: str, layer_types: Sequence[str], cuts: tuple[int, int, int]) -> int:
    key = text_key(name)
    if key.startswith("embed_tokens."):
        return 0
    if key.startswith(("norm.", "lm_head.")):
        return len(BLOCKS) - 1
    if key.startswith("layers."):
        layer = int(key.split(".")[1])
        kind = layer_types[layer]
        if kind not in ("linear_attention", "full_attention"):
            raise ValueError(f"Unknown layer type {kind}")
        return 1 + 2 * bisect_right(cuts, layer) + int(kind == "full_attention")
    raise ValueError(f"Unexpected text parameter {name}")


def _specialist(source: str) -> Iterator[tuple[str, Tensor]]:
    """Stream one specialist once. Bare encoders can omit the tied output head."""
    directory = Path(source)
    if not directory.is_dir():
        from huggingface_hub import snapshot_download

        directory = Path(snapshot_download(source, allow_patterns=["model*.safetensors"]))
    single = directory / "model.safetensors"
    files = [single] if single.exists() else sorted(directory.glob("model-*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No model safetensors in {source}")
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as shard:
            for name in sorted(shard.keys()):
                key = text_key(name)
                if not key.startswith("visual."):
                    yield key, shard.get_tensor(name)


if TYPE_CHECKING:
    _dense_kernel: Any
elif torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _dense_kernel(base, deltas, weights, output, size, K: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < size
        value = tl.zeros((BLOCK,), tl.float32)
        # K * vocab * hidden exceeds signed int32 for the shared embedding.
        stride = size.to(tl.int64)
        for j in tl.static_range(K):
            delta = tl.load(deltas + j * stride + idx, valid, 0).to(tl.float32)
            value += tl.load(weights + j) * delta
        original = tl.load(base + idx, valid, 0).to(tl.float32)
        tl.store(output + idx, original + value, valid)


def merge_tensor(
    base: Tensor,
    deltas: Tensor,
    weights: list[float] | Tensor,
    genome: Genome,
    generator: torch.Generator,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """FP32 reference and sparse path. TIES elects by weighted mass, then
    averages nonzero agreeing contributions. An exact vote tie leaves the base.
    DARE uses common random numbers across candidates, including at export.
    """
    if not 0 < genome.density <= 1 or genome.trim not in ("none", "ties", "dare"):
        raise ValueError("Invalid trim or density")
    if len(weights) != len(deltas):
        raise ValueError("Expected one weight per delta")
    if out is None:
        out = torch.empty_like(base)
    coeff = torch.as_tensor(weights, device=base.device, dtype=torch.float32)[:, None]
    flat = deltas.view(len(weights), -1)
    threshold = None
    if genome.trim == "ties" and genome.density < 1:
        # One threshold per specialist and tensor, independent of chunk boundaries.
        # All ties at the magnitude threshold survive.
        k = base.numel() - math.ceil(base.numel() * genome.density) + 1
        threshold = torch.stack([d.float().abs().kthvalue(k).values for d in flat])[:, None]
    # Bound scratch even on the 635M-element shared embedding.
    width = 4 * 1024**2
    for start in range(0, base.numel(), width):
        chunk = slice(start, start + width)
        x = flat[:, chunk].to(dtype=torch.float32, copy=True)
        if threshold is not None:
            x.masked_fill_(x.abs() < threshold, 0)
        elif genome.trim == "dare" and genome.density < 1:
            mask = torch.rand(x.shape, device=x.device, generator=generator) < genome.density
            x.mul_(mask).div_(genome.density)
        x.mul_(coeff)
        total = x.sum(dim=0)
        if genome.consensus:
            agree = (x.sign() == total.sign()) & (x != 0)
            x.masked_fill_(~agree, 0)
            total = x.sum(dim=0) / agree.sum(dim=0).clamp_min_(1)
        out.view(-1)[chunk].copy_(total.mul_(genome.scale).add_(base.view(-1)[chunk]))
    return out


@dataclass
class ParameterBank:
    live: Tensor
    base: Tensor
    deltas: Tensor


class DeltaEngine:
    """Own immutable base and task vectors alongside one live HF model."""

    def __init__(self, model: Any, sources: Sequence[str], seed: int):
        self.model = model.eval().requires_grad_(False)
        self.device = model.device
        self.types = model.config.get_text_config().layer_types
        self.count = len(sources)
        self.seed = seed
        self.bank: dict[str, ParameterBank] = {}
        # named_parameters removes aliases. A tied lm_head follows embed_tokens.
        for name, p in model.named_parameters():
            key = text_key(name)
            if key.startswith("visual."):
                continue
            block_index(key, self.types, (8, 16, 24))
            if not p.is_contiguous():
                raise ValueError(f"Non-contiguous parameter {name}")
            deltas = p.new_empty((self.count, *p.shape))
            self.bank[key] = ParameterBank(p, p.detach().clone(), deltas)
        for j, source in enumerate(sources):
            missing = set(self.bank)
            for key, tensor in _specialist(source):
                if key == "lm_head.weight" and key not in self.bank:
                    continue
                if key not in missing or tensor.shape != self.bank[key].base.shape:
                    raise ValueError(f"{source} incompatible or repeated parameter {key}")
                missing.remove(key)
                slot = self.bank[key]
                slot.deltas[j].copy_(tensor.to(self.device, dtype=torch.float32).sub(slot.base))
            if missing:
                raise ValueError(f"{source} missing {sorted(missing)[:3]}")
            print(f"Resident {j + 1}/{self.count} {source}", flush=True)

    def apply(self, genome: Genome) -> None:
        if len(genome.weights) != len(BLOCKS) or any(len(w) != self.count for w in genome.weights):
            raise ValueError("Wrong genome shape")
        rng = torch.Generator(device=self.device).manual_seed(self.seed)
        dense = self.device.type == "cuda" and not genome.consensus and genome.density == 1
        coeff = torch.tensor(genome.weights, device=self.device, dtype=torch.float32)
        if dense:
            coeff.mul_(genome.scale)
        for key, slot in self.bank.items():
            group = block_index(key, self.types, genome.cuts)
            if dense:
                n = slot.live.numel()
                _dense_kernel[((n + 1023) // 1024,)](
                    slot.base, slot.deltas, coeff[group], slot.live, n, self.count, 1024
                )
            else:
                merge_tensor(slot.base, slot.deltas, coeff[group], genome, rng, out=slot.live)

    def export(self, tokenizer: Any, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        self.model.save_pretrained(directory, safe_serialization=True)
        tokenizer.save_pretrained(directory)


def require_dev(key: str) -> None:
    # Explicit exception remains active under python -O.
    if "_dev_" not in key or "test" in key.casefold().split("_"):
        raise AssertionError(f"Refusing non-dev split {key}")


def load_dev(path: Path) -> Suite:
    """Decode only dev arrays in the mixed JSON object. Skip other arrays
    lexically so no locked row, even a reference, becomes a Python object.
    """
    raw = path.read_text(encoding="utf-8").strip()
    decoder = json.JSONDecoder()
    tokens = re.compile(r'"(?:[^"\\]++|\\.)*"|\[|\]')
    dev: Suite = {}
    if not raw.startswith("{") or not raw.endswith("}"):
        raise ValueError("Expected a benchmark object")
    pos = 1
    while pos < len(raw) - 1:
        while raw[pos].isspace():
            pos += 1
        key, pos = decoder.raw_decode(raw, pos)
        prefix = re.compile(r"\s*:\s*(?=\[)").match(raw, pos)
        if not prefix or not isinstance(key, str):
            raise ValueError("Expected a split name and row array")
        pos = prefix.end()
        if "_dev_" in key:
            require_dev(key)
            rows, pos = decoder.raw_decode(raw, pos)
            if key in dev or not rows:
                raise ValueError(f"Duplicate or empty split {key}")
            dev[key] = rows
        else:
            depth = 0
            for token in tokens.finditer(raw, pos):
                depth += int(token[0] == "[") - int(token[0] == "]")
                if depth == 0:
                    pos = token.end()
                    break
            else:
                raise ValueError("Unterminated split")
        sep = re.compile(r"\s*([,}])").match(raw, pos)
        if not sep:
            raise ValueError("Invalid split separator")
        pos = sep.end()
        if sep[1] == "}":
            break
    if not dev or pos != len(raw):
        raise ValueError("Expected a nonempty dev suite")
    return dict(sorted(dev.items()))


@dataclass(frozen=True)
class Partition:
    screen: Indices
    validation: Indices
    full: Indices


def partition(dev: Suite, per_split: int, seed: int) -> Partition:
    """One-based odd rows supply the fixed screen. Exclude both directions
    and cross-split text duplicates from the even validation rows.
    """
    rng = np.random.default_rng(seed)
    screen: Indices = {}
    validation: Indices = {}
    full: Indices = {}
    seen: set[str] = set()
    canonical = lru_cache(maxsize=None)(dedup_key)

    def sides(row: Row) -> set[str]:
        return {canonical(row["src"]), canonical(row["tgt"])}

    for key, rows in dev.items():
        require_dev(key)
        if min(len(rows) // 2, per_split) < 1 or (len(rows) + 1) // 2 < per_split:
            raise ValueError(f"Too few rows or invalid screen size for {key}")
        full[key] = list(range(len(rows)))
        screen[key] = sorted(rng.choice(full[key][::2], per_split, replace=False).tolist())
        for i in screen[key]:
            seen.update(sides(rows[i]))
    for key, rows in dev.items():
        validation[key] = [i for i in full[key][1::2] if seen.isdisjoint(sides(rows[i]))]
        if not validation[key]:
            raise ValueError(f"No independent validation examples for {key}")
    return Partition(screen, validation, full)


@dataclass(frozen=True)
class Scores:
    to_nah: float
    from_nah: float
    to_nah_inali: float

    def vector(self) -> tuple[float, float, float]:
        return self.to_nah, self.from_nah, self.to_nah_inali

    def scalar(self, objective: str, to_weight: float = 0.5) -> float:
        if objective == "all":
            return to_weight * self.to_nah + (1 - to_weight) * self.from_nah
        return {"to_nah": self.to_nah, "from_nah": self.from_nah}[objective]

    def report(self) -> dict[str, float]:
        return {"all": self.scalar("all"), **asdict(self)}


@dataclass
class Evaluation:
    scores: Scores
    splits: dict[str, dict[str, float]]
    behavior: list[float]
    merge_seconds: float | None = None


class Evaluator:
    def __init__(self, model: Any, tokenizer: Any, dev: Suite, batch_size: int, limit: int):
        from sacrebleu.metrics.chrf import CHRF

        self.tokenizer = tokenizer
        self.dev = dev
        self.limit = limit
        self.metric = CHRF(word_order=2)
        self.prefixes: dict[str, list[list[int]]] = {}
        self.to_nah: dict[str, bool] = {}
        for key, rows in dev.items():
            require_dev(key)
            self.to_nah[key] = rows[0]["tgt_lang"] == "nah"
            if any(
                (r["tgt_lang"] == "nah") != self.to_nah[key]
                or (r["src_lang"] == "nah") == self.to_nah[key]
                for r in rows
            ):
                raise ValueError(f"Mixed or invalid direction in {key}")
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": build_prompt(row)}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in rows
            ]
            self.prefixes[key] = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        if len(set(self.to_nah.values())) != 2:
            raise ValueError("Need both translation directions")
        eos = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id
        self.decoder = fs.FastCompactingGenerator(
            model, pad=eos if pad is None else pad, eos=eos, batch_size=batch_size
        )

    def predict(self, indices: Indices) -> dict[str, dict[int, str]]:
        batch: list[list[int]] = []
        for key, ids in indices.items():
            require_dev(key)
            batch.extend(self.prefixes[key][i] for i in ids)
        tokens = self.decoder.generate(batch, max_new_tokens=self.limit)
        texts = iter(self.tokenizer.batch_decode(tokens, skip_special_tokens=True))
        return {k: {i: clean_generation(next(texts)) for i in ids} for k, ids in indices.items()}

    def score(
        self, indices: Indices, predictions: dict[str, dict[int, str]], *, behavior: bool = False
    ) -> Evaluation:
        details: dict[str, dict[str, float]] = {}
        sentences: list[float] = []
        forward: list[float] = []
        reverse: list[float] = []
        normalized: list[float] = []
        for key, ids in indices.items():
            require_dev(key)
            preds = [predictions[key][i] for i in ids]
            refs = [self.dev[key][i]["tgt"] for i in ids]
            raw = self.metric.corpus_score(preds, [refs]).score
            details[key] = {"n": len(ids), "chrfpp": raw}
            if self.to_nah[key]:
                forward.append(raw)
                inali = self.metric.corpus_score(
                    list(map(to_inali_norm, preds)), [list(map(to_inali_norm, refs))]
                ).score
                normalized.append(inali)
                details[key]["chrfpp_inali"] = inali
            else:
                reverse.append(raw)
            if behavior:
                sentences.extend(
                    self.metric.sentence_score(p, [r]).score
                    for p, r in zip(preds, refs, strict=True)
                )
        scores = Scores(*(sum(v) / len(v) for v in (forward, reverse, normalized)))
        return Evaluation(scores, details, sentences)


def non_dominated_sort(points: Array) -> list[list[int]]:
    """Maximize all objectives. Identical scores do not dominate each other."""
    ge = points[:, None, :] >= points[None, :, :]
    dominates = ge.all(axis=2) & ~ge.all(axis=2).T
    counts = dominates.sum(axis=0)
    fronts: list[list[int]] = []
    while (front := np.flatnonzero(counts == 0)).size:
        fronts.append(front.tolist())
        counts[front] = -1
        counts -= dominates[front].sum(axis=0)
    return fronts


def crowding_distance(points: Array) -> Array:
    """Normalized neighbor gaps for a single front. Ignore constant axes."""
    distance = np.zeros(len(points))
    if len(points) <= 2:
        distance.fill(np.inf)
        return distance
    for axis in points.T:
        order = np.argsort(axis, kind="stable")
        values = axis[order]
        span = values[-1] - values[0]
        if span > 0:
            distance[order[[0, -1]]] = np.inf
            distance[order[1:-1]] += (values[2:] - values[:-2]) / span
    return distance


def pair(behavior: Array, rng: np.random.Generator) -> tuple[int, int]:
    """M2N2 resource sharing and conditional attraction (Abrantes et al.,
    https://arxiv.org/abs/2508.16204, equations 3 and 4).
    """
    resource = behavior.max(axis=0) / (behavior.sum(axis=0) + 1e-12)
    fitness = behavior @ resource
    first = int(rng.choice(len(fitness), p=fitness / fitness.sum() if fitness.any() else None))
    attraction = np.maximum(behavior - behavior[first], 0) @ resource
    if not attraction.any():
        attraction.fill(1)
        attraction[first] = 0
    return first, int(rng.choice(len(fitness), p=attraction / attraction.sum()))


def breed(a: Array, b: Array, rng: np.random.Generator) -> Array:
    """Random SBX sibling (eta 10), then bounded polynomial mutation (eta 20)."""
    u = rng.random(a.size)
    beta = np.where(u < 0.5, 2 * u, 0.5 / (1 - u)) ** (1 / 11)
    beta *= rng.choice([-1, 1], a.size)
    x = np.clip((a + b + beta * (a - b)) / 2, 0, 1)
    mask = rng.random(a.size) < 1 / a.size
    r = rng.random(a.size)
    delta = np.where(
        r < 0.5,
        np.maximum(0, 2 * r + (1 - 2 * r) * (1 - x) ** 21) ** (1 / 21) - 1,
        1 - np.maximum(0, 2 * (1 - r) + (2 * r - 1) * x**21) ** (1 / 21),
    )
    return np.clip(x + mask * delta, 0, 1)


class CMAES:
    """Full covariance CMA-ES with cumulative step-size and rank-one + rank-mu updates.
    Keep samples in latent space. Only bound the phenotype passed to the evaluator.
    """

    def __init__(self, mean: Array, population: int):
        self.mean = mean
        self.population = population
        n = mean.size
        self.cov = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.sigma = 0.08
        self.generation = 0
        mu = population // 2
        weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.weights = weights / weights.sum()
        m = self.mu_eff = float(1 / (self.weights @ self.weights))
        self.cc = (4 + m / n) / (n + 4 + 2 * m / n)
        self.cs = (m + 2) / (n + m + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + m)
        self.cmu = min(1 - self.c1, 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.damping = 1 + 2 * max(0, math.sqrt((m - 1) / (n + 1)) - 1) + self.cs
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

    def ask(self, rng: np.random.Generator) -> Array:
        eig, basis = np.linalg.eigh(self.cov)
        std = np.sqrt(np.maximum(eig, 1e-16))
        self.whiten = (basis / std) @ basis.T
        noise = rng.standard_normal((self.population, self.mean.size))
        self.steps = (noise * std) @ basis.T
        return np.clip(self.mean + self.sigma * self.steps, 0, 1)

    def tell(self, fitness: list[float]) -> list[int]:
        order = np.argsort(-np.asarray(fitness))[: len(self.weights)]
        best = self.steps[order]
        step = self.weights @ best
        self.generation += 1
        self.mean = self.mean + self.sigma * step
        cs, cc = self.cs, self.cc
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * self.mu_eff) * (self.whiten @ step)
        ratio = float(np.linalg.norm(self.ps)) / self.chi
        active = ratio / math.sqrt(1 - (1 - cs) ** (2 * self.generation)) < 1.4 + 2 / (
            self.mean.size + 1
        )
        self.pc = (1 - cc) * self.pc + active * math.sqrt(cc * (2 - cc) * self.mu_eff) * step
        decay = 1 - self.c1 - self.cmu + (not active) * self.c1 * cc * (2 - cc)
        self.cov = (
            decay * self.cov
            + self.c1 * np.outer(self.pc, self.pc)
            + self.cmu * (best.T * self.weights) @ best
        )
        self.sigma *= math.exp(cs / self.damping * (ratio - 1))
        return order.tolist()


@dataclass
class Candidate:
    uid: int
    generation: int
    parents: list[int]
    genes: list[float]
    genome: Genome
    screen: Evaluation
    seconds: float


def select(pool: list[Candidate], limit: int | None = None) -> list[Candidate]:
    """Elitist survivor selection, or the uncapped first front for the archive."""
    points = np.array([c.screen.scores.vector() for c in pool])
    fronts = non_dominated_sort(points)
    if limit is None:
        return [pool[i] for i in fronts[0]]
    survivors: list[Candidate] = []
    for front in fronts:
        if len(survivors) + len(front) > limit:
            distances = crowding_distance(points[front])
            survivors.extend(
                pool[front[i]] for i in np.argsort(-distances)[: limit - len(survivors)]
            )
            break
        survivors.extend(pool[i] for i in front)
        if len(survivors) == limit:
            break
    return survivors


def _initial(space: Space, index: int, rng: np.random.Generator) -> Array:
    if index < space.models:
        weights = np.tile(np.eye(space.models)[index], (len(BLOCKS), 1))
    else:
        weights = rng.dirichlet(np.ones(space.models), len(BLOCKS))
    genes = space.encode(weights)
    if index >= space.models:
        # Seed variation in the cut, density and sign genes as well as layer weights.
        start = len(BLOCKS) * space.models + 1
        genes[start:] = rng.random(genes.size - start)
    return genes


def search(
    space: Space,
    args: argparse.Namespace,
    evaluate: Callable[[Genome], Evaluation],
    log: Callable[[Candidate], None],
) -> list[Candidate]:
    rng = np.random.default_rng(args.seed)
    size = args.population
    population: list[Candidate] = []
    archive: list[Candidate] = []
    center = space.encode(np.full((len(BLOCKS), space.models), 1 / space.models))
    if space.signs == "evolve":
        center[-1] = 0.5
    strategy = CMAES(center, size) if args.algo == "cmaes" else None
    elites: list[int] = []
    for generation in range(args.generations):
        batch: list[Candidate] = []
        samples = strategy.ask(rng) if strategy else None
        behavior = np.array([c.screen.behavior for c in population])
        for j in range(size):
            parents: list[int] = []
            if samples is not None:
                genes, parents = samples[j], elites
            elif generation == 0:
                genes = _initial(space, j, rng)
            else:
                a, b = (population[i] for i in pair(behavior, rng))
                parents = [a.uid, b.uid]
                genes = breed(np.array(a.genes), np.array(b.genes), rng)
            genome = space.decode(genes)
            start = time.perf_counter()
            screen = evaluate(genome)
            candidate = Candidate(
                generation * size + j,
                generation,
                parents,
                genes.tolist(),
                genome,
                screen,
                time.perf_counter() - start,
            )
            batch.append(candidate)
            log(candidate)
        archive = select(archive + batch)
        if strategy:
            selected = strategy.tell(
                [c.screen.scores.scalar(args.objective, args.to_weight) for c in batch]
            )
            elites = [batch[i].uid for i in selected]
        else:
            population = select(population + batch, size)
    return archive


def shortlist(
    archive: list[Candidate], top_k: int, priority: str, to_weight: float = 0.5
) -> list[Candidate]:
    """Cover each role first, then fill by balanced chrF++ without duplicate genomes."""
    champions = [max(archive, key=lambda c: c.screen.scores.scalar(priority, to_weight))]
    champions.extend(max(archive, key=lambda c, r=r: c.screen.scores.scalar(r)) for r in ROLES)
    ranked = sorted(archive, key=lambda c: c.screen.scores.scalar("all"), reverse=True)
    result: list[Candidate] = []
    for candidate in champions + ranked:
        if all(c.genome != candidate.genome for c in result):
            result.append(candidate)
        if len(result) == top_k:
            break
    return result


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8"
    )


def run(args: argparse.Namespace) -> None:
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    dev = load_dev(args.benchmarks)
    if len(dev) < 14:
        raise ValueError(f"Expected at least 14 dev splits, got {len(dev)}")
    parts = partition(dev, args.per_split, args.seed)
    sources = list(args.specialists)
    if args.variant_id:
        if not args.variant_id.is_dir():
            raise FileNotFoundError(args.variant_id)
        sources.append(str(args.variant_id))
    output: Path = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory, found {output}")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    config = AutoConfig.from_pretrained(args.base)
    layer_types = config.get_text_config().layer_types
    if (
        layer_types.count("linear_attention") != 24
        or layer_types.count("full_attention") != 8
        or len(layer_types) != 32
    ):
        raise ValueError("Expected Qwen3.5-4B with 24 GDN and 8 full attention layers")
    loader: Any = (
        AutoModelForImageTextToText if config.model_type == "qwen3_5" else AutoModelForCausalLM
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = loader.from_pretrained(
        args.base,
        config=config,
        dtype=torch.bfloat16 if cuda else torch.float32,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).to(device)
    dispatch = fs.patch_gdn(model, require_triton=cuda)
    engine = DeltaEngine(model, sources, args.seed)
    evaluator = Evaluator(model, tokenizer, dev, args.batch_size, args.max_new_tokens)
    space = Space(len(sources), len(layer_types), not args.fixed_cuts, args.trim, args.consensus)
    write_json(
        output / "run.json",
        {
            "arguments": vars(args),
            "sources": sources,
            "blocks": BLOCKS,
            "layer_types": layer_types,
            "dispatch": dispatch,
            "indices": asdict(parts),
            "tied_head": "lm_head.weight" not in engine.bank,
        },
    )

    def fitness(genome: Genome) -> Evaluation:
        start = time.perf_counter()
        engine.apply(genome)
        if cuda:
            torch.cuda.synchronize(device)
        merge_seconds = time.perf_counter() - start
        evaluation = evaluator.score(parts.screen, evaluator.predict(parts.screen), behavior=True)
        evaluation.merge_seconds = merge_seconds
        return evaluation

    with (output / "genealogy.jsonl").open("w", encoding="utf-8") as stream:

        def log(candidate: Candidate) -> None:
            print(json.dumps(asdict(candidate), allow_nan=False), file=stream, flush=True)
            scores = candidate.screen.scores
            print(
                f"[{candidate.generation}/{candidate.uid}] ALL={scores.scalar('all'):.2f} "
                f"->NAH={scores.to_nah:.2f} NAH->={scores.from_nah:.2f} "
                f"INALI={scores.to_nah_inali:.2f} merge={candidate.screen.merge_seconds:.3f}s "
                f"total={candidate.seconds:.2f}s",
                flush=True,
            )

        archive = search(space, args, fitness, log)
    priority = args.objective if args.algo == "cmaes" else "all"
    frozen = shortlist(
        archive, args.top_k, priority, args.to_weight if args.algo == "cmaes" else 0.5
    )
    write_json(
        output / "pareto.json",
        {"screen_front": [asdict(c) for c in archive], "shortlist": [c.uid for c in frozen]},
    )
    results: list[dict[str, Any]] = []
    for c in frozen:
        engine.apply(c.genome)
        predictions = evaluator.predict(parts.full)
        validation = evaluator.score(parts.validation, predictions)
        full = evaluator.score(parts.full, predictions)
        folder = f"candidate-{c.uid:05d}"
        engine.export(tokenizer, output / folder)
        results.append(
            {
                "uid": c.uid,
                "checkpoint": folder,
                "screen": c.screen.scores.report(),
                "validation": validation.scores.report(),
                "validation_splits": validation.splits,
                "full_dev": full.scores.report(),
                "full_dev_splits": full.splits,
                "screen_minus_validation": c.screen.scores.scalar("all")
                - validation.scores.scalar("all"),
            }
        )
        print(
            f"{folder} validation={validation.scores.report()} full_dev={full.scores.report()}",
            flush=True,
        )
    # Choose roles on held-out performance. Inclusive full-dev scores are descriptive only.
    write_json(
        output / "promotion.json",
        {
            "champions": {
                r: max(results, key=lambda row, role=r: row["validation"][role])["checkpoint"]
                for r in ROLES
            },
            "results": results,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--specialists", nargs="+", default=SPECIALISTS)
    parser.add_argument("--variant-id", type=Path)
    parser.add_argument("--benchmarks", type=Path, default=Path("data/mix_v3/eval_benchmarks.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--algo", choices=("nsga2", "cmaes"), default="nsga2")
    parser.add_argument("--objective", choices=ROLES, default="all", help="CMA-ES fitness")
    parser.add_argument("--to-weight", type=float, default=0.5, help="Forward share in CMA-ES all")
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-split", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=140)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--fixed-cuts", action="store_true", help="Freeze quartiles at 8,16,24")
    parser.add_argument(
        "--trim",
        choices=("none", "dare", "ties"),
        default="none",
        help="Evolve density for DARE dropout or TIES magnitude pruning",
    )
    parser.add_argument(
        "--consensus",
        choices=("off", "on", "evolve"),
        help="Sign election (default on for TIES only)",
    )
    args = parser.parse_args()
    if (
        args.population < 2
        or min(args.generations, args.top_k, args.batch_size, args.per_split, args.max_new_tokens)
        < 1
        or args.seed < 0
        or not 0 <= args.to_weight <= 1
    ):
        parser.error("Use positive sizes, population >= 2, seed >= 0 and --to-weight in [0,1]")
    if args.consensus is None:
        args.consensus = "on" if args.trim == "ties" else "off"
    run(args)


if __name__ == "__main__":
    main()
