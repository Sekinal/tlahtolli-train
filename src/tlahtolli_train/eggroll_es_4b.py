r"""Forward-only EGGROLL for merged Qwen3.5 translation checkpoints (arXiv:2511.16652).

uv run python -m tlahtolli_train.eggroll_es_4b --actor-model RL11 --output-dir RUN \
  --qe-weights QE_DIR --judge-weights JUDGE_DIR --embed-model EMBED --variant-model VARIANT

QE/Judge directories or Hub repos contain adapter_4b.safetensors and qe_head.pt /
best_head.pt respectively. Embed and VariantID use merged exports with their metadata.
P counts signed evaluations. Both signs and all pairs see one common greedy minibatch.
Only one projection's temporary dense work space is needed, independent of population.
Fitness combines 0.55 gold (80/20 raw/INALI on Nahuatl targets), 0.20 QE probability,
0.15 signed Judge margin, 0.10 cosine and 0.025 target log probability, minus penalties.
Disabled oracles contribute zero. The sentinel's greedy corpus chrF++ selects checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from functools import cache
from itertools import batched, combinations
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

import polars as pl
import torch

from tlahtolli_train import frontier_stack as fs
from tlahtolli_train.eval_chrf import clean_generation
from tlahtolli_train.leakguard_v4 import LeakGuardV4
from tlahtolli_train.mix import VARIANT_NAMES_ES
from tlahtolli_train.qwen35_4b_gspo import (
    _get_text_backbone_and_head,
    _render_4b_prompt_ids,
    _set_use_cache,
    load_qwen35_4b,
)
from tlahtolli_train.qwen35_4b_think_coldstart import CONTROL, DATA, Pair
from tlahtolli_train.qwen35_4b_think_rl import BACKBONE, artifact, human_utility, load_scorer
from tlahtolli_train.tlahtolli_judge_4b import format_judge_text
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text
from tlahtolli_train.tlahtolli_variant_id import _build_heads

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torch import Tensor

# VariantID includes nhm in addition to the mix_v3 prompt dictionary.
VARIETIES = frozenset(VARIANT_NAMES_ES) | {"nhm"}
SCOPES = {
    "attn": ("self_attn", {"q_proj", "k_proj", "v_proj", "o_proj"}),
    "gdn": (
        "linear_attn",
        {"in_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"},
    ),
    "mlp": ("mlp", {"gate_proj", "up_proj", "down_proj"}),
}


def projections(model: Any, scope: str) -> dict[str, Tensor]:
    """Select text projections only, excluding vision towers, embeddings and LM heads."""
    selected = SCOPES.values() if scope == "all" else [SCOPES[scope]]
    result = {}
    for name, module in model.named_modules():
        parts = name.split(".")
        if (
            len(parts) < 4
            or parts[-4] != "layers"
            or not parts[-3].isdigit()
            or {"visual", "vision", "vision_tower"} & set(parts)
            or not isinstance(module, torch.nn.Linear)
        ):
            continue
        if any(parts[-2] == parent and parts[-1] in leaves for parent, leaves in selected):
            result[name] = module.weight
    if not result:
        raise ValueError(f"No matching Qwen3.5 projections for {scope}")
    return result


def factors(
    weight: Tensor, rank: int, seed: int, step: int, pair: int, layer: str
) -> tuple[Tensor, Tensor]:
    # The full path includes both the layer index and the projection within it.
    key = f"{seed}:{step}:{pair}:{layer}".encode()
    rng = torch.Generator(device=weight.device)
    rng.manual_seed(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little"))
    out_dim, in_dim = weight.shape
    return (
        torch.randn(out_dim, rank, device=weight.device, generator=rng, dtype=torch.float32),
        torch.randn(in_dim, rank, device=weight.device, generator=rng, dtype=torch.float32),
    )


def differences(scores: list[float], shaping: str) -> list[float]:
    """Shape the entire interleaved population before differencing. Ties get midranks."""
    n = len(scores)
    if n < 2 or n % 2 or not all(map(math.isfinite, scores)):
        raise ValueError("Need a finite, even population")
    if shaping == "rank":
        ranks: dict[float, float] = {}
        ordered = sorted(scores)
        start = 0
        for end, score in enumerate(ordered):
            if end == n - 1 or ordered[end + 1] != score:
                ranks[score] = (start + end) / (2 * (n - 1)) - 0.5
                start = end + 1
        scores = [ranks[s] for s in scores]
    elif shaping == "zscore":
        avg = fmean(scores)
        std = math.sqrt(fmean((s - avg) ** 2 for s in scores))
        scores = [(s - avg) / (std or 1) for s in scores]
    elif shaping != "raw":
        raise ValueError(shaping)
    return [(a - b) / 2 for a, b in batched(scores, 2)]


class Eggroll:
    """FP32 masters remain untouched during rollouts, including failed rollouts."""

    def __init__(
        self,
        weights: dict[str, Tensor],
        *,
        seed: int,
        rank: int = 4,
        sigma: float = 0.0002,
        lr: float = 1e-7,
        momentum: float = 0,
        max_relative_step: float = 0,
    ):
        if not weights or not 1 <= rank <= 8 or not 0 <= momentum < 1:
            raise ValueError("Need weights, rank 1..8 and momentum in [0,1)")
        if not (
            sigma > 0
            and lr > 0
            and max_relative_step >= 0
            and all(map(math.isfinite, (sigma, lr, max_relative_step)))
        ):
            raise ValueError("Invalid ES scale")
        self.weights = weights
        self.master = {k: w.detach().to(dtype=torch.float32, copy=True) for k, w in weights.items()}
        self.seed, self.rank, self.sigma, self.lr = seed, rank, sigma, lr
        self.momentum, self.clip = momentum, max_relative_step
        self.velocity: dict[str, Tensor] = {}

    @torch.no_grad()
    def perturb(self, step: int, pair: int, sign: int) -> None:
        for name, base in self.master.items():
            a, b = factors(base, self.rank, self.seed, step, pair, name)
            self.weights[name].copy_(
                base.addmm(a, b.T, alpha=sign * self.sigma / math.sqrt(self.rank))
            )

    @torch.no_grad()
    def restore(self) -> None:
        for name, base in self.master.items():
            self.weights[name].copy_(base)

    @torch.no_grad()
    def rollout[T](self, step: int, population: int, evaluate: Callable[[], T]) -> list[T]:
        if population < 2 or population % 2:
            raise ValueError("Population must be positive and even")
        results = []
        try:
            for pair in range(population // 2):
                for sign in (1, -1):
                    self.perturb(step, pair, sign)
                    results.append(evaluate())
        finally:
            self.restore()
        return results

    @torch.no_grad()
    def update(self, step: int, scores: list[float], shaping: str = "rank") -> list[float]:
        ds = differences(scores, shaping)
        if not any(ds) and not self.momentum:
            return ds
        scale = 1 / (len(scores) * self.sigma * math.sqrt(self.rank))
        for name, base in self.master.items():
            # Concatenate thin factors for one GEMM per block, never a stack of dense deltas.
            grad = torch.zeros_like(base)
            for block in batched(enumerate(ds), 32):
                left, right = [], []
                for i, d in block:
                    if d:
                        a, b = factors(base, self.rank, self.seed, step, i, name)
                        left.append(a.mul_(d))
                        right.append(b)
                if left:
                    grad.addmm_(torch.cat(left, 1), torch.cat(right, 1).T, alpha=scale)
            if self.momentum:
                if name not in self.velocity:
                    self.velocity[name] = torch.zeros_like(base)
                grad = self.velocity[name].mul_(self.momentum).add_(grad)
            if self.clip:
                ratio = self.clip * base.norm() / (self.lr * grad.norm()).clamp_min(1e-30)
                base.addcmul_(grad, ratio.clamp_max(1), value=self.lr)
            else:
                base.add_(grad, alpha=self.lr)
            self.weights[name].copy_(base)
        return ds


def gold_rows(path: Path, *, sentinel: bool) -> Iterator[Pair]:
    """Accept only tagged human MT in mix_v3. Skip ambiguous language templates."""
    field = "bucket" if sentinel else "task"
    allowed = ["secular_mt"] if sentinel else ["mt_gold_to_nah", "mt_gold_from_nah"]
    rows = pl.scan_parquet(path).filter(pl.col(field).is_in(allowed)).collect()
    seen: set[tuple[str, str]] = set()
    for row in rows.iter_rows(named=True):
        v = row["variant"]
        if (
            v not in VARIETIES
            or row.get("synthetic")
            or row.get("is_synthetic")
            or re.search(r"synthetic|backtrans|pivot|silver", str(row.get("source", "")), re.I)
        ):
            continue
        user, answer = row["messages"]
        header, _, src = user["content"].partition("\n")
        src, tgt = src.strip(), answer["content"].strip()
        if header.startswith("Translate"):
            if "English" not in header:
                continue
            sl, tl = ("en", "nah") if "from English" in header else ("nah", "en")
        elif header.startswith(("Traduce", "¿Cómo", "¿Qué")):
            sl, tl = (
                ("nah", "es")
                if "español" in header and "del español" not in header
                else ("es", "nah")
            )
        else:
            continue
        if not sentinel and (tl == "nah") != (row["task"] == "mt_gold_to_nah"):
            continue
        if not all(
            8 <= len(t) <= 260 and "\n" not in t and not CONTROL.search(t) for t in (src, tgt)
        ):
            continue
        p = Pair(src, tgt, sl, tl, v)
        keys = p.dedup_keys()
        if all(keys) and keys[0] != keys[1] and keys not in seen:
            seen.add(keys)
            yield p


def datasets(args: argparse.Namespace) -> tuple[list[Pair], dict[str, list[Pair]]]:
    """Locked splits enter only LeakGuard's exclusion index. No test sampling or scoring."""
    for path in (args.benchmarks, args.contrasts):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty exclusion file: {path}")
    contrasts = [json.loads(s) for s in args.contrasts.read_text().splitlines() if s.strip()]
    if not contrasts or not all(
        any(
            (row.get(field) or {}).get(lang)
            for field in ("reference", "same_es_row", "changed_es_row")
            for lang in ("es_text", "nah_text")
        )
        for row in contrasts
    ):
        raise ValueError("Invalid contrasts exclusion data")
    guard = LeakGuardV4.from_paths(args.benchmarks, args.contrasts)
    rng = random.Random(1307)
    candidates = list(gold_rows(args.sentinel_parquet, sentinel=True))
    rng.shuffle(candidates)
    sentinel: list[Pair] = []
    used: set[str] = set()
    for p in candidates:
        if used.intersection(p.dedup_keys()) or guard.is_pair_leaked(p.src, p.tgt)[0]:
            continue
        sentinel.append(p)
        used.update(p.dedup_keys())
        if len(sentinel) == args.sentinel_samples:
            break
    if len(sentinel) != args.sentinel_samples:
        raise ValueError("Insufficient independent sentinel pairs")
    dev: dict[str, list[Pair]] = {"sentinel": sentinel}
    for name, rows in sorted(json.loads(args.benchmarks.read_text()).items()):
        if not name.startswith("bouquet_dev_") or "_test_" in name or not rows:
            continue
        sample = rng.sample(rows, min(args.dev_samples, len(rows)))
        dev[name] = [
            Pair(r["src"], r["tgt"], r["src_lang"], r["tgt_lang"], r["variant"]) for r in sample
        ]
    if len(dev) == 1:
        raise ValueError("Missing BOUQuET dev")
    del guard
    protected = [t for p in sentinel for t in (p.src, p.tgt)]
    guard = LeakGuardV4.from_paths(args.benchmarks, args.contrasts, protected)
    # Both directions of gold bitext recur. Avoid repeating the n-gram search for either side.
    leaked = cache(guard.is_leaked)
    train = [
        p
        for p in gold_rows(args.sft_parquet, sentinel=False)
        if not leaked(p.src)[0] and not leaked(p.tgt)[0]
    ]
    if len(train) < args.prompts_per_step:
        raise ValueError("Insufficient clean gold pairs")
    return train, dev


def prompt(p: Pair) -> str:
    text = p.prompt()
    if p.tgt_lang == "nah" and f"({p.variant})" not in text:
        header, src = text.split("\n", 1)
        tag = "variante" if p.src_lang == "es" else "variety"
        text = (
            header.replace("náhuatl", f"náhuatl ({tag}: {p.variant})").replace(
                "Nahuatl", f"Nahuatl ({tag}: {p.variant})"
            )
            + "\n"
            + src
        )
    return text


class Translator:
    def __init__(self, model_id: str, device: str, args: argparse.Namespace):
        self.model, self.tok = load_qwen35_4b(model_id, device=device, grad_ckpt=False)
        self.model.eval().requires_grad_(False)
        _set_use_cache(self.model, True)
        fs.patch_gdn(self.model, require_triton=device.startswith("cuda"))
        self.generator = fs.FastCompactingGenerator(
            self.model,
            pad=self.tok.pad_token_id,
            eos=self.tok.eos_token_id,
            batch_size=args.batch_size,
        )
        self.limit = args.max_new_tokens

    def encode(self, rows: list[Pair]) -> list[list[int]]:
        return [_render_4b_prompt_ids(self.tok, prompt(p)) for p in rows]

    def decode(self, ids: list[list[int]], temperature: float = 0) -> list[str]:
        with torch.cuda.device_of(self.model.get_input_embeddings().weight):
            out = self.generator.generate(ids, self.limit, temperature=temperature)
        return [clean_generation(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]


@dataclass
class Oracle:
    body: Any
    head: Any
    tokenizer: Any
    batch_size: int
    limit: int
    prefix: str = ""
    pool: str = "last"
    variants: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        fs.patch_gdn(self.body, require_triton=self.body.device.type == "cuda")

    def __call__(self, texts: list[str]) -> Tensor:
        # Deduplicate shared sources and identical translations across population members.
        unique = list(dict.fromkeys(texts))
        idx = {t: i for i, t in enumerate(unique)}
        with torch.cuda.device_of(self.body.get_input_embeddings().weight):
            result = fs.score_texts(
                self.body,
                self.tokenizer,
                [self.prefix + t for t in unique],
                head=self.head,
                pool=self.pool,
                batch_size=self.batch_size,
                max_length=self.limit,
            )
        return result[[idx[t] for t in texts]]


def encoder(repo: str, device: str, batch_size: int, *, dialect: bool) -> Oracle:
    meta = json.loads(
        Path(artifact(repo, "label_map.json" if dialect else "embed_meta.json")).read_text()
    )
    model, tok = load_qwen35_4b(repo, device=device, grad_ckpt=False)
    model.eval().requires_grad_(False)
    body, _ = _get_text_backbone_and_head(model)
    head = None
    variants: tuple[str, ...] = ()
    if dialect:
        variants = tuple(meta["variants"])
        heads = _build_heads(body.config.hidden_size, len(variants), len(meta["orthos"]))
        heads.load_state_dict(
            torch.load(artifact(repo, "classifier_heads.pt"), map_location="cpu", weights_only=True)
        )
        head = torch.nn.Sequential(heads["norm"], heads["var_head"]).to(device)
        head.eval().requires_grad_(False)
    return Oracle(
        body,
        head,
        tok,
        batch_size,
        int(meta.get("max_length") or 128),
        meta.get("prefix") or "",
        meta["pool"],
        variants,
    )


def penalty(p: Pair, text: str) -> float:
    """Reject protocol injection, empty/copy outputs and repeated word or character loops."""
    if (
        not text.strip()
        or CONTROL.search(text)
        or "<" in text
        or text.casefold() == p.src.casefold()
        or not any(c.isalpha() for c in text)
    ):
        return 2.0
    words = text.casefold().split()
    triples = list(zip(words, words[1:], words[2:], strict=False))
    if (
        (len(words) >= 6 and len(set(words)) / len(words) < 0.45)
        or (len(triples) >= 4 and len(set(triples)) / len(triples) < 0.65)
        or re.search(r"(.{1,24})\1{4,}", text.casefold())
    ):
        return 2.0
    ratio = len(text) / max(1, len(p.tgt))
    return min(2.0, max(0.0, math.log(0.55 / ratio), math.log(ratio / 1.8)))


@dataclass
class Fitness:
    qe: Oracle
    judge: Oracle | None = None
    embed: Oracle | None = None
    variant: Oracle | None = None

    @torch.inference_mode()
    def score(self, rows: list[Pair], texts: list[str], anchors: list[str]) -> dict[str, Tensor]:
        """Flat population-major scores. Invalid text never reaches the neural heads."""
        costs = torch.tensor([penalty(p, t) for p, t in zip(rows, texts, strict=True)])
        valid = [i for i, c in enumerate(costs.tolist()) if c < 2]
        result = {"penalty": costs, "fitness": -costs}
        if not valid:
            return result
        qe_inputs, comparisons = [], []
        for i in valid:
            p, h = rows[i], texts[i]
            sl, tl, v = p.src_lang, p.tgt_lang, p.variant
            qe_inputs.extend(
                [format_qe4b_text(p.src, h, sl, tl, v), format_qe4b_text(h, p.src, tl, sl, v)]
            )
            if self.judge:
                comparisons.extend(
                    format_judge_text(p.src, a, b, sl, tl, v)
                    for a, b in ((h, anchors[i]), (anchors[i], h))
                )
        qe_logit = self.qe(qe_inputs).view(-1, 2).mean(1)
        gold = torch.tensor([human_utility(texts[i], rows[i]) for i in valid])
        parts = {"gold": gold, "qe_logit": qe_logit}
        total = 0.55 * gold + 0.20 * qe_logit.sigmoid()
        if self.judge:
            ab, ba = self.judge(comparisons).view(-1, 2).unbind(1)
            parts["judge_margin"] = 2 * ((ab - ba) / 2).sigmoid() - 1
            total += 0.15 * parts["judge_margin"]
        if self.embed:
            src, cand = self.embed([rows[i].src for i in valid] + [texts[i] for i in valid]).chunk(
                2
            )
            parts["cosine"] = (src * cand).sum(1)
            total += 0.10 * parts["cosine"]
        if self.variant:
            targets = [j for j, i in enumerate(valid) if rows[i].tgt_lang == "nah"]
            logp = torch.zeros_like(total)
            if targets:
                labels = [self.variant.variants.index(rows[valid[j]].variant) for j in targets]
                logits = self.variant([texts[valid[j]] for j in targets])
                logp[targets] = logits.log_softmax(1)[range(len(labels)), labels]
            parts["dialect_logp"] = logp
            total += 0.025 * logp
        for name, value in parts.items():
            result[name] = torch.zeros_like(costs)
            result[name][valid] = value
        result["fitness"][valid] += total
        return result


def metrics(
    rows: list[Pair], greedy: list[str], sampled: list[str], threshold: float
) -> dict[str, float]:
    """Eight independent draws per prompt, separate from greedy. Diversity in [0,100]."""
    from sacrebleu.metrics.chrf import CHRF

    chrf = CHRF(word_order=2)
    symmetric = CHRF(word_order=2, beta=1)
    one, eight, diversity = [], [], []
    winners = []
    for p, first, group in zip(rows, greedy, batched(sampled, 8), strict=True):
        if len(group) != 8:
            raise ValueError("Expected eight samples per prompt")
        one.append(chrf.sentence_score(first, [p.tgt]).score)
        scores = [chrf.sentence_score(h, [p.tgt]).score for h in group]
        eight.append(max(scores))
        winners.append(group[scores.index(max(scores))])
        diversity.append(
            fmean(
                0.0 if a == b else 100 - symmetric.sentence_score(a, [b]).score
                for a, b in combinations(group, 2)
            )
        )
    refs = [[p.tgt for p in rows]]
    return {
        "greedy_chrfpp": chrf.corpus_score(greedy, refs).score,
        "oracle8_chrfpp": chrf.corpus_score(winners, refs).score,
        "mean_sentence_chrfpp_1": fmean(one),
        "mean_best_sentence_chrfpp_8": fmean(eight),
        "pass_at_1": fmean(float(s >= threshold) for s in one),
        "pass_at_8": fmean(float(s >= threshold) for s in eight),
        "pairwise_diversity": fmean(diversity),
    }


def evaluate(
    actor: Translator, dev: dict[str, list[Pair]], args: argparse.Namespace
) -> dict[str, dict[str, float]]:
    # Reuse the same sampling stream across checkpoints.
    torch.manual_seed(args.eval_seed)
    results = {}
    for name, rows in dev.items():
        ids = actor.encode(rows)
        greedy = actor.decode(ids)
        samples = actor.decode([x for x in ids for _ in range(8)], args.eval_temperature)
        results[name] = metrics(rows, greedy, samples, args.pass_threshold)
    bouquet = [values for name, values in results.items() if name.startswith("bouquet_dev_")]
    results["bouquet_macro"] = {k: fmean(m[k] for m in bouquet) for k in bouquet[0]}
    return results


def load_fitness(args: argparse.Namespace, device: str) -> Fitness:
    bs = args.batch_size
    qe = Oracle(*load_scorer(args.qe_backbone, args.qe_weights, "qe_head.pt", device), bs, 320)
    fitness = Fitness(qe)
    if args.judge_weights:
        scorer = load_scorer(
            args.judge_backbone or args.qe_backbone, args.judge_weights, "best_head.pt", device
        )
        fitness.judge = Oracle(*scorer, bs, 640)
    if args.embed_model:
        fitness.embed = encoder(args.embed_model, device, bs, dialect=False)
    if args.variant_model:
        fitness.variant = encoder(args.variant_model, device, bs, dialect=True)
    return fitness


@torch.no_grad()
def train(args: argparse.Namespace) -> None:
    start = time.monotonic()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    train_rows, dev = datasets(args)
    device = args.reward_device or args.device
    actor = Translator(args.actor_model, args.device, args)
    es = Eggroll(
        projections(actor.model, args.target_scope),
        seed=args.seed,
        rank=args.rank,
        sigma=args.sigma,
        lr=args.lr,
        momentum=args.momentum,
        max_relative_step=args.max_relative_step,
    )
    fitness = load_fitness(args, device)
    if fitness.variant:
        missing = {p.variant for p in train_rows if p.tgt_lang == "nah"} - set(
            fitness.variant.variants
        )
        if missing:
            raise ValueError(f"Missing dialect labels: {sorted(missing)}")
    anchor = (
        Translator(args.anchor_model or args.actor_model, device, args) if fitness.judge else None
    )
    output: Path = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "config": vars(args),
        "train_pairs": len(train_rows),
        "eval_sizes": {k: len(v) for k, v in dev.items()},
        "target_parameters": sum(w.numel() for w in es.master.values()),
        "steps": history,
    }
    best = -math.inf
    gpu_devices = sorted({d for d in (device, args.device) if d.startswith("cuda")})
    for step in range(args.steps + 1):
        record: dict[str, Any] = {"step": step}
        if step:
            t0 = time.monotonic()
            indices = rng.sample(range(len(train_rows)), args.prompts_per_step)
            rows = [train_rows[i] for i in indices]
            ids = actor.encode(rows)
            anchors = anchor.decode(anchor.encode(rows)) if anchor else []
            rollout_start = time.monotonic()
            outputs = es.rollout(step, args.population, lambda ids=ids: actor.decode(ids))
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            rollout_seconds = time.monotonic() - rollout_start
            parts = fitness.score(
                rows * args.population,
                [t for group in outputs for t in group],
                anchors * args.population,
            )
            scores = {k: v.view(args.population, -1).mean(1).tolist() for k, v in parts.items()}
            ds = es.update(step, scores["fitness"], args.shaping)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            record.update(
                indices=indices,
                population=scores,
                differences=ds,
                rollout_seconds=rollout_seconds,
                rollout_translations_per_second=args.population * len(rows) / rollout_seconds,
                train_seconds=time.monotonic() - t0,
            )
        if step % args.eval_every == 0 or step == args.steps:
            results = evaluate(actor, dev, args)
            record["evaluation"] = results
            bq_scores = [v["greedy_chrfpp"] for k, v in results.items() if k.startswith("bouquet_")]
            bq_mean = sum(bq_scores) / len(bq_scores) if bq_scores else 0.0
            sen_score = results["sentinel"]["greedy_chrfpp"]
            record["bouquet_dev_mean"] = bq_mean
            if args.select_metric == "bouquet_dev" and bq_scores:
                score = bq_mean
            elif args.select_metric == "composite" and bq_scores:
                score = 0.5 * bq_mean + 0.5 * sen_score
            else:
                score = sen_score
            if score > best:
                actor.model.save_pretrained(output / "best_merged", safe_serialization=True)
                actor.tok.save_pretrained(output / "best_merged")
                best = score
                report["best_step"] = step
                report["best_bouquet_dev_mean"] = bq_mean
        record["elapsed_seconds"] = time.monotonic() - start
        record["peak_cuda_bytes"] = {d: torch.cuda.max_memory_allocated(d) for d in gpu_devices}
        history.append(record)
        tmp = output / "telemetry.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, default=str, allow_nan=False))
        tmp.replace(output / "telemetry.json")
        print(
            f"[eggroll] step={step} best({args.select_metric})={best:.3f} "
            f"bq_dev={record.get('bouquet_dev_mean', float('nan')):.3f} "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--actor-model", required=True, help="Merged HF policy, normally RL11")
    p.add_argument("--anchor-model", help="Frozen Judge opponent, defaults to initial policy")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reward-device", help="Defaults to policy device")
    p.add_argument("--qe-backbone", default=BACKBONE)
    p.add_argument("--qe-weights", required=True)
    p.add_argument("--judge-backbone")
    p.add_argument("--judge-weights")
    p.add_argument("--embed-model")
    p.add_argument("--variant-model")
    p.add_argument("--sft-parquet", type=Path, default=DATA / "stage2_sft.parquet")
    p.add_argument("--sentinel-parquet", type=Path, default=DATA / "val_sft.parquet")
    p.add_argument("--benchmarks", type=Path, default=DATA / "eval_benchmarks.json")
    p.add_argument("--contrasts", type=Path, default=Path("reports/natural_contrasts/key.jsonl"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--target-scope", choices=["all", *SCOPES], default="all")
    p.add_argument("--rank", type=int, choices=range(1, 9), default=4)
    p.add_argument("--population", type=int, default=16, help="Total signed rollouts, even")
    p.add_argument("--sigma", type=float, default=2e-4)
    p.add_argument("--lr", type=float, default=1e-7)
    p.add_argument("--shaping", choices=["rank", "zscore", "raw"], default="rank")
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument(
        "--max-relative-step",
        type=float,
        default=0.0,
        help="Per-projection step/weight Frobenius norm cap, 0 disables",
    )
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=1101)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=1308)
    p.add_argument("--sentinel-samples", type=int, default=64)
    p.add_argument(
        "--dev-samples", type=int, default=8, help="Per BOUQuET dev direction and dialect"
    )
    p.add_argument("--eval-temperature", type=float, default=0.8)
    p.add_argument(
        "--select-metric",
        choices=["sentinel", "bouquet_dev", "composite"],
        default="sentinel",
        help="Checkpoint selection metric (all strictly zero-leakage; never test)",
    )
    p.add_argument(
        "--pass-threshold",
        type=float,
        default=50.0,
        help="Minimum sentence chrF++ for a pass, 0 to 100",
    )
    return p


def main() -> None:
    p = parser()
    args = p.parse_args()
    if args.population < 2 or args.population % 2:
        p.error("--population must be positive and even")
    if (
        min(
            args.steps,
            args.eval_every,
            args.prompts_per_step,
            args.batch_size,
            args.max_new_tokens,
            args.sentinel_samples,
            args.dev_samples,
            args.eval_temperature,
        )
        <= 0
    ):
        p.error("Expected positive counts and eval temperature")
    if not 0 <= args.pass_threshold <= 100:
        p.error("--pass-threshold must be in [0,100]")
    train(args)


if __name__ == "__main__":
    main()
