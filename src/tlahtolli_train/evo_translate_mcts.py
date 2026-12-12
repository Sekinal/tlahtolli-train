r"""Mind Evolution for translation with learned Synth crossover and a final Judge round robin.

uv run python -m tlahtolli_train.evo_translate_mcts --output-dir runs/evo3 \
    --generators RL11:4:4 EvoMerge:4:4 Fork-FWD:8:0 Fork-REV:0:8 \
    --synth-model SYNTH --qe-weights QE_V15 --judge-weights JUDGE \
    --embed-model EMBED --variant-model VARIANT --export-preferences runs/evo3/pairs.jsonl

As in eggroll_es_4b, use merged translator/Synth/encoder checkpoints and packed
QE/Judge directories or Hub repos (adapter_4b.safetensors plus qe_head.pt or
best_head.pt). Each positive generator count includes one greedy decode.
Fitness = QE logit + cosine + 0.1 * target log probability + SEL32 integrity
penalty. Missing optional terms are zero. An integrity penalty of -1 or worse
excludes a draft from breeding and judging. If a whole prefix fails the guard,
fall back to its best fitness. No reference participates in search.
Judge compares the best seed elites and all distinct viable children once, in
both orders. Each stage is decided using only its own prefix of that tournament.
Oracle@Pool uses sentence-best chrF++ separately for raw and normalized text,
then scores the selected corpus. It is a diagnostic, not a corpus optimum.
Preference exports are held-out scoring data only, never SFT or training data.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from itertools import batched, combinations
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

import torch
from sacrebleu.metrics.chrf import CHRF

from tlahtolli_train.cross_stage_selector_vllm import _integrity_penalty
from tlahtolli_train.eggroll_es_4b import Oracle, Translator, encoder
from tlahtolli_train.eval_chrf import build_prompt
from tlahtolli_train.evo_merge_4b import BASE, SPECIALISTS, load_dev
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen35_4b_gspo import _render_4b_prompt_ids
from tlahtolli_train.qwen35_4b_think_rl import load_scorer
from tlahtolli_train.tlahtolli_judge_4b import format_judge_text
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text
from tlahtolli_train.tlahtolli_synth_4b import format_synth_prompt, select_mmr_drafts

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

    from tlahtolli_train.evo_merge_4b import Suite


@dataclass(frozen=True)
class Source:
    split: str
    index: int
    src: str
    src_lang: str
    tgt_lang: str
    variant: str

    @property
    def forward(self) -> bool:
        return self.tgt_lang == "nah"

    @property
    def prompt(self) -> str:
        return build_prompt(
            {
                "src": self.src,
                "src_lang": self.src_lang,
                "tgt_lang": self.tgt_lang,
                "variant": self.variant,
            }
        )


def load_suite(path: Path, split: str = "dev", *, allow_test: bool = False) -> Suite:
    if split == "dev":
        suite = load_dev(path)
    elif split == "test" and allow_test:
        suite = {
            k: rows
            for k, rows in json.loads(path.read_text(encoding="utf-8")).items()
            if "_test_" in k and "dev" not in k.casefold().split("_")
        }
    else:
        raise ValueError(
            "Only dev is enabled. Locked evaluation requires --split test --allow-test"
        )
    if not suite:
        raise ValueError(f"No {split} splits")
    for key, rows in suite.items():
        if not rows:
            raise ValueError(f"Empty split {key}")
        forward = rows[0]["tgt_lang"] == "nah"
        for r in rows:
            if (r["tgt_lang"] == "nah") != forward or (r["src_lang"] == "nah") == forward:
                raise ValueError(f"Invalid or mixed direction in {key}")
            if r.get("split", key) not in (split, key):
                raise ValueError(f"Conflicting split label in {key}")
    return suite


@dataclass
class Draft:
    text: str
    generation: int
    origin: str
    qe: float = 0.0
    cosine: float | None = None
    logp: float | None = None
    penalty: float = 0.0

    @property
    def fitness(self) -> float:
        return self.qe + (self.cosine or 0.0) + 0.1 * (self.logp or 0.0) + self.penalty


@dataclass
class Population:
    source: Source
    drafts: dict[str, Draft] = field(default_factory=dict)
    predictions: dict[str, str] = field(default_factory=dict)

    def add(self, text: str, generation: int, origin: str) -> None:
        text = text.strip()
        if text:
            self.drafts.setdefault(text, Draft(text, generation, origin))

    def survivors(self) -> list[Draft]:
        return sorted((d for d in self.drafts.values() if d.penalty > -1), key=lambda d: -d.fitness)


def parent_groups(pop: Population, generation: int) -> list[list[str]]:
    """Use the training MMR sampler and complementary ordered parent sets."""
    ranked = pop.survivors()
    if len(ranked) < 2:
        return []
    texts = [d.text for d in ranked]
    scores = [d.fitness for d in ranked]
    mmr = select_mmr_drafts(texts, scores, is_to_nah=pop.source.forward)
    groups = [mmr, texts[:4]]
    # Pin the best two. Choose the remaining slots against both and each other.
    diverse = texts[:2]
    norm = {t: to_inali_norm(t) if pop.source.forward else t for t in texts[:12]}
    metric = CHRF(word_order=2)
    while len(diverse) < min(4, len(texts)):
        diverse.append(
            min(
                (t for t in norm if t not in diverse),
                key=lambda t: max(metric.sentence_score(norm[t], [norm[p]]).score for p in diverse),
            )
        )
    groups.append(diverse)
    if ranked[0].logp is not None:
        pure = sorted(ranked[:12], key=lambda d: -(d.logp or 0.0))[:2]
        fluent = sorted((d for d in ranked if d not in pure), key=lambda d: -d.qe)[:2]
        groups.append([d.text for d in pure + fluent])
    # Give even a low-ranked new lineage a chance to contribute in the next round.
    child = next((d.text for d in ranked if d.generation == generation - 1), None)
    if child and not any(child in group for group in groups):
        groups.append([child, *mmr[:3]])
    return [list(group) for group in dict.fromkeys(map(tuple, groups))]


@dataclass
class Fitness:
    qe: Oracle
    embed: Oracle | None = None
    variant: Oracle | None = None

    def score(self, populations: Sequence[Population], generation: int) -> None:
        pending = [
            (p.source, d)
            for p in populations
            for d in p.drafts.values()
            if d.generation == generation
        ]
        if not pending:
            return
        prompts = [
            format_qe4b_text(s.src, d.text, s.src_lang, s.tgt_lang, s.variant) for s, d in pending
        ]
        for (s, d), value in zip(pending, self.qe(prompts).tolist(), strict=True):
            d.qe = value
            d.penalty = _integrity_penalty(s.src, d.text, is_to_nah=s.forward)
            if re.search(r"(.{1,24})\1{4,}", d.text.casefold()):
                d.penalty -= 2.0
        if self.embed:
            src, cand = self.embed(
                [s.src for s, _ in pending] + [d.text for _, d in pending]
            ).chunk(2)
            for (_, d), cosine in zip(pending, (src * cand).sum(1).tolist(), strict=True):
                d.cosine = cosine
        if self.variant:
            labels = {v: i for i, v in enumerate(self.variant.variants)}
            targets = [
                (d, labels[s.variant])
                for s, d in pending
                if s.forward and s.variant != "unknown" and s.variant in labels
            ]
            if targets:
                logits = self.variant([d.text for d, _ in targets])
                values = logits.log_softmax(1)[range(len(targets)), [i for _, i in targets]]
                for (d, _), value in zip(targets, values.tolist(), strict=True):
                    d.logp = value
        if any(not math.isfinite(d.fitness) for _, d in pending):
            raise ValueError("Non-finite oracle score")


def generator_spec(spec: str) -> tuple[str, int, int]:
    parts = spec.rsplit(":", 2)
    if len(parts) == 1:
        return spec, 4, 4
    if len(parts) == 3:
        model, fwd, rev = parts
        if model and fwd.isdecimal() and rev.isdecimal() and int(fwd) + int(rev):
            return model, int(fwd), int(rev)
    raise ValueError("Expected MODEL or MODEL:FWD_COUNT:REV_COUNT")


def seed_population(populations: list[Population], args: argparse.Namespace) -> None:
    specs = [generator_spec(spec) for spec in args.generators]
    if any(not any(f if p.source.forward else r for _, f, r in specs) for p in populations):
        raise ValueError("Missing generator for a requested direction")
    for model, fwd, rev in specs:
        active = [(p, fwd if p.source.forward else rev) for p in populations]
        active = [(p, n) for p, n in active if n]
        if not active:
            continue
        # Translator wraps fs.patch_gdn and fs.FastCompactingGenerator. Load one
        # specialist at a time, then release it before the next large checkpoint.
        translator = Translator(model, args.device, args)
        inputs = [_render_4b_prompt_ids(translator.tok, p.source.prompt) for p, _ in active]
        for (p, _), text in zip(active, translator.decode(inputs), strict=True):
            p.predictions.setdefault("greedy", text)
            p.add(text, 0, f"{model}:greedy")
        draws = [(p, ids) for (p, n), ids in zip(active, inputs, strict=True) for _ in range(n - 1)]
        if draws:
            sampled = translator.decode([ids for _, ids in draws], temperature=0.85)
            for (p, _), text in zip(draws, sampled, strict=True):
                p.add(text, 0, f"{model}:sample")
        del translator
        gc.collect()


def evolve(
    populations: Sequence[Population], fitness: Fitness, synth: Translator | None, generations: int
) -> None:
    fitness.score(populations, 0)
    for p in populations:
        p.predictions["gen0_qe"] = (
            max(p.drafts.values(), key=lambda d: d.qe).text if p.drafts else ""
        )
    for g in range(1, generations + 1):
        if synth is None:
            raise ValueError("Crossover requires Synth")
        jobs = []
        for p in populations:
            groups = parent_groups(p, g)
            prompts = [format_synth_prompt(p.source.prompt, group) for group in groups]
            # Synth also trained on direct replay. Recover collapsed seed pools
            # without inventing duplicates or using an out-of-distribution one-draft prompt.
            for i, prompt in enumerate(prompts or [p.source.prompt]):
                jobs.append((p, i, _render_4b_prompt_ids(synth.tok, prompt)))
        for temperature in (0.0, 0.55):
            children = synth.decode([ids for _, _, ids in jobs], temperature=temperature)
            for (p, i, _), text in zip(jobs, children, strict=True):
                p.add(text, g, f"synth:{i}:T{temperature}")
        fitness.score(populations, g)


type Margins = dict[tuple[int, int], float]


def champion(elite: list[Draft], margins: Margins) -> Draft:
    """Fewest losses, then wins, soft Borda, fitness and stable input order."""
    losses = [0] * len(elite)
    wins = [0] * len(elite)
    borda = [0.0] * len(elite)
    for i, j in combinations(range(len(elite)), 2):
        margin = margins[i, j]
        if not math.isfinite(margin):
            raise ValueError("Non-finite Judge margin")
        if margin:
            winner, loser = (i, j) if margin > 0 else (j, i)
            wins[winner] += 1
            losses[loser] += 1
        preference = math.tanh(margin / 2)
        borda[i] += preference
        borda[j] -= preference
    best = max(range(len(elite)), key=lambda i: (-losses[i], wins[i], borda[i], elite[i].fitness))
    return elite[best]


def judge_pool(
    populations: Sequence[Population],
    judge: Oracle,
    generations: int,
    elite_size: int,
    preferences: TextIO | None = None,
) -> None:
    """Batch ordered comparisons across sources. Reuse their margins for every prefix."""
    prompts: list[str] = []
    pools: list[list[Draft]] = []
    for p in populations:
        s = p.source
        ranked = p.survivors()
        seeds = [d for d in ranked if d.generation == 0][:elite_size]
        children = sorted((d for d in ranked if d.generation), key=lambda d: d.generation)
        elite = seeds + children
        pools.append(elite)
        for a, b in combinations(elite, 2):
            prompts.extend(
                format_judge_text(s.src, x.text, y.text, s.src_lang, s.tgt_lang, s.variant)
                for x, y in ((a, b), (b, a))
            )
    logits = iter(judge(prompts).tolist() if prompts else [])
    for p, elite in zip(populations, pools, strict=True):
        margins: Margins = {}
        for i, j in combinations(range(len(elite)), 2):
            margin = 0.5 * (next(logits) - next(logits))
            margins[i, j] = margin
            if preferences is not None and margin and math.isfinite(margin):
                a, b = (elite[i], elite[j]) if margin > 0 else (elite[j], elite[i])
                pair = {
                    **asdict(p.source),
                    "prompt": p.source.prompt,
                    "chosen": a.text,
                    "rejected": b.text,
                    "judge_margin": abs(margin),
                    "chosen_fitness": a.fitness,
                    "rejected_fitness": b.fitness,
                    "usage": "preference_scoring_only",
                }
                preferences.write(json.dumps(pair, ensure_ascii=False) + "\n")
        for g in range(generations + 1):
            prefix = [d for d in elite if d.generation <= g]
            if prefix:
                winner = champion(prefix, margins)
            else:
                winner = max(
                    (d for d in p.drafts.values() if d.generation <= g),
                    key=lambda d: d.fitness,
                    default=None,
                )
            p.predictions[f"gen{g}_judge"] = winner.text if winner else ""


def evaluate(populations: list[Population], suite: Suite) -> dict[str, Any]:
    """References enter only here, after search and preference scoring are complete."""
    metric = CHRF(word_order=2)
    stages = [*populations[0].predictions, "oracle_at_pool"]
    details: dict[str, dict[str, dict[str, float]]] = {stage: {} for stage in stages}
    for key, rows in suite.items():
        group = [p for p in populations if p.source.split == key]
        refs = [r["tgt"] for r in rows]
        for normalized in [False, True] if group[0].source.forward else [False]:
            gold = [to_inali_norm(t) for t in refs] if normalized else refs
            oracle: list[str] = []
            for p, ref in zip(group, gold, strict=True):
                pool = [to_inali_norm(t) if normalized else t for t in p.drafts]
                oracle.append(
                    max(pool, key=lambda t, r=ref: metric.sentence_score(t, [r]).score, default="")
                )
            label = "chrfpp_inali" if normalized else "chrfpp"
            for stage in stages:
                preds = oracle
                if stage != "oracle_at_pool":
                    preds = [p.predictions[stage] for p in group]
                    if normalized:
                        preds = [to_inali_norm(t) for t in preds]
                details[stage].setdefault(key, {})[label] = metric.corpus_score(preds, [gold]).score

    progress = {}
    for stage, splits in details.items():
        forward = [s for s in splits.values() if "chrfpp_inali" in s]
        reverse = [s for s in splits.values() if "chrfpp_inali" not in s]
        to_nah = fmean(s["chrfpp"] for s in forward) if forward else None
        from_nah = fmean(s["chrfpp"] for s in reverse) if reverse else None
        inali = fmean(s["chrfpp_inali"] for s in forward) if forward else None
        progress[stage] = {
            "ALL": fmean(v for v in (to_nah, from_nah) if v is not None),
            "->NAH": to_nah,
            "NAH->": from_nah,
            "->NAH_INALI": inali,
        }
    return {"progression": progress, "splits": details}


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.split == "test" and args.export_preferences:
        raise ValueError("Locked test evaluation cannot export preference pairs")
    if min(args.batch_size, args.max_new_tokens, args.elite_size) < 1 or args.generations < 0:
        raise ValueError("Expected positive budgets and nonnegative generation count")
    suite = load_suite(args.benchmarks, args.split, allow_test=args.allow_test)
    output: Path = args.output_dir
    prefs: Path | None = args.export_preferences
    files = [args.benchmarks, output / "report.json", output / "predictions.jsonl"]
    if prefs:
        files.append(prefs)
    if len({path.resolve() for path in files}) != len(files):
        raise ValueError("Benchmark, predictions, report and preferences must use distinct paths")
    populations = [
        Population(
            Source(k, i, r["src"], r["src_lang"], r["tgt_lang"], r.get("variant", "unknown"))
        )
        for k, rows in suite.items()
        for i, r in enumerate(rows)
    ]
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    seed_population(populations, args)
    bs = args.batch_size
    # Oracle uses fs.score_texts with deduplication, length bucketing and the
    # checkpoint's prefix/pooling metadata. Bound host embedding and pair tensors.
    fitness = Fitness(
        Oracle(*load_scorer(args.qe_backbone, args.qe_weights, "qe_head.pt", args.device), bs, 320),
        encoder(args.embed_model, args.device, bs, dialect=False) if args.embed_model else None,
        encoder(args.variant_model, args.device, bs, dialect=True) if args.variant_model else None,
    )
    synth = Translator(args.synth_model, args.device, args) if args.generations else None
    for block in batched(populations, 128):
        evolve(block, fitness, synth, args.generations)
    del synth, fitness
    gc.collect()
    judge = Oracle(
        *load_scorer(
            args.judge_backbone or args.qe_backbone, args.judge_weights, "best_head.pt", args.device
        ),
        bs,
        640,
    )
    output.mkdir(parents=True, exist_ok=True)
    if prefs:
        prefs.parent.mkdir(parents=True, exist_ok=True)
    with prefs.open("w", encoding="utf-8") if prefs else nullcontext() as stream:
        for block in batched(populations, 16):
            judge_pool(block, judge, args.generations, args.elite_size, stream)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for p in populations:
            record = {
                **asdict(p.source),
                "predictions": p.predictions,
                "pool": [{**asdict(d), "fitness": d.fitness} for d in p.drafts.values()],
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {
        "arguments": vars(args),
        "counts": {k: len(rows) for k, rows in suite.items()},
        **evaluate(populations, suite),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument("--benchmarks", type=Path, default=Path("data/mix_v3/eval_benchmarks.json"))
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument(
        "--generators",
        nargs="+",
        metavar="MODEL[:FWD:REV]",
        default=[SPECIALISTS[0] + ":4:4", SPECIALISTS[1] + ":4:0", SPECIALISTS[2] + ":0:4"],
    )
    p.add_argument("--synth-model", default=SPECIALISTS[3])
    p.add_argument("--qe-backbone", default=BASE)
    p.add_argument("--qe-weights", required=True, help="Packed QE-4B-v1.5 checkpoint")
    p.add_argument("--judge-backbone")
    p.add_argument("--judge-weights", required=True)
    p.add_argument("--embed-model")
    p.add_argument("--variant-model")
    p.add_argument("--generations", type=int, default=2)
    p.add_argument("--elite-size", type=int, default=4, help="Gen-0 finalists per source")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--seed", type=int, default=4201)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--export-preferences", type=Path, help="Dev-only preference scoring JSONL")
    return p


def main() -> None:
    report = run(parser().parse_args())
    print(json.dumps(report["progression"], indent=2))


if __name__ == "__main__":
    main()
