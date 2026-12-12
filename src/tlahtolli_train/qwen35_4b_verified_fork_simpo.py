"""Mine student-verified first-token corrections and fit discriminative rsLoRA.

prefix_ids are the common completion tokens (prompt_ids are separate).
Each continuation excludes the divergent token and includes EOS unless the
divergent token itself is EOS. No generated sequence enters human CE.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from sacrebleu.metrics.chrf import CHRF
from torch.nn import functional as F

from tlahtolli_train import v5_balanced_en_nlv as v5
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen35_4b_think_coldstart import Pair
from tlahtolli_train.qwen35_4b_think_rl import BACKBONE, load_scorer
from tlahtolli_train.tlahtolli_judge_4b import format_judge_text

if TYPE_CHECKING:
    from torch import Tensor

    from tlahtolli_train.frontier_stack import FastCompactingGenerator
    from tlahtolli_train.leakguard_v4 import LeakGuardV4
    from tlahtolli_train.v5_balanced_en_nlv import Row

METRIC = CHRF(word_order=2)
LIMIT = 160
type Ids = list[int]


def balanced(pairs: list[Pair], quota: int, rng: random.Random) -> list[Pair]:
    """Equal variety, language and direction marginals without fabricating empty cells.

    Water-fill English quotas within each direction. E.g. missing nlv-EN
    is offset by more EN in the supported varieties. Shrink all quotas together.
    """
    if quota < 1:
        raise ValueError("Quota must be positive")
    groups: dict[tuple[bool, str, str], list[Pair]] = defaultdict(list)
    seen: set[str] = set()
    for p in rng.sample(pairs, len(pairs)):
        prompt = p.prompt()
        if prompt in seen:
            continue
        seen.add(prompt)
        forward = p.tgt_lang == "nah"
        groups[forward, p.variant, p.src_lang if forward else p.tgt_lang].append(p)
    for n in range(quota, 0, -1):
        out: list[Pair] = []
        for direction in (True, False):
            lo = {v: max(0, n - len(groups[direction, v, "es"])) for v in v5.VARS}
            hi = {v: min(n, len(groups[direction, v, "en"])) for v in v5.VARS}
            if any(lo[v] > hi[v] for v in v5.VARS) or not sum(lo.values()) <= 2 * n <= sum(
                hi.values()
            ):
                break
            for _ in range(2 * n - sum(lo.values())):
                pick = min((v for v in v5.VARS if lo[v] < hi[v]), key=lo.__getitem__)
                lo[pick] += 1
            for v, k in lo.items():
                out.extend(groups[direction, v, "en"][:k])
                out.extend(groups[direction, v, "es"][: n - k])
        else:
            rng.shuffle(out)
            print(
                "Requested",
                8 * quota,
                "realized",
                len(out),
                Counter(p.stratum() for p in out),
                flush=True,
            )
            return out
    raise ValueError(f"Insufficient gold for balance: { {k: len(v) for k, v in groups.items()} }")


def split_pairs(
    gold: list[Pair], quota: int, val_quota: int, seed: int
) -> tuple[list[Pair], list[Pair]]:
    rng = random.Random(seed)
    val = balanced(gold, val_quota, rng)
    blocked = {k for p in val for k in p.dedup_keys()}
    train = balanced([p for p in gold if blocked.isdisjoint(p.dedup_keys())], quota, rng)
    return train, val


def first_divergence(greedy: Ids, winner: Ids) -> int | None:
    """No invented EOS on identical or truncated strict prefixes."""
    return next((i for i, (a, b) in enumerate(zip(greedy, winner, strict=False)) if a != b), None)


def score(text: str, ref: str) -> float:
    return float(METRIC.sentence_score(text, [ref]).score)


def gain(p: Pair, base: str, hyp: str, minimum: float, guard: LeakGuardV4) -> float | None:
    if (
        not v5.integrity(p.src, hyp)
        or guard.is_leaked(hyp)[0]
        or re.sub(r"\W", "", hyp.casefold()) == re.sub(r"\W", "", base.casefold())
    ):
        return None
    raw = score(hyp, p.tgt) - score(base, p.tgt)
    if raw < minimum:
        return None
    if p.tgt_lang == "nah":
        ref = to_inali_norm(p.tgt)
        if score(to_inali_norm(hyp), ref) < score(to_inali_norm(base), ref):
            return None
    return raw


@dataclass
class Candidate:
    pair: Pair
    prompt: Ids
    greedy: Ids
    winner: Ids
    index: int
    delta: float


def winners(
    pairs: list[Pair],
    prompts: list[Ids],
    greedy: list[Ids],
    samples: list[list[Ids]],
    tok: Any,
    guard: LeakGuardV4,
    judge: v5.Oracle | None,
) -> list[Candidate]:
    choices: list[Candidate] = []
    comparisons: list[str] = []
    for p, x, b, proposals in zip(pairs, prompts, greedy, samples, strict=True):
        base = v5.decode(tok, b)
        if not v5.clean(base) or guard.is_leaked(base)[0]:
            continue
        seen = {base}
        for ids in proposals:
            text = v5.decode(tok, ids)
            if not text or text in seen:
                continue
            seen.add(text)
            delta = gain(p, base, text, 5.0, guard)
            t = first_divergence(b, ids)
            if delta is None or t is None:
                continue
            choices.append(Candidate(p, x, b, ids, t, delta))
            if judge:
                comparisons.extend(
                    format_judge_text(p.src, a, c, p.src_lang, p.tgt_lang, p.variant)
                    for a, c in ((text, base), (base, text))
                )
    if judge and comparisons:
        ab, ba = judge(comparisons).view(-1, 2).unbind(1)
        margins = ((ab - ba) / 2).tolist()
        choices = [c for c, m in zip(choices, margins, strict=True) if math.isfinite(m) and m > 0]
    best: dict[Pair, Candidate] = {}
    for choice in choices:
        if choice.pair not in best or choice.delta > best[choice.pair].delta:
            best[choice.pair] = choice
    return list(best.values())


def verified_row(c: Candidate, tail: Ids, tok: Any, guard: LeakGuardV4) -> Row | None:
    t = c.index
    good = c.winner[: t + 1] + tail
    if len(good) > LIMIT:
        return None
    delta = gain(c.pair, v5.decode(tok, c.greedy), v5.decode(tok, good), 3.0, guard)
    if delta is None:
        return None
    p = c.pair
    return {
        "src": p.src,
        "src_lang": p.src_lang,
        "tgt_lang": p.tgt_lang,
        "variant": p.variant,
        "human_ref": p.tgt,
        "prompt_ids": c.prompt,
        "prefix_ids": c.greedy[:t],
        "t_star": t,
        "good_token": c.winner[t],
        "bad_token": c.greedy[t],
        "good_continuation_ids": tail,
        "bad_continuation_ids": c.greedy[t + 1 :],
        "winner_ids": c.winner,
        "proposal_delta_chrf": c.delta,
        "delta_chrf": delta,
    }


def verify(
    choices: list[Candidate], gen: FastCompactingGenerator, tok: Any, guard: LeakGuardV4
) -> list[Row]:
    # Prefill exactly prompt + shared greedy prefix + ONE alternative ID.
    active = [c for c in choices if c.winner[c.index] != tok.eos_token_id]
    tails = iter(
        gen.generate(
            [c.prompt + c.greedy[: c.index] + [c.winner[c.index]] for c in active],
            LIMIT - 1,
            temperature=0.0,
        )
        if active
        else []
    )
    out: list[Row] = []
    for c in choices:
        tail = [] if c.winner[c.index] == tok.eos_token_id else next(tails)
        row = verified_row(c, tail, tok, guard)
        if row:
            out.append(row)
    return out


def mine(args: argparse.Namespace) -> None:
    guard, gold = v5.inputs(args)
    pairs, val = split_pairs(gold, args.quota, args.val_quota, args.seed)
    torch.manual_seed(args.seed)
    gen, tok = v5.frozen(args.student, args.batch_size)
    prompts = [v5.encode(tok, p) for p in pairs]
    greedy = gen.generate(prompts, LIMIT, temperature=0.0)
    samples: list[list[Ids]] = [[] for _ in pairs]
    if args.samples < 1:
        raise ValueError("Need sampled student proposals")
    for _ in range(args.samples):
        for group, ids in zip(samples, gen.generate(prompts, LIMIT, temperature=0.75), strict=True):
            group.append(ids)
    for path in args.specialist:
        other, other_tok = v5.frozen(path, args.batch_size)
        if tok.get_vocab() != other_tok.get_vocab() or tok.eos_token_id != other_tok.eos_token_id:
            raise ValueError("Specialist tokenizer differs from student")
        for group, ids in zip(samples, other.generate(prompts, LIMIT), strict=True):
            group.append(ids)
        del other
    judge = None
    if args.judge_weights:
        judge = v5.Oracle(
            *load_scorer(BACKBONE, args.judge_weights, "best_head.pt", "cuda:0"),
            args.batch_size,
            640,
        )
    choices = winners(pairs, prompts, greedy, samples, tok, guard, judge)
    rows = verify(choices, gen, tok, guard)
    print(
        "Winners",
        len(choices),
        "verified",
        len(rows),
        "of",
        len(pairs),
        Counter((r["variant"], r["src_lang"], r["tgt_lang"]) for r in rows),
        flush=True,
    )
    if not rows:
        raise ValueError("No verified forks")
    out: Path = args.forks
    out.mkdir(parents=True, exist_ok=True)
    with (out / "verified_forks.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "split.json").write_text(
        json.dumps(
            {
                "student": args.student,
                "val": [vars(p) for p in val],
                "sha256": v5.file_hash(out / "verified_forks.jsonl"),
            },
            ensure_ascii=False,
        )
    )


@dataclass
class Fork:
    prompt: Ids
    good: Ids
    bad: Ids
    human: Ids
    index: int


def fork_loss(model: Any, batch: list[Fork], *, pair_only: bool = False) -> Tensor:
    examples = [(r.prompt, y) for r in batch for y in (r.good, r.bad, r.human)]
    lp, means = v5.completion_logps(model, examples)
    good, bad, human = means.view(-1, 3).unbind(1)
    simpo = F.softplus(0.5 - 2 * (good - bad))
    if pair_only:
        return (0.8 * simpo - 0.2 * human).mean()
    # At t* both causal contexts are identical. Subtracting the two token
    # log probabilities cancels log Z, giving the exact logit difference.
    idx = torch.tensor([len(r.prompt) + r.index - 1 for r in batch], device=lp.device)
    i = torch.arange(len(batch), device=lp.device) * 3
    margin = lp[i, idx] - lp[i + 1, idx]
    fork = F.softplus(0.5 - margin)
    return (0.5 * fork + 0.3 * simpo - 0.2 * human).mean()


def load_forks(
    args: argparse.Namespace, tok: Any, guard: LeakGuardV4, authentic: set[Pair]
) -> tuple[list[Fork], list[Pair]]:
    path = args.forks / "verified_forks.jsonl"
    meta = json.loads((args.forks / "split.json").read_text())
    if meta["student"] != args.student or meta["sha256"] != v5.file_hash(path):
        raise ValueError("Student or fork file changed since mining")
    val = [Pair(**data) for data in meta["val"]]
    if not val or not authentic.issuperset(val):
        raise ValueError("Unverified validation set")
    blocked = {k for p in val for k in p.dedup_keys()}
    items: list[Fork] = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        p = Pair(r["src"], r["human_ref"], r["src_lang"], r["tgt_lang"], r["variant"])
        if p not in authentic or not blocked.isdisjoint(p.dedup_keys()):
            raise ValueError("Unverified training pair or validation collision")
        prompt = v5.encode(tok, p)
        prefix = r["prefix_ids"]
        bad = prefix + [r["bad_token"]] + r["bad_continuation_ids"]
        winner = r["winner_ids"]
        t = first_divergence(bad, winner)
        base = v5.decode(tok, bad)
        delta = gain(p, base, v5.decode(tok, winner), 5.0, guard)
        if (
            t != len(prefix)
            or t is None
            or delta is None
            or not v5.clean(base)
            or guard.is_leaked(base)[0]
            or verified_row(
                Candidate(p, prompt, bad, winner, t, delta), r["good_continuation_ids"], tok, guard
            )
            != r
        ):
            raise ValueError("Invalid verified fork")
        good = prefix + [r["good_token"]] + r["good_continuation_ids"]
        items.append(Fork(prompt, good, bad, v5.answer_ids(tok, p.tgt), t))
    return items, val


def train(args: argparse.Namespace) -> None:
    guard, gold = v5.inputs(args)
    model, tok = v5.student(args, 16)
    items, val = load_forks(args, tok, guard, set(gold))
    gen = v5.generator(model, tok, args.eval_batch_size)
    prompts = [v5.encode(tok, p) for p in val]

    def free_scores() -> list[float]:
        predictions = gen.generate(prompts, LIMIT, temperature=0.0)
        return [score(v5.decode(tok, y), p.tgt) for p, y in zip(val, predictions, strict=True)]

    with v5.eval_mode(model):
        baseline = free_scores()

    def flips() -> Row:
        changes = [a - b for a, b in zip(free_scores(), baseline, strict=True)]
        up = sum(d > 0 for d in changes)
        down = sum(d < 0 for d in changes)
        return {
            "beneficial": up,
            "harmful": down,
            "flip_ratio": up / down if down else None,
            "val_count": len(changes),
        }

    v5.fit(args, model, tok, items, lambda m, b: fork_loss(m, b, pair_only=args.pair_only), flips)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    miner = commands.add_parser("mine-forks")
    learner = commands.add_parser("train")
    for cmd in (miner, learner):
        v5.common(cmd)
        cmd.add_argument(
            "--forks", type=Path, required=True, help="Directory for JSONL and split metadata"
        )
    miner.add_argument("--student", required=True)
    miner.add_argument("--specialist", action="append", default=[])
    miner.add_argument("--judge-weights", help="Judge adapter + best_head.pt directory or Hub repo")
    miner.add_argument("--samples", type=int, default=4)
    miner.add_argument("--batch-size", type=int, default=32)
    miner.add_argument(
        "--quota", type=int, default=512, help="Max prompts per variety and direction"
    )
    miner.add_argument("--val-quota", type=int, default=64)
    v5.training(learner, fork=True)
    learner.add_argument("--pair-only", action="store_true")
    args = parser.parse_args()
    if args.command == "mine-forks":
        mine(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
