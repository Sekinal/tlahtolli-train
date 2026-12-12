"""THINK_COLDSTART_V2 and the shared THINK_GATE_0 evaluation protocol.

Run with --output-dir RUN [--plan-style extended]. For a standalone diagnostic
use --mode gate --candidate RUN/best_dev_merged --output-dir GATE.
Inputs are the project's human bitext exports, never generated translations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

import polars as pl

from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

RL11 = "Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-rl11-preview"
DATA = Path("data/mix_v3")
COLD_MIX = {"direct": 7, "planned": 7, "pivot": 3, "living": 2, "immediate": 1}
CONTROL = re.compile(r"<\s*/?\s*think\b|<\||(?:^|\s)(?:D|C|POL|TIME|CHECK|NUM|SPAN|LEN|Q)=", re.I)
key = lru_cache(maxsize=400_000)(dedup_key)


def build_source_plan(src: str, src_lang: str, variant: str, plan_style: str = "compact") -> str:
    """Emit only finite control labels, counts and one-based word positions."""
    if plan_style not in ("compact", "extended"):
        raise ValueError("unknown planning style")
    dialect = variant if re.fullmatch("[a-z]{3}", variant) else "UNK"
    words = re.findall(r"\w+(?:['’]\w+)?", src.casefold())
    tokens = set(words)
    negators = {
        "es": {"no", "ni", "nunca", "jamás", "tampoco", "nadie"},
        "en": {"not", "never", "no", "neither", "nobody", "nothing"},
        "nah": {"amo", "ahmo", "amoʼ", "ayamo", "ax", "amō"},
    }.get(src_lang, set())
    negative = bool(tokens & negators) or (
        src_lang == "en" and any(w.endswith(("n't", "n’t")) for w in words)
    )
    times = {
        "es": {
            "PAST": {"ayer", "anoche", "antes", "fue", "fueron", "había", "estaba", "hizo"},
            "PRES": {"ahora", "actualmente", "es", "son", "está", "están"},
            "FUT": {"mañana", "pronto", "será", "serán", "habrá"},
        },
        "en": {
            "PAST": {"yesterday", "ago", "was", "were", "did", "had", "went"},
            "PRES": {"now", "currently", "is", "are", "am"},
            "FUT": {"tomorrow", "will", "shall"},
        },
    }
    hits = [t for t, hints in times.get(src_lang, {}).items() if tokens & hints]
    tense = hits[0] if len(hits) == 1 else "UNK"
    clauses = max(
        1,
        len(
            [
                s
                for s in re.split(
                    r"[;.!?]+|,(?!\d)|\b(?:pero|porque|but|because)\b", src.casefold()
                )
                if re.search(r"\w", s)
            ]
        ),
    )
    numbers = len(re.findall(r"\b\d+(?:[.,]\d+)*\b", src))
    tags = [
        tag
        for tag, active in [
            ("NEG", negative),
            ("NUM", numbers),
            ("Q", "?" in src),
            ("CL", clauses > 1),
        ]
        if active
    ]
    fields = [
        f"D={dialect}",
        f"C={clauses}",
        "POL=NEG" if negative else "POL=POS",
        f"TIME={tense}",
        f"NUM={numbers if numbers < 2 else '2+'}",
    ]
    if plan_style == "extended" and words:
        pos = max(range(len(words)), key=lambda i: len(words[i]), default=0) + 1
        fields.extend(
            [
                f"LEN={len(words)}",
                f"SPAN={max(1, pos - 1)}-{min(len(words), pos + 1)}",
                f"Q={int('?' in src)}",
            ]
        )
        tags.append("SPAN")
    fields.append("CHECK=" + (",".join(tags) or "OK"))
    return (" " if plan_style == "compact" else "\n").join(fields)


@dataclass(frozen=True)
class Pair:
    src: str
    tgt: str
    src_lang: str
    tgt_lang: str
    variant: str
    replay_prompt: str = ""

    def prompt(self) -> str:
        return build_prompt(vars(self))

    def dedup_keys(self) -> tuple[str, str]:
        return key(self.src), key(self.tgt)

    def stratum(self) -> str:
        return f"{self.variant}_{self.src_lang}_to_{self.tgt_lang}"


def exclusions(benchmarks: Path, contrasts: Path) -> tuple[set[str], dict[str, list[Pair]]]:
    banned: set[str] = set()
    dev: dict[str, list[Pair]] = {}
    for name, rows in json.loads(benchmarks.read_text()).items():
        for r in rows:
            p = Pair(r["src"], r["tgt"], r["src_lang"], r["tgt_lang"], r.get("variant", "unknown"))
            banned.update(p.dedup_keys())
            if "_dev_" in name:
                dev.setdefault(name, []).append(p)
    with contrasts.open() as stream:
        for line in stream:
            if line.strip():
                obj = json.loads(line)
                for field in ("reference", "same_es_row", "changed_es_row"):
                    banned.update(key(obj[field][col]) for col in ("es_text", "nah_text"))
    if not dev or not banned:
        raise ValueError("Missing dev splits or exclusion data")
    return banned, dev


def read_pairs(path: Path, stream: str, banned: set[str]) -> list[Pair]:
    """Allowlist only authentic MT tasks and known human parallel schemas."""
    out: list[Pair] = []
    seen: set[tuple[str, str]] = set()
    for r in pl.read_parquet(path).iter_rows(named=True):
        v = str(r.get("variant") or "unknown").lower()
        if (
            v in ("nci", "ppl")
            or r.get("domain") == "religious"
            or re.search("bible|jw_org|synthetic|backtrans", str(r.get("source", "")), re.I)
            or r.get("synthetic")
            or r.get("is_synthetic")
        ):
            continue
        if stream == "pivot":
            src, tgt = r["es_text"], r["nah_text"]
            sl, tl = "es", "nah"
            if len(out) % 2:
                src, tgt, sl, tl = tgt, src, tl, sl
        elif stream == "living":
            if "prompt" in r and "reference" in r:
                src, tgt = r["prompt"].partition("\n")[2], r["reference"]
            else:
                src, tgt = r["src_text"], r["tgt_text"]
            sl, tl = r["src_lang"], r["tgt_lang"]
        else:
            if stream == "sentinel":
                if r["bucket"] != "secular_mt":
                    continue
            elif r["task"] not in ("mt_gold_to_nah", "mt_gold_from_nah"):
                continue
            u, a = r["messages"]
            header, _, src = u["content"].partition("\n")
            tgt = a["content"]
            if header.startswith("Translate"):
                if "English" not in header:
                    continue
                sl, tl = ("en", "nah") if "from English" in header else ("nah", "en")
            else:
                sl, tl = (
                    ("nah", "es")
                    if "español" in header and "del español" not in header
                    else ("es", "nah")
                )
        src, tgt = (src or "").strip(), (tgt or "").strip()
        if {sl, tl} not in ({"es", "nah"}, {"en", "nah"}) or not all(
            8 <= len(t) <= 260 and "\n" not in t and not CONTROL.search(t) for t in (src, tgt)
        ):
            continue
        replay = r["messages"][0]["content"] if stream == "stage2" else ""
        p = Pair(src, tgt, sl, tl, v, replay)
        sig = p.dedup_keys()
        if all(sig) and not banned.intersection(sig) and sig not in seen:
            out.append(p)
            seen.add(sig)
    if not out:
        raise ValueError(f"No eligible human pairs for {stream} in {path}")
    return out


def holdout(args: argparse.Namespace) -> tuple[set[str], dict[str, list[Pair]], list[Pair]]:
    banned, dev = exclusions(args.benchmarks, args.contrasts)
    candidates = read_pairs(args.sentinel_parquet, "sentinel", banned)
    # Independent of optimizer seed/style. Prefer 16 per benchmark-like stratum,
    # then round-robin remaining living strata where internal data are sparse.
    random.Random(1307).shuffle(candidates)
    wanted = {rows[0].stratum() for rows in dev.values()}
    groups: dict[str, list[Pair]] = defaultdict(list)
    for p in candidates:
        groups[p.stratum()].append(p)
    result: list[Pair] = []
    for names, quota in [(sorted(wanted), 16), (sorted(groups), len(candidates))]:
        for _ in range(quota):
            added = False
            for name in names:
                while groups[name]:
                    p = groups[name].pop()
                    if not banned.intersection(p.dedup_keys()):
                        result.append(p)
                        banned.update(p.dedup_keys())
                        added = True
                        if len(result) == 224:
                            random.Random(1308).shuffle(result)
                            return banned, dev, result
                        break
            if not added:
                break
    raise ValueError("Need 224 independent internal sentinel pairs")


def parallel_pools(args: argparse.Namespace, banned: set[str]) -> dict[str, list[Pair]]:
    pools = {
        name: read_pairs(path, name, banned)
        for name, path in [
            ("stage2", args.sft_parquet),
            ("pivot", args.pivot_parquet),
            ("living", args.living_parquet),
        ]
    }
    print("Eligible pairs", {k: len(v) for k, v in pools.items()}, flush=True)
    return pools


def mixture(counts: dict[str, int], n: int, rng: random.Random) -> Iterator[str]:
    """Shuffle exact blocks. Use largest remainders for an incomplete last block."""
    block = sum(counts.values())
    while n > 0:
        size = min(n, block)
        quotas = {k: v * size // block for k, v in counts.items()}
        for k in sorted(counts, key=lambda k: -(counts[k] * size % block))[
            : size - sum(quotas.values())
        ]:
            quotas[k] += 1
        names = list(Counter(quotas).elements())
        rng.shuffle(names)
        yield from names
        n -= size


def cold_samples(pools: dict[str, list[Pair]], n: int, seed: int) -> Iterator[tuple[str, Pair]]:
    rng = random.Random(seed)
    easy = [
        p for p in pools["living"] if len(p.src.split()) <= 8 and not re.search(r"[,;?!\d]", p.src)
    ]
    sources = {**pools, "immediate": easy}
    for rows in sources.values():
        rng.shuffle(rows)
    seen: set[tuple[str, ...]] = set()
    for name in mixture(COLD_MIX, n, rng):
        rows = sources["stage2" if name in ("direct", "planned") else name]
        while rows:
            p = rows.pop()
            sig = tuple(sorted(p.dedup_keys()))
            if sig not in seen:
                seen.add(sig)
                yield name, p
                break
        else:
            raise ValueError(f"Insufficient unique human examples in {name}")


@dataclass
class Sequence:
    """Half-open spans in unshifted token coordinates, right padded only."""

    ids: list[int]
    control: tuple[int, int]
    answer: tuple[int, int]
    control_eos: bool = False

    def counts(self) -> tuple[int, int]:
        return self.control[1] - self.control[0] + int(self.control_eos), self.answer[
            1
        ] - self.answer[0]


def tensors(rows: list[Sequence], pad: int, device: str) -> tuple[Any, Any, Any]:
    import torch

    width = max(len(r.ids) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long, device=device)
    ctrl = torch.zeros((len(rows), width - 1), device=device)
    ans = torch.zeros_like(ctrl)
    for i, r in enumerate(rows):
        ids[i, : len(r.ids)] = torch.tensor(r.ids, device=device)
        if r.control_eos:
            ctrl[i, len(r.ids) - 2] = 1
        for mask, (start, end) in ((ctrl, r.control), (ans, r.answer)):
            if not 1 <= start <= end <= len(r.ids):
                raise ValueError("Invalid supervision span")
            mask[i, start - 1 : end - 1] = 1
    return ids, ctrl, ans


@dataclass
class Plan:
    tokens: list[int]  # includes exact closure, excludes controller separator
    length: int
    forced: bool

    @property
    def sampled(self) -> int:
        return self.length if self.forced else len(self.tokens)


def plan_metrics(plans: list[Plan]) -> dict[str, float]:
    sizes = sorted(p.length for p in plans)
    rate = mean(int(p.forced) for p in plans)
    return {
        "natural_close_rate": 1 - rate,
        "forced_close_rate": rate,
        "mean_think_tokens": mean(sizes),
        "p95_think_tokens": sizes[math.ceil(0.95 * len(sizes)) - 1],
    }


def split_plan(tokens: list[int], close: list[int], limit: int) -> Plan:
    tokens = tokens[:limit]
    for i in range(len(tokens) - len(close) + 1):
        if tokens[i : i + len(close)] == close:
            return Plan(tokens[:i] + close, i, False)
    return Plan(tokens + close, len(tokens), True)


class Controller:
    def __init__(self, model: Any, tok: Any, args: argparse.Namespace):
        self.model = model
        self.tok = tok
        self.device = str(model.device)
        self.limit = int(args.max_think_tokens)
        self.answer_limit = int(args.answer_tokens)
        self.pad = int(tok.pad_token_id)
        self.eos = int(tok.eos_token_id)
        self.close = self.encode("</think>")
        self.separator = self.encode("\n\n")
        self.direct_suffix = self.encode("<think>\n\n</think>\n\n")
        if not 1 <= self.limit <= 90 or self.answer_limit < 1:
            raise ValueError("Invalid generation budgets")
        if (
            not self.close
            or tok.decode(self.close) != "</think>"
            or self.direct_suffix[-len(self.close + self.separator) :]
            != self.close + self.separator
        ):
            raise ValueError("Incompatible Qwen thinking delimiters")
        self.direct("Check")
        self.open("Check")

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def direct(self, prompt: str) -> list[int]:
        ids = _render_4b_prompt_ids(self.tok, prompt)
        if ids[-len(self.direct_suffix) :] != self.direct_suffix:
            raise ValueError("Expected the Qwen no-thinking generation template")
        return ids

    def open(self, prompt: str) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
        )
        if not text.endswith("<think>\n"):
            raise ValueError("Expected the Qwen thinking generation template")
        return self.encode(text)

    def supervised(self, p: Pair, stream: str, style: str) -> Sequence:
        if not p.tgt or CONTROL.search(p.tgt) or CONTROL.search(p.replay_prompt):
            raise ValueError("Expected an unmarked human answer")
        if stream == "direct":
            full = self.direct(p.replay_prompt or p.prompt())
            start = len(full) - len(self.close + self.separator)
        else:
            prompt = self.open(p.prompt())
            start = len(prompt)
            plan = (
                []
                if stream == "immediate"
                else self.encode(build_source_plan(p.src, p.src_lang, p.variant, style) + "\n")
            )
            if len(plan) + len(self.close) > self.limit:
                raise ValueError("Plan does not fit the configured reasoning budget")
            full = prompt + plan + self.close + self.separator
        ids = full + self.encode(p.tgt) + [self.eos]
        # EOS is a format delimiter, never part of the human token denominator.
        return Sequence(ids, (start, len(full)), (len(full), len(ids) - 1), control_eos=True)

    def generate(
        self, prefixes: list[list[int]], temperature: float, *, thinking: bool
    ) -> list[list[int]]:
        import torch

        self.model.eval()
        _set_use_cache(self.model, True)
        width = max(map(len, prefixes))
        ids = torch.tensor(
            [[self.pad] * (width - len(p)) + p for p in prefixes], device=self.device
        )
        lengths = torch.tensor([len(p) for p in prefixes], device=self.device)
        mask = (torch.arange(width, device=self.device)[None, :] >= width - lengths[:, None]).long()
        kwargs: dict[str, Any] = {}
        if temperature:
            kwargs.update(temperature=temperature, top_p=0.95, top_k=0)
        if thinking:
            # Multi-token closers are matched after generation. Never treat just
            # their last token as EOS, since that could also occur in a plan.
            kwargs["suppress_tokens"] = [self.eos, self.pad]
        stop = self.close[0] if thinking and len(self.close) == 1 else self.eos
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=temperature > 0,
                max_new_tokens=self.limit if thinking else self.answer_limit,
                use_cache=True,
                eos_token_id=stop,
                pad_token_id=self.pad,
                **kwargs,
            )
        rows: list[list[int]] = output[:, width:].tolist()
        return [r[: r.index(stop) + 1] if stop in r else r for r in rows]

    def plans(self, prefixes: list[list[int]], temperature: float = 0) -> list[Plan]:
        return [
            split_plan(t, self.close, self.limit)
            for t in self.generate(prefixes, temperature, thinking=True)
        ]

    def answers(
        self, prefixes: list[list[int]], temperature: float = 0
    ) -> list[tuple[list[int], str]]:
        result: list[tuple[list[int], str]] = []
        for ids in self.generate(prefixes, temperature, thinking=False):
            body = ids[:-1] if ids and ids[-1] == self.eos else ids
            raw = self.tok.decode(body, skip_special_tokens=False).strip()
            # Reject extra reasoning/role markers before cleaning or scoring.
            text = "" if CONTROL.search(raw) or "\n" in raw else clean_generation(raw)
            result.append((ids, text))
        return result


def optimizer(model: Any, lr: float) -> Any:
    return build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=lr,
        adam_lr=lr,
        embed_lr=lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )[0]


def attach_policy(model: Any) -> None:
    # The shared wrapper divides alpha by sqrt(r). Pass 32/sqrt(16)
    # for ordinary LoRA scaling alpha/r = 2, including during merged export.
    stats = apply_4b_rslora(model, r=16, alpha=32 / math.sqrt(16))
    if not stats["wrapped_linears"]:
        raise ValueError("No Qwen text projections found")


def dual_mask_loss(lp: Any, control: Any, human: Any, n_control: int, n_human: int) -> Any:
    return -(lp * human).sum() / n_human - 0.20 * (lp * control).sum() / n_control


def replay_step(actor: Controller, rows: list[Sequence], opt: Any, micro: int) -> float:
    actor.model.train()
    _set_use_cache(actor.model, False)
    opt.zero_grad()
    nc, nh = map(sum, zip(*(r.counts() for r in rows), strict=True))
    total = 0.0
    for start in range(0, len(rows), micro):
        group = rows[start : start + micro]
        ids, control, human = tensors(group, actor.pad, actor.device)
        lp = compute_4b_chunked_token_logprobs(actor.model, ids, token_mask=control + human)
        loss = dual_mask_loss(lp, control, human, nc, nh)
        loss.backward()
        total += float(loss.detach())
    if not math.isfinite(opt.step(max_grad_norm=0.5)):
        raise FloatingPointError("Non-finite replay gradient")
    return total


def valid_answer(pair: Pair, text: str) -> bool:
    from tlahtolli_train.qwen35_4b_rl11_qe import _is_invalid

    return (
        not CONTROL.search(text)
        and any(c.isalpha() for c in text)
        and not _is_invalid(pair.src, text, is_to_nah=pair.tgt_lang == "nah")
    )


def metrics(rows: list[Pair], preds: list[str], names: list[str], seconds: float) -> dict[str, Any]:
    groups: dict[str, list[int]] = defaultdict(list)
    dialect: list[int] = []
    for i, (p, text, name) in enumerate(zip(rows, preds, names, strict=True)):
        groups[name].append(i)
        if p.tgt_lang == "nah" and p.variant in ("azz", "ppl"):
            unexpected = set(text.lower().split()) - set(p.tgt.lower().split())
            dialect.append(int(any(w.endswith("tl") for w in unexpected)))
    scores: dict[str, dict[str, float]] = {}
    to_nah: list[str] = []
    for name, indices in groups.items():
        forward = rows[indices[0]].tgt_lang == "nah"
        if forward:
            to_nah.append(name)
        scores[name] = score_predictions(
            [preds[i] for i in indices], [rows[i].tgt for i in indices], is_nah_target=forward
        )
        scores[name]["n"] = len(indices)

    def avg(field: str, keys: list[str]) -> float:
        return round(mean(scores[k][field] for k in keys), 4) if keys else 0.0

    return {
        "n": len(rows),
        "mean_chrfpp_all": avg("chrfpp", list(groups)),
        "mean_chrfpp_to_nah": avg("chrfpp", to_nah),
        "mean_chrfpp_from_nah": avg("chrfpp", [k for k in groups if k not in to_nah]),
        "mean_chrfpp_to_nah_inali": avg("chrfpp_inali", to_nah),
        "bleu": avg("bleu", list(groups)),
        "dialect_confusion": mean(dialect) if dialect else None,
        "time_per_sentence": seconds / len(rows),
        "final_answer_validity": mean(
            int(valid_answer(p, t)) for p, t in zip(rows, preds, strict=True)
        ),
        "benchmarks": scores,
    }


class Evaluation:
    def __init__(
        self,
        args: argparse.Namespace,
        actor: Controller,
        original: Controller,
        dev: dict[str, list[Pair]],
        sentinel: list[Pair],
    ):
        self.args = args
        self.actor = actor
        self.original = original
        self.dev = dev
        self.rows = sentinel
        self.cache: dict[Pair, str] = {}
        self.best = -math.inf
        self.short = False
        self.batch = int(args.eval_batch_size)
        self.out: Path = args.output_dir
        self.out.mkdir(exist_ok=True, parents=True)
        self.save("sentinel", [vars(p) for p in sentinel])

    def save(self, name: str, data: Any) -> None:
        (self.out / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def greedy(self, rows: list[Pair]) -> tuple[list[Plan], list[str]]:
        plans: list[Plan] = []
        texts: list[str] = []
        for i in range(0, len(rows), self.batch):
            prefixes = [self.actor.open(p.prompt()) for p in rows[i : i + self.batch]]
            batch = self.actor.plans(prefixes)
            plans.extend(batch)
            answers = self.actor.answers(
                [x + z.tokens + self.actor.separator for x, z in zip(prefixes, batch, strict=True)]
            )
            texts.extend(t for _, t in answers)
        return plans, texts

    def decode(
        self, model: Controller, rows: list[Pair], plans: list[Plan] | None = None
    ) -> list[str]:
        prefixes = (
            [model.direct(p.prompt()) for p in rows]
            if plans is None
            else [
                model.open(p.prompt()) + z.tokens + model.separator
                for p, z in zip(rows, plans, strict=True)
            ]
        )
        return [
            text
            for i in range(0, len(rows), self.batch)
            for _, text in model.answers(prefixes[i : i + self.batch])
        ]

    def gate(self) -> dict[str, Any]:
        rows = self.rows
        arms: dict[str, Any] = {}
        names = [r.stratum() for r in rows]

        def record(name: str, texts: list[str], start: float) -> None:
            arms[name] = metrics(
                rows[: len(texts)], texts, names[: len(texts)], time.monotonic() - start
            )

        # Time the mandatory arms on 32 first, reusing every prediction.
        start = time.monotonic()
        direct: list[str] = []
        bridge: list[str] = []
        plans: list[Plan] = []
        greedy: list[str] = []
        elapsed = [0.0, 0.0, 0.0]
        for chunk in (rows[:32], rows[32:]):
            t = time.monotonic()
            missing = [p for p in chunk if p not in self.cache]
            if missing:
                ctx = (
                    disable_4b_rslora(self.actor.model)
                    if self.actor is self.original
                    else nullcontext()
                )
                with ctx:
                    self.cache.update(
                        zip(missing, self.decode(self.original, missing), strict=True)
                    )
            direct.extend(self.cache[p] for p in chunk)
            elapsed[0] += time.monotonic() - t
            t = time.monotonic()
            bridge.extend(self.decode(self.actor, chunk))
            elapsed[1] += time.monotonic() - t
            t = time.monotonic()
            z, y = self.greedy(chunk)
            plans.extend(z)
            greedy.extend(y)
            elapsed[2] += time.monotonic() - t
            if len(plans) == 32:
                projected = (time.monotonic() - start + 2 * elapsed[1]) * len(rows) / 32
                self.short = self.short or projected > 900
        for arm, values, secs in zip(
            ("DIRECT_ORIGINAL", "BRIDGE_DIRECT", "THINK_GREEDY"),
            (direct, bridge, greedy),
            elapsed,
            strict=True,
        ):
            arms[arm] = metrics(rows, values, names, secs)
        n = 32 if self.short else len(rows)
        t = time.monotonic()
        # A fixed cyclic derangement of the already randomly ordered sentinel.
        shuffled = self.decode(self.actor, rows[:n], plans[1:n] + plans[:1])
        record("THINK_SHUFFLED", shuffled, t)
        t = time.monotonic()
        empty = self.decode(self.actor, rows[:n], [Plan(self.actor.close, 0, True)] * n)
        record("THINK_EMPTY", empty, t)
        matched = metrics(rows[:n], greedy[:n], names[:n], 0.0)
        stats = plan_metrics(plans)
        a, b, c = [arms[k] for k in ("DIRECT_ORIGINAL", "BRIDGE_DIRECT", "THINK_GREEDY")]
        delta = round(c["mean_chrfpp_all"] - a["mean_chrfpp_all"], 4)
        drift = round(a["mean_chrfpp_all"] - b["mean_chrfpp_all"], 4)
        effect = round(matched["mean_chrfpp_all"] - arms["THINK_SHUFFLED"]["mean_chrfpp_all"], 4)
        inali = c["mean_chrfpp_to_nah_inali"] - a["mean_chrfpp_to_nah_inali"]
        valid = all(z.tokens[-len(self.actor.close) :] == self.actor.close for z in plans)
        promote = (
            valid
            and stats["natural_close_rate"] >= 0.98
            and drift < 0.20
            and delta >= 0.40
            and effect >= 0.25
            and inali >= 0
            and stats["mean_think_tokens"] <= 45
        )
        return {
            **arms,
            **stats,
            "controller_valid": valid,
            "bridge_regression": drift,
            "gain_over_direct": delta,
            "gain_over_shuffled": effect,
            "forward_inali_delta": inali,
            "promote": promote,
            "elapsed_sec": time.monotonic() - start,
        }

    def run(self, step: int, *, base: str | None, always_dev: bool = False) -> None:
        gate = self.gate()
        self.save(f"step_{step:04d}_gate", gate)
        print(
            "THINK_GATE_0",
            step,
            {k: v for k, v in gate.items() if not isinstance(v, dict)},
            flush=True,
        )
        if not (always_dev or gate["promote"] or self.args.always_dev):
            return
        named = [
            (k, p)
            for k, group in sorted(self.dev.items())
            for p in group[: self.args.dev_samples or None]
        ]
        rows = [p for _, p in named]
        start = time.monotonic()
        plans, texts = self.greedy(rows)
        dev = metrics(rows, texts, [k for k, _ in named], time.monotonic() - start)
        dev.update(plan_metrics(plans))
        self.save(f"step_{step:04d}_dev", dev)
        score = dev["mean_chrfpp_all"]
        print(f"THINK_GREEDY dev n={len(rows)} chrF++={score}", flush=True)
        if base and score > self.best:
            self.best = score
            _save_adapter_state(
                self.actor.model,
                self.out / "best_dev_adapter",
                {
                    "step": step,
                    "metric": score,
                    "base": base,
                    "r": 16,
                    "alpha": 32,
                    "use_rslora": False,
                    "plan_style": self.args.plan_style,
                },
            )
            _export_merged_copy(
                self.actor.model, self.actor.tok, base, self.out / "best_dev_merged"
            )
            from transformers import AutoTokenizer

            exported = AutoTokenizer.from_pretrained(self.out / "best_dev_merged")
            check = Controller(self.actor.model, exported, self.args)
            if (
                check.open("Check") != self.actor.open("Check")
                or check.direct("Check") != self.actor.direct("Check")
                or check.eos != self.actor.eos
            ):
                raise ValueError("Export changed the Qwen template or token IDs")


def parser(*, rl: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RL13_REASONING_SELFPLAY" if rl else "THINK_COLDSTART_V2"
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--original-model", default=RL11)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--benchmarks", type=Path, default=DATA / "eval_benchmarks.json")
    p.add_argument("--contrasts", type=Path, default=Path("reports/natural_contrasts/key.jsonl"))
    p.add_argument("--sft-parquet", type=Path, default=DATA / "stage2_sft.parquet")
    p.add_argument("--pivot-parquet", type=Path, default=DATA / "pivot_es_source.parquet")
    p.add_argument("--living-parquet", type=Path, default=DATA / "stage3_rl_prompts.parquet")
    p.add_argument("--sentinel-parquet", type=Path, default=DATA / "val_sft.parquet")
    p.add_argument("--steps", type=int, default=80 if rl else 128)
    p.add_argument("--lr", type=float, default=2e-6 if rl else 5e-6)
    p.add_argument("--plan-style", choices=("compact", "extended"), default="compact")
    p.add_argument("--max-think-tokens", type=int, default=64)
    p.add_argument("--answer-tokens", type=int, default=160)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument(
        "--dev-samples", type=int, default=150, help="Per split, 0 for all available rows"
    )
    p.add_argument("--always-dev", action="store_true", help="Evaluate dev even if gate fails")
    p.add_argument("--seed", type=int, default=1301)
    return p


def main() -> None:
    p = parser()
    p.add_argument("--mode", choices=("train", "gate"), default="train")
    p.add_argument("--candidate", help="Merged checkpoint or HF model ID for --mode gate")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-steps", type=int, nargs="+", default=[16, 32, 64, 96, 128])
    args = p.parse_args()
    if args.mode == "gate" and not args.candidate:
        p.error("Supply --candidate for --mode gate")
    import torch

    torch.manual_seed(args.seed)
    banned, dev, sentinel = holdout(args)
    training = args.mode == "train"
    model, tok = load_qwen35_4b(args.original_model, device=args.device, grad_ckpt=training)
    original = Controller(model, tok, args)
    if not training:
        candidate = Controller(
            *load_qwen35_4b(args.candidate, device=args.device, grad_ckpt=False), args
        )
        Evaluation(args, candidate, original, dev, sentinel).run(0, base=None)
        return
    attach_policy(model)
    evaluation = Evaluation(args, original, original, dev, sentinel)
    opt = optimizer(model, args.lr)
    pools = parallel_pools(args, banned)
    samples = cold_samples(pools, args.steps * args.batch_size, args.seed)
    for step in range(1, args.steps + 1):
        batch = []
        for _ in range(args.batch_size):
            stream, pair = next(samples)
            batch.append(original.supervised(pair, stream, args.plan_style))
        opt.set_lr_multiplier(min(step / 6, 1.0))
        loss = replay_step(original, batch, opt, args.micro_batch)
        print(f"THINK_COLDSTART_V2 {step} loss={loss:.5f}", flush=True)
        if step in args.eval_steps or step == args.steps:
            evaluation.run(step, base=args.original_model)
    _save_adapter_state(
        model,
        args.output_dir / "last_adapter",
        {
            "step": args.steps,
            "base": args.original_model,
            "r": 16,
            "alpha": 32,
            "use_rslora": False,
            "plan_style": args.plan_style,
        },
    )


if __name__ == "__main__":
    main()
