"""Build source-only backtranslations and fit a balanced human-answer rsLoRA.

The released parquet files don't preserve complete row provenance. Pin the human
pools and exclusion files to Wave 5, then check actual strings again at training.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from functools import cache
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import torch

from tlahtolli_train import frontier_stack as fs
from tlahtolli_train import mix
from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.eggroll_es_4b import Oracle
from tlahtolli_train.eval_chrf import evaluate_suite
from tlahtolli_train.orthography import detect_orthography
from tlahtolli_train.qwen35_4b_gspo import (
    _render_4b_prompt_ids,
    _set_use_cache,
    apply_4b_rslora,
    load_qwen35_4b,
    merge_4b_rslora,
)
from tlahtolli_train.qwen35_4b_think_coldstart import CONTROL, Pair, key
from tlahtolli_train.qwen35_4b_think_rl import BACKBONE, load_scorer
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text
from tlahtolli_train.v4_mix_builder import SFT, SFT_SCHEMA, load_guard
from tlahtolli_train.v4_pdf_extract import BENCH, CONTRAST, file_hash

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator

    from torch import Tensor

    from tlahtolli_train.leakguard_v4 import LeakGuardV4

type Row = dict[str, Any]
type Example = tuple[list[int], list[int]]
type Target = tuple[str, str]  # variant, verbatim human Nahuatl
VARS = ("nhe", "nlv", "azz", "unknown")
# evals/wave5_evolution/mix_v4_manifest.json and the original v3 mono export.
GOLD_HASH = "81075d325e4a360bfdbbbc3706397847079cdda244a1ddf5148c0364aea01c92"
MONO_HASH = "415af33b6b2ad9c4788b8ea064f8b1890d8613c6ec0c8734eb92d070cfb2a825"
BENCH_HASH = "2b99b0c9c944a6dc6eb3f9186bb10fb391118425d4bb6656da65de2dbcf47a2e"
CONTRAST_HASH = "a1356fba04ddd4169990676dd726e0e3565157d570741dd1e43413bc86a01e5b"
SCHEMA = pl.Schema(
    {
        **SFT_SCHEMA,
        "source_is_synthetic": pl.Boolean,
        "target_is_synthetic": pl.Boolean,
        "weight": pl.Float64,
    }
)


def checked(path: Path, digest: str) -> Path:
    if file_hash(path) != digest:
        raise ValueError(f"Unexpected Wave-5 input hash for {path}")
    return path


def human(row: Row) -> bool:
    return (
        not any(v for k, v in row.items() if "synthetic" in k.lower())
        and row.get("human_verified", True) is True
        and not re.search("synthetic|backtrans|pivot|silver", str(row.get("source", "")), re.I)
    )


def clean(text: str) -> bool:
    return bool(
        0 < len(text) <= 360
        and any(c.isalpha() for c in text)
        and not CONTROL.search(text)
        and not re.search(r"[<>\n\r{}]|\.\.\.|�", text)
    )


def gold_pairs(rows: Iterable[Row], guard: LeakGuardV4) -> list[Pair]:
    """Recover only unambiguous gold bilingual prompts. Never guess the generic EN/FR template."""
    leaked = cache(guard.is_leaked)
    pairs: dict[tuple[str, str, str, str], Pair] = {}
    for row in rows:
        v, task = row["variant"], row["task"]
        if v not in VARS or task not in ("mt_gold_to_nah", "mt_gold_from_nah") or not human(row):
            continue
        user, answer = row["messages"]
        if (user["role"], answer["role"]) != ("user", "assistant"):
            continue
        header, _, src = user["content"].partition("\n")
        tgt = answer["content"]
        forward = task == "mt_gold_to_nah"
        if header.startswith(("Traduce", "¿Cómo", "¿Qué")):
            if forward != ("al náhuatl" in header):
                continue
            lang = "es"
        elif (
            header.startswith("Translate from English to Nahuatl")
            if forward
            else "to English" in header
        ):
            lang = "en"
        else:
            continue
        sl, tl = (lang, "nah") if forward else ("nah", lang)
        if not clean(src) or not clean(tgt) or leaked(src)[0] or leaked(tgt)[0]:
            continue
        p = Pair(src, tgt, sl, tl, v)
        a, b = p.dedup_keys()
        if a and b and a != b:
            pairs.setdefault((v, sl + tl, a, b), p)
    return list(pairs.values())


def inputs(args: argparse.Namespace) -> tuple[LeakGuardV4, list[Pair]]:
    guard = load_guard(checked(args.benchmarks, BENCH_HASH), checked(args.contrasts, CONTRAST_HASH))
    frame = pl.read_parquet(checked(args.gold, GOLD_HASH))
    pairs = gold_pairs(frame.iter_rows(named=True), guard)
    if not pairs:
        raise ValueError("No clean human bitext")
    return guard, pairs


@cache
def ortho(text: str) -> str:
    # v3 metadata can describe a whole document. Verify the individual sentence.
    return detect_orthography(text).orthography.value


def inali(text: str) -> bool:
    return ortho(text) == "inali"


def targets(
    mono: Iterable[Row], gold: list[Pair], guard: LeakGuardV4, *, min_inali_nhe_words: int = 8
) -> list[Target]:
    pool: list[Target] = []
    for p in gold:
        if p.src_lang != "es" or p.variant not in VARS[:3]:
            continue
        w = len(p.tgt.split())
        lo = min_inali_nhe_words if (p.variant == "nhe" and inali(p.tgt)) else 8
        if lo <= w <= 25 and not guard.is_pair_leaked(p.src, p.tgt)[0]:
            pool.append((p.variant, p.tgt))
    for row in mono:
        v, text = row["variant"], row["nah_text"]
        if v not in ("nhe", "nlv") or not human(row) or not clean(text):
            continue
        w = len(text.split())
        lo = min_inali_nhe_words if (v == "nhe" and inali(text)) else 8
        if (
            lo <= w <= 25
            and not mix.is_ui_l10n_source(row.get("source"))
            and not mix.is_noisy_spoken_transcript(row)
            and not guard.is_leaked(text)[0]
        ):
            pool.append((v, text))
    return pool


def select_targets(pool: list[Target], per_var: int, rng: random.Random) -> list[Target]:
    rng.shuffle(pool)
    pool.sort(key=lambda t: t[0] in ("nhe", "nlv") and inali(t[1]), reverse=True)
    selected: list[Target] = []
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    for v, text in pool:
        if counts[v] >= per_var:
            continue
        k = key(text)
        if k and k not in seen:
            seen.add(k)
            selected.append((v, text))
            counts[v] += 1
    print("Human BT targets", counts, flush=True)
    return selected


def integrity(src: str, hyp: str) -> bool:
    """Conservative number, internal proper noun, copy and length checks."""

    def numbers(s: str) -> Counter[str]:
        return Counter(re.findall(r"\d+(?:[.,]\d+)*", s))

    def words(s: str) -> list[str]:
        return re.findall(r"[^\W\d_]+", s)

    def names(s: str) -> set[str]:
        return {
            w.casefold()
            for i, w in enumerate(words(s))
            if len(w) > 1 and (w.isupper() or (i and w.istitle()))
        }

    a, b = words(src.casefold()), words(hyp.casefold())
    return (
        clean(hyp)
        and 0.4 <= len(hyp) / max(1, len(src)) <= 2.5
        and numbers(src) == numbers(hyp)
        and names(src) <= set(b)
        and names(hyp) <= set(a)
        and key(src) != key(hyp)
        and bool(b)
        and sum(w in a for w in b) < 0.8 * len(b)
        and not re.search(r"(.{1,24})\1{4,}", hyp.casefold())
    )


_ORTHO_TAGS: dict[str, tuple[str, str]] = {
    "inali": ("ortografía: inali", "inali orthography"),
    "ack": ("ortografía: ack", "ack orthography"),
    "sep": ("ortografía: sep", "sep orthography"),
    "traditional": ("ortografía: tradicional", "traditional orthography"),
}


def sft_rows(p: Pair, *, synthetic: bool, disentangle_nhe_ortho: bool = False) -> Iterator[Row]:
    if synthetic and (p.tgt_lang != "nah" or p.src_lang not in ("en", "es")):
        raise ValueError("Only ES/EN sources may be synthetic")
    base_prompt = p.prompt()
    prompts = [base_prompt]
    if p.tgt_lang == "nah" and p.variant == "nhe":
        o = ortho(p.tgt)
        if o == "inali":
            tag = _ORTHO_TAGS["inali"][0 if p.src_lang == "es" else 1]
            prompts.append(base_prompt.replace("(nhe))", f"(nhe), {tag})", 1))
        elif disentangle_nhe_ortho and o in _ORTHO_TAGS:
            tag = _ORTHO_TAGS[o][0 if p.src_lang == "es" else 1]
            prompts = [base_prompt.replace("(nhe))", f"(nhe), {tag})", 1)]
    for prompt in prompts:
        yield {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": p.tgt},
            ],
            "task": "mt_bt_to_nah"
            if synthetic
            else "mt_gold_" + ("to_nah" if p.tgt_lang == "nah" else "from_nah"),
            "variant": p.variant,
            "words": mix.word_count(prompt) + mix.word_count(p.tgt),
            "source_is_synthetic": synthetic,
            "target_is_synthetic": False,
            "weight": 0.7 if synthetic else 1.0,
        }


def capped(rows: list[Row]) -> list[Row]:
    # A <= .35(A + other), also when filtering disproportionately drops non-azz.
    limit = sum(r["variant"] != "azz" for r in rows) * 7 // 13
    out = []
    for row in rows:
        if row["variant"] == "azz":
            if not limit:
                continue
            limit -= 1
        out.append(row)
    return out


def replay(
    gold: list[Pair], budget: int, rng: random.Random, *, disentangle_nhe_ortho: bool = False
) -> list[Row]:
    buckets: dict[str, list[Pair]] = defaultdict(list)
    for p in gold:
        buckets[p.stratum()].append(p)
    for group in buckets.values():
        rng.shuffle(group)
    if disentangle_nhe_ortho:
        for k, group in buckets.items():
            if k.endswith(":nhe") and not k.startswith("nah->"):
                group.sort(key=lambda pair: inali(pair.tgt))
    out: list[Row] = []
    while buckets and len(out) < budget:
        for k in list(buckets):
            if len(out) >= budget:
                break
            out.extend(
                sft_rows(
                    buckets[k].pop(),
                    synthetic=False,
                    disentangle_nhe_ortho=disentangle_nhe_ortho,
                )
            )
            if not buckets[k]:
                del buckets[k]
    return capped(out)


def generator(model: Any, tok: Any, batch_size: int) -> fs.FastCompactingGenerator:
    return fs.FastCompactingGenerator(
        model, pad=tok.pad_token_id, eos=tok.eos_token_id, batch_size=batch_size, max_tokens=8192
    )


def frozen(path: str, batch_size: int) -> tuple[fs.FastCompactingGenerator, Any]:
    model, tok = load_qwen35_4b(path, grad_ckpt=False)
    model.eval().requires_grad_(False)
    fs.patch_gdn(model)
    _set_use_cache(model, True)
    return generator(model, tok, batch_size), tok


def encode(tok: Any, p: Pair) -> list[int]:
    return _render_4b_prompt_ids(tok, p.prompt())


def answer_ids(tok: Any, text: str) -> list[int]:
    return [*tok.encode(text, add_special_tokens=False), tok.eos_token_id]


def decode(tok: Any, ids: list[int]) -> str:
    if not ids or ids[-1] != tok.eos_token_id or set(ids[:-1]).intersection(tok.all_special_ids):
        return ""
    return tok.decode(ids[:-1], skip_special_tokens=False).strip()


def bt_pairs(
    selected: list[Target], gen: fs.FastCompactingGenerator, tok: Any, guard: LeakGuardV4
) -> list[Pair]:
    prompts = [Pair(t, "", "nah", lang, v) for v, t in selected for lang in ("en", "es")]
    samples = gen.generate([encode(tok, p) for p in prompts], 160)
    out: list[Pair] = []
    for p, ids in zip(prompts, samples, strict=True):
        text = decode(tok, ids)
        if integrity(p.src, text) and not guard.is_pair_leaked(text, p.src)[0]:
            out.append(Pair(text, p.src, p.tgt_lang, "nah", p.variant))
    return out


def qe_filter(pairs: list[Pair], qe: Oracle) -> list[Pair]:
    texts = [
        format_qe4b_text(a, b, sl, tl, p.variant)
        for p in pairs
        for a, b, sl, tl in ((p.src, p.tgt, p.src_lang, "nah"), (p.tgt, p.src, "nah", p.src_lang))
    ]
    scores = qe(texts).view(-1, 2).mean(1).tolist()
    return [p for p, s in zip(pairs, scores, strict=True) if math.isfinite(s) and s >= 0.8]


def read_pool(args: argparse.Namespace, guard: LeakGuardV4, gold: list[Pair]) -> list[Target]:
    mono = pl.read_parquet(checked(args.mono, MONO_HASH))
    min_w = 4 if getattr(args, "disentangle_nhe_ortho", False) else 8
    return targets(mono.iter_rows(named=True), gold, guard, min_inali_nhe_words=min_w)


def build(args: argparse.Namespace) -> None:
    guard, gold = inputs(args)
    rng = random.Random(args.seed)
    disentangle = bool(args.disentangle_nhe_ortho)
    selected = select_targets(read_pool(args, guard, gold), args.per_var, rng)
    gen, tok = frozen(args.champion, args.batch_size)
    pairs = bt_pairs(selected, gen, tok, guard)
    del gen
    if pairs and args.qe_weights:
        qe = Oracle(
            *load_scorer(BACKBONE, args.qe_weights, "qe_head.pt", "cuda:0"), args.batch_size, 512
        )
        pairs = qe_filter(pairs, qe)
    bt = capped(
        [r for p in pairs for r in sft_rows(p, synthetic=True, disentangle_nhe_ortho=disentangle)]
    )
    gold_rows = replay(gold, len(bt), rng, disentangle_nhe_ortho=disentangle)
    if not bt or not gold_rows:
        raise ValueError("Insufficient clean BT or replay")
    rows = bt + gold_rows
    rng.shuffle(rows)
    print("BT by direction before cap", Counter(p.stratum() for p in pairs))
    print("Final rows", Counter((r["task"], r["variant"]) for r in rows))
    args.data.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(args.data)


def validate_sft(
    rows: Iterable[Row],
    gold: list[Pair],
    pool: set[Target],
    guard: LeakGuardV4,
    *,
    disentangle_nhe_ortho: bool = False,
) -> Iterator[Row]:
    """Rejoin every assistant string to an authenticated input, including reverse replay."""
    authentic = set(gold)
    for row in rows:
        user, answer = row["messages"]
        header, _, src = user["content"].partition("\n")
        tgt = answer["content"]
        lang = "en" if header.startswith("Translate") else "es"
        sl, tl = ("nah", lang) if row["task"] == "mt_gold_from_nah" else (lang, "nah")
        p = Pair(src, tgt, sl, tl, row["variant"])
        bt = row["source_is_synthetic"]
        valid = (p.variant, p.tgt) in pool and integrity(tgt, src) if bt else p in authentic
        if (
            not valid
            or guard.is_pair_leaked(src, tgt)[0]
            or row not in sft_rows(p, synthetic=bt, disentangle_nhe_ortho=disentangle_nhe_ortho)
        ):
            raise ValueError("Unverified SFT row")
        yield row


def completion_logps(model: Any, examples: list[Example]) -> tuple[Tensor, Tensor]:
    """Right padding is invisible to active causal positions. Include EOS, exclude prompts."""
    width = max(len(x) + len(y) for x, y in examples)
    if width > 1024 or any(not x or not y for x, y in examples):
        raise ValueError("Empty or oversized example, refusing to truncate")
    ids = torch.tensor(
        [x + y + [0] * (width - len(x) - len(y)) for x, y in examples], device=model.device
    )
    bounds = torch.tensor([(len(x), len(x) + len(y)) for x, y in examples], device=model.device)
    pos = torch.arange(1, width, device=model.device)
    mask = (pos >= bounds[:, :1]) & (pos < bounds[:, 1:])
    lp = fs.token_logprobs(model, ids, token_mask=mask, chunk_tokens=64)
    return lp, lp.sum(1) / mask.sum(1)


def sft_loss(model: Any, batch: list[tuple[Example, float]]) -> Tensor:
    _, means = completion_logps(model, [ex for ex, _ in batch])
    weights = means.new_tensor([w for _, w in batch])
    # Divide by sample count so a BT-only microbatch still contributes 0.7x.
    return -(means * weights).mean()


def student(args: argparse.Namespace, rank: int) -> tuple[Any, Any]:
    torch.manual_seed(args.seed)
    model, tok = load_qwen35_4b(args.student, grad_ckpt=False)
    fs.patch_gdn(model)
    info = apply_4b_rslora(model, r=rank, alpha=2 * rank)
    if not fs.tune_training(model, checkpoint_every=1):
        raise ValueError("No trainable adapters")
    _set_use_cache(model, False)
    print(info, flush=True)
    return model, tok


@contextlib.contextmanager
def eval_mode(model: Any) -> Generator[None]:
    model.eval()
    model.gradient_checkpointing_disable()
    _set_use_cache(model, True)
    try:
        with torch.inference_mode():
            yield
    finally:
        _set_use_cache(model, False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()


def fit[T](
    args: argparse.Namespace,
    model: Any,
    tok: Any,
    items: list[T],
    objective: Callable[[Any, list[T]], Tensor],
    validate: Callable[[], Row] | None = None,
) -> None:
    if not items or min(args.batch_size, args.micro_batch, args.eval_every, args.epochs) < 1:
        raise ValueError("Need data and positive training settings")
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    dev = {
        k: v
        for k, v in json.loads(args.benchmarks.read_text()).items()
        if "_dev_" in k and "_test_" not in k
    }
    if len(dev) != 14:
        raise ValueError("Missing dev splits")
    opt = fs.BatchedMasterStep(build_frontier_optimizers(model, optimizer="adamw", lr=args.lr)[0])
    steps = math.ceil(len(items) / args.batch_size) * args.epochs
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)
    rng = random.Random(args.seed)
    step = 0
    best_score = -1.0
    best_step = 0
    best_adapter: dict[str, Tensor] | None = None
    for _ in range(args.epochs):
        rng.shuffle(items)
        for batch in batched(items, args.batch_size):
            model.train()
            opt.zero_grad()
            total = torch.zeros((), device=model.device)
            for micro in batched(batch, args.micro_batch):
                loss = objective(model, list(micro)) * (len(micro) / len(batch))
                loss.backward()
                total += loss.detach()
            norm = opt.step()
            if not math.isfinite(norm) or not math.isfinite(total.item()):
                raise FloatingPointError("Nonfinite loss/gradient")
            step += 1
            log: Row = {
                "step": step,
                "loss": total.item(),
                "grad_norm": norm,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30
                if torch.cuda.is_available()
                else 0.0,
            }
            if step % args.eval_every == 0 or step == steps:
                with eval_mode(model):
                    if validate:
                        log.update(validate())
                    report = evaluate_suite(
                        model,
                        tok,
                        dev,
                        bench_keys=sorted(dev),
                        max_samples=args.dev_samples,
                        batch_size=args.eval_batch_size,
                        max_new_tokens=160,
                    )
                (out / f"dev-{step}.json").write_text(json.dumps(report, ensure_ascii=False))
                log.update({k: v for k, v in report.items() if k.startswith("mean_")})
                score_all = float(report.get("mean_chrfpp_all", report.get("mean_all", -1.0)))
                if math.isfinite(score_all) and score_all > best_score:
                    best_score = score_all
                    best_step = step
                    best_adapter = {
                        n: p.detach().cpu().clone()
                        for n, p in model.named_parameters()
                        if p.requires_grad
                    }
                    torch.save(best_adapter, out / "best_adapter.pt")
                    log["is_best"] = True
            print(json.dumps(log), flush=True)
            with (out / "train.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            if step == steps:
                break
        if step == steps:
            break
    model.eval()
    model.gradient_checkpointing_disable()
    if best_adapter is not None:
        model.load_state_dict(best_adapter, strict=False)
        (out / "best_meta.json").write_text(
            json.dumps({"best_step": best_step, "best_mean_all": best_score}, indent=2)
        )
    merge_4b_rslora(model)
    _set_use_cache(model, True)
    model.save_pretrained(out / "merged")
    tok.save_pretrained(out / "merged")


def train_sft(args: argparse.Namespace) -> None:
    guard, gold = inputs(args)
    rows = list(
        validate_sft(
            pl.read_parquet(args.data).iter_rows(named=True),
            gold,
            set(read_pool(args, guard, gold)),
            guard,
            disentangle_nhe_ortho=bool(args.disentangle_nhe_ortho),
        )
    )
    model, tok = student(args, 32)
    items = [
        (
            (
                _render_4b_prompt_ids(tok, r["messages"][0]["content"]),
                answer_ids(tok, r["messages"][1]["content"]),
            ),
            float(r["weight"]),
        )
        for r in rows
    ]
    fit(args, model, tok, items, sft_loss)


def common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmarks", type=Path, default=BENCH)
    parser.add_argument("--contrasts", type=Path, default=CONTRAST)
    parser.add_argument("--gold", type=Path, default=Path("data/mix_v4") / SFT)
    parser.add_argument("--seed", type=int, default=42)


def training(parser: argparse.ArgumentParser, *, fork: bool) -> None:
    parser.add_argument("--student", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1e-6 if fork else 1e-5)
    parser.add_argument("--batch-size", type=int, default=16 if fork else 64)
    parser.add_argument("--micro-batch", type=int, default=2 if fork else 8)
    parser.add_argument("--epochs", type=int, default=2 if fork else 1)
    parser.add_argument("--max-steps", type=int, default=64 if fork else 0)
    parser.add_argument("--eval-every", type=int, default=32 if fork else 64)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--dev-samples", type=int, default=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bt = commands.add_parser("build-bt-sources")
    train = commands.add_parser("train-rslora")
    for cmd in (bt, train):
        common(cmd)
        cmd.add_argument(
            "--mono", type=Path, default=Path("data/mix_v3/backtrans_mono_source.parquet")
        )
        cmd.add_argument("--data", type=Path, default=Path("data/mix_v5/stage2_sft.parquet"))
        cmd.add_argument(
            "--disentangle-nhe-ortho",
            action="store_true",
            help=(
                "Tag ack/sep/traditional nhe rows with explicit orthography so "
                "default (nhe) stays pure authentic INALI."
            ),
        )
    bt.add_argument("--champion", required=True)
    bt.add_argument("--per-var", type=int, default=1500)
    bt.add_argument("--batch-size", type=int, default=32)
    bt.add_argument("--qe-weights", help="QE v1.5 directory or Hub repo, mean logit >= 0.8")
    training(train, fork=False)
    args = parser.parse_args()
    if args.command == "build-bt-sources":
        build(args)
    else:
        train_sft(args)


if __name__ == "__main__":
    main()
