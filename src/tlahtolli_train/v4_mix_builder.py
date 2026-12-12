"""Build v4 training data locally from the two GPU scoring streams.

Run extract-extra, then stage-extra to create a separate --harvest-dir for
both v4_corpus_audit_and_align commands. Pass the resulting audited shards
and accepted.jsonl alongside the original scoring outputs to assemble.
For VariantID tagging of accepted.jsonl use --text-col tgt.

The native scorer emits qe_bi (a ranking logit), cosine and audit_status.
Thresholds apply directly to qe_score or, when absent, raw qe_bi. No
probability calibration is inferred. The v3 SFT file supplies the schema
and RL exclusion set. Unscored rows are never replayed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import polars as pl

from tlahtolli_train import mix
from tlahtolli_train import v4_pdf_extract as pdf
from tlahtolli_train.leakguard_v4 import LeakGuardV4
from tlahtolli_train.orthography import dedup_key, detect_orthography
from tlahtolli_train.v4_corpus_audit_and_align import read_jsonl, write_jsonl
from tlahtolli_train.v4_pdf_extract import BENCH, CONTRAST, OUT, ROOT, Row, file_hash

if TYPE_CHECKING:
    from collections.abc import Iterator

RAW = ROOT / "data/raw_books"
BOOKS = (
    "inpi_ixhuatlan_huasteca_nhe.pdf",
    "inpi_cuentos_abuelitos_cuetzalan_azz.pdf",
    "inali_florencia_huasteca_nhe.pdf",
)
EXTRA_BOOKS = "tier_s_fresh_docs.jsonl"
EXTRA_PAIRS = "wilbert_crispin_human.parquet"
PARALLEL = "v21_secular_parallel.parquet"
DOCS = "bilingual_docs_raw.jsonl"
SFT = "stage2_sft_v4.parquet"
RL = "stage3_rl_prompts_v4.parquet"
MANIFEST = "mix_v4_manifest.json"
BASE = BENCH.with_name("stage2_sft.parquet")

SFT_SCHEMA = pl.Schema(
    {
        "messages": pl.List(pl.Struct({"role": pl.String, "content": pl.String})),
        "task": pl.String,
        "variant": pl.String,
        "words": pl.Int64,
    }
)
RL_SCHEMA = pl.Schema(
    dict.fromkeys(
        ("prompt", "reference", "direction", "src_lang", "tgt_lang", "variant", "orthography"),
        pl.String,
    )
)
PAIR_SCHEMA = pl.Schema(
    {
        **dict.fromkeys(
            (
                "record_id",
                "doc_group",
                "tier",
                "src_lang",
                "tgt_lang",
                "src_text",
                "tgt_text",
                "variant",
                "orthography",
                "domain",
                "source",
                "attribution",
                "license",
            ),
            pl.String,
        ),
        "is_synthetic": pl.Boolean,
        "human_verified": pl.Boolean,
        "origin": pl.String,
    }
)


def load_guard(benchmarks: Path, contrasts_key: Path) -> LeakGuardV4:
    # LeakGuard itself silently accepts missing files. Require both full exclusion sets.
    pdf.excluded(benchmarks, contrasts_key)
    return LeakGuardV4.from_paths(benchmarks, contrasts_key)


def human_columns(path: Path) -> Iterator[tuple[str, str]]:
    """Locate the real header after any title lines. Never fall back to nearby cells."""
    nah, es = "Nahuatlahtolli", "Coyotlahtolli"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        for row in reader:
            header = [s.strip() for s in row]
            if nah in header and es in header:
                if header.count(nah) != 1 or header.count(es) != 1:
                    raise ValueError("Ambiguous human translation headers")
                i, j = header.index(nah), header.index(es)
                break
        else:
            raise ValueError(f"Missing {nah} or {es} header in {path}")
        for row in reader:
            if len(row) <= max(i, j):
                yield "", ""
                continue
            a, b = " ".join(row[i].split()), " ".join(row[j].split())
            if a == nah or b == es:
                continue
            yield a, b


def extract_crispin(path: Path, guard: LeakGuardV4) -> tuple[pl.DataFrame, Counter[str]]:
    rows: list[Row] = []
    counts: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for nah, es in human_columns(path):
        short, long = sorted((len(nah), len(es)))
        if not short:
            counts["empty"] += 1
        elif short < 12:
            counts["tiny"] += 1
        elif long > 3.5 * short:
            counts["length_ratio"] += 1
        elif guard.is_pair_leaked(es, nah)[0]:
            counts["leaked"] += 1
        else:
            key = dedup_key(nah), dedup_key(es)
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            source = "wilbert_crispin_human"
            record_id = hashlib.sha256("\0".join((source, *key)).encode()).hexdigest()[:20]
            rows.append(
                {
                    "record_id": record_id,
                    "doc_group": source,
                    "tier": "parallel_gold",
                    "src_lang": "es",
                    "tgt_lang": "nah",
                    "src_text": es,
                    "tgt_text": nah,
                    "variant": "nhe",
                    "orthography": detect_orthography(nah).orthography.value,
                    "domain": "literary",
                    "source": source,
                    "attribution": "Crispín Martínez Rosas, Nahuatl Tequitl (research only).",
                    "license": "NOASSERTION",
                    "is_synthetic": False,
                    # Human authorship does not establish an independent verification pass.
                    "human_verified": False,
                    "origin": path.name,
                }
            )
    counts["kept"] = len(rows)
    return pl.DataFrame(rows, schema=PAIR_SCHEMA), counts


def extract_books(
    directory: Path, profile: dict[str, float], guard: LeakGuardV4
) -> tuple[list[Row], int]:
    docs: list[Row] = []
    leaks = 0
    # extract_pdf derives doc_id from a recognized parent. Use a temporary
    # directory alias so we can reuse the full layout logic without global mutations.
    with TemporaryDirectory() as tmp:
        alias = Path(tmp) / pdf.DIRECTORIES[0]
        alias.symlink_to(directory.resolve(strict=True), target_is_directory=True)
        for name in BOOKS:
            doc = pdf.extract_pdf(alias / name)
            if doc.get("error") or doc.get("empty"):
                raise ValueError(f"Cannot extract {name}: {doc.get('error', 'no text')}")
            doc["doc_id"] = f"tier_s_fresh/{name}"
            for lang in ("es", "nah"):
                sents, pages = lang + "_sents", lang + "_pages"
                kept: list[tuple[str, int]] = []
                for sentence, page in zip(doc[sents], doc[pages], strict=True):
                    if not pdf.plausible(sentence, lang, profile):
                        continue
                    if guard.is_leaked(sentence)[0]:
                        leaks += 1
                        continue
                    kept.append((sentence, page))
                if not kept:
                    raise ValueError(f"No usable {lang} sentences in {name}")
                doc[sents], doc[pages] = map(list, zip(*kept, strict=True))
            docs.append(doc)
    return docs, leaks


def write_summary(path: Path, summary: Row) -> None:
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def extract_extra(args: argparse.Namespace) -> Row:
    out: Path = args.output_dir
    guard = load_guard(args.benchmarks, args.contrasts_key)
    if pl.read_parquet_schema(args.profile_parquet) != PAIR_SCHEMA:
        raise ValueError("Unexpected v2.1 parallel schema")
    docs, leaks = extract_books(args.pdf_dir, pdf.fit_profiles(args.profile_parquet), guard)
    pairs, counts = extract_crispin(args.csv, guard)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write_jsonl(stage / EXTRA_BOOKS, docs)
        pairs.write_parquet(stage / EXTRA_PAIRS)
        for name in (EXTRA_BOOKS, EXTRA_PAIRS):
            (stage / name).replace(out / name)
    return {
        "books": {
            d["doc_id"]: {lang: len(d[lang + "_sents"]) for lang in ("es", "nah")} for d in docs
        },
        "excluded_sentences": leaks,
        "crispin": dict(counts),
    }


def stage_extra(args: argparse.Namespace) -> Row:
    """Package extras for the hash-checked, fixed-name scorer without changing Track #2."""
    root: Path = args.harvest_dir
    out: Path = args.output_dir
    if out.resolve() == root.resolve():
        raise ValueError("Use a separate scoring directory")
    original = json.loads((root / "harvest_summary.json").read_text())
    meta = json.loads((root / "v21_keys.meta.json").read_text())
    if (
        original["benchmark_sha256"] != file_hash(args.benchmarks)
        or original["contrast_sha256"] != file_hash(args.contrasts_key)
        or original["v21_keys_sha256"] != meta["sha256"]
        or meta["sha256"] != file_hash(root / "v21_keys.parquet")
    ):
        raise ValueError("Harvest exclusion files changed")
    if pl.read_parquet_schema(root / EXTRA_PAIRS) != PAIR_SCHEMA:
        raise ValueError("Invalid extra pairs schema")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for src, dst in (
            (EXTRA_PAIRS, PARALLEL),
            (EXTRA_BOOKS, DOCS),
            ("v21_keys.parquet", "v21_keys.parquet"),
            ("v21_keys.meta.json", "v21_keys.meta.json"),
        ):
            shutil.copyfile(root / src, stage / dst)
        if args.only_new:
            skip_existing(root, stage, original)
        summary = {
            k: original[k] for k in ("benchmark_sha256", "contrast_sha256", "v21_keys_sha256")
        }
        summary["parallel"] = {
            "rows": pl.read_parquet(stage / PARALLEL).height,
            "sha256": file_hash(stage / PARALLEL),
        }
        summary["books"] = {
            "kept": len(read_jsonl(stage / DOCS)),
            "sha256": file_hash(stage / DOCS),
        }
        for path in stage.iterdir():
            path.replace(out / path.name)
        write_summary(stage / "harvest_summary.json", summary)
        (stage / "harvest_summary.json").replace(out / "harvest_summary.json")
    return summary


def skip_existing(root: Path, stage: Path, original: Row) -> None:
    """Skip already scheduled work, retaining distinct translations of a shared sentence."""
    if (
        file_hash(root / PARALLEL) != original["parallel"]["sha256"]
        or file_hash(root / DOCS) != original["books"]["sha256"]
    ):
        raise ValueError("Track #2 inputs changed")
    docs = read_jsonl(stage / DOCS)
    for other in read_jsonl(root / DOCS):
        docs = [d for d in docs if any(d[k] != other[k] for k in ("es_sents", "nah_sents"))]
    write_jsonl(stage / DOCS, docs)
    pairs = pl.read_parquet(stage / PARALLEL)
    existing = pl.read_parquet(
        root / PARALLEL, columns=["src_lang", "tgt_lang", "src_text", "tgt_text"]
    )
    known = {
        (dedup_key(nah), dedup_key(es))
        for r in existing.iter_rows(named=True)
        for nah, es, lang in [mix._extract_sides(r)]
        if lang == "es"
    }
    keep = [
        (dedup_key(nah), dedup_key(es)) not in known
        for es, nah in pairs.select("src_text", "tgt_text").iter_rows()
    ]
    pairs.filter(pl.Series(keep, dtype=pl.Boolean)).write_parquet(stage / PARALLEL)


@dataclass(frozen=True)
class Thresholds:
    gold_qe: float = 0.72
    gold_emb: float = 0.55
    borderline_qe: float = 0.65
    borderline_emb: float = 0.55
    noisy_qe: float = 0.55
    noisy_emb: float = 0.40
    book_qe: float = 0.80
    book_emb: float = 0.62


def number(value: object) -> float:
    if isinstance(value, (float, int, str)) and not isinstance(value, bool):
        try:
            return float(value)
        except ValueError:
            pass
    return math.nan


def promote_variant(row: Row) -> Row:
    """Resolve unknowns before checking whether a borderline pair is living."""
    variant = str(row.get("variant") or "").strip() or "unknown"
    pred = str(row.get("pred_variant") or "").strip()
    conf = number(row.get("pred_variant_conf"))
    if variant == "unknown" and re.fullmatch("[a-z]{3}", pred) and 0.85 <= conf <= 1:
        return {**row, "variant": pred, "variant_source": "variant_id_4b"}
    return {**row, "variant": variant}


def living(variant: str) -> bool:
    return variant != "nci" and (
        variant in mix.LIVING_CORE_VARIANTS
        or variant in mix.TAIL_VARIANTS_FOR_STAGE2
        or variant in mix.VARIANT_NAMES_ES
        or variant in {"nln", "nhq", "nhv", "azd"}
    )


def reject_reason(row: Row, bucket: str, book: bool, limits: Thresholds) -> str:
    provenance = " ".join(str(row.get(k) or "") for k in ("source", "origin", "doc_id"))
    flags = ("synthetic", "is_synthetic", "is_synthetic_nah", "synthetic_nah")
    if any(row.get(k) for k in flags) or re.search(
        r"synthetic|back[_-]?trans|claude|(?:^|[^a-z])llm(?:[^a-z]|$)", provenance, re.I
    ):
        return "synthetic"
    if book and (bucket != "accepted" or row.get("accepted") is False):
        return "unaccepted"
    if not book and bucket == "noisy_drop":
        return "noisy_drop"
    qe = number(row.get("qe_score", row.get("qe_bi")))
    emb = number(row.get("emb_cos", row.get("cosine")))
    if not math.isfinite(qe) or not math.isfinite(emb):
        return "invalid_score"
    if book:
        return "" if qe >= limits.book_qe and emb >= limits.book_emb else "book_threshold"
    if qe < limits.noisy_qe or emb < limits.noisy_emb:
        return "noisy_drop"
    if bucket == "clean_gold":
        return "" if qe >= limits.gold_qe and emb >= limits.gold_emb else "gold_threshold"
    if bucket == "borderline":
        if not living(row["variant"]):
            return "not_living"
        if qe >= limits.borderline_qe and emb >= limits.borderline_emb:
            return ""
        return "borderline_threshold"
    return "unknown_bucket"


def stream_inputs(audits: list[Path], books: list[Path]) -> Iterator[tuple[Row, bool]]:
    for path in audits:
        frame = pl.read_parquet(path)
        for names in (
            ("audit_bucket", "audit_status"),
            ("qe_score", "qe_bi"),
            ("emb_cos", "cosine"),
        ):
            if not any(k in frame for k in names):
                raise ValueError(f"{path} missing {names}")
        # Preserve decimal boundaries such as Float32(0.65) when comparing
        # against Python floats. Widening it directly gives 0.649999976...
        frame = frame.with_columns(
            pl.col(k).cast(pl.String).cast(pl.Float64)
            for k in ("qe_score", "qe_bi", "emb_cos", "cosine", "pred_variant_conf")
            if frame.schema.get(k) == pl.Float32
        )
        for row in frame.iter_rows(named=True):
            yield row, False
    for path in books:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line), True


def canonical_pair(row: Row, book: bool, bucket: str) -> Row:
    """Normalize both the native audit/align schemas and score-enriched exports."""
    src = row.get("src_text", row.get("src"))
    tgt = row.get("tgt_text", row.get("tgt"))
    sl, tl = row.get("src_lang", "es"), row.get("tgt_lang", "nah")
    if not src and not tgt:
        src, tgt = row.get("es_text", row.get("es")), row.get("nah_text", row.get("nah"))
        sl, tl = "es", "nah"
    if not isinstance(src, str) or not isinstance(tgt, str):
        return {}
    nah, other, lang = (src, tgt, tl) if sl == "nah" else (tgt, src, sl)
    if "nah" not in (sl, tl) or lang not in (("es",) if book else ("es", "en", "fr", "la")):
        return {}
    nah, other = " ".join(nah.split()), " ".join(other.split())
    if not nah or not other:
        return {}
    source = str(row.get("source") or row.get("doc_id") or ("books" if book else "audit"))
    return {
        "nah_text": nah,
        "other_text": other,
        "other_lang": lang,
        "variant": row["variant"],
        "orthography": row.get("orthography") or detect_orthography(nah).orthography.value,
        "source": source,
        "bucket": bucket,
        "variant_source": row.get("variant_source") or "input",
        "tier": "parallel_silver" if bucket == "borderline" else "parallel_gold",
        "nah_w": mix.word_count(nah),
        "true_rel": mix.is_true_religious(row.get("domain"), source, nah + " " + other),
    }


def select_pairs(
    args: argparse.Namespace, limits: Thresholds, guard: LeakGuardV4, manifest: Row
) -> list[Row]:
    by_bucket: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    pairs: list[Row] = []
    scores: Counter[str] = Counter()
    for raw, book in stream_inputs(args.audit_parquets, args.aligned_jsonls):
        row = promote_variant(raw)
        bucket = str(
            row.get("status", "accepted")
            if book
            else row.get("audit_bucket", row.get("audit_status"))
        )
        by_bucket[bucket] += 1
        scores["qe_score" if "qe_score" in row else "qe_bi"] += 1
        reason = reject_reason(row, bucket, book, limits)
        if reason:
            rejected[reason] += 1
            continue
        rec = canonical_pair(row, book, bucket)
        if not rec:
            rejected["invalid_pair"] += 1
            continue
        nah, other = rec["nah_text"], rec["other_text"]
        key = dedup_key(nah), dedup_key(other)
        if not all(key) or key[0] == key[1]:
            rejected["invalid_pair"] += 1
            continue
        if key in seen:
            rejected["duplicate"] += 1
            continue
        if guard.is_pair_leaked(nah, other)[0] or any(
            guard.is_leaked(s)[0] for s in (row.get("components") or []) if s not in (nah, other)
        ):
            rejected["leaked"] += 1
            continue
        seen.add(key)
        pairs.append(rec)
    manifest.update(
        input_pairs=by_bucket.total(),
        input_by_bucket=by_bucket,
        score_fields=scores,
        rejected=rejected,
        kept_pairs=len(pairs),
    )
    return pairs


def base_mt_keys(path: Path) -> set[tuple[str, str]]:
    """Block v3 MT examples in either direction from the fresh RL pool."""
    frame = pl.read_parquet(path, columns=["messages", "task"])
    keys: set[tuple[str, str]] = set()
    # v3 repeats each pair in both directions and oversamples living variants.
    key = cache(dedup_key)
    for messages, task in frame.iter_rows():
        if task.startswith("mt_") or task == "tail_variant_mt":
            user, assistant = messages
            src = user["content"].partition("\n")[2]
            tgt = assistant["content"]
            keys.add((key(src), key(tgt)))
    return keys


def make_sft(pairs: list[Row], cfg: mix.MixConfig) -> list[Row]:
    rng = random.Random(cfg.seed + 101)
    rows: list[Row] = []
    for rec in pairs:
        grade = "silver" if rec["tier"] == "parallel_silver" else "gold"
        for direction in ("to_nah", "from_nah"):
            user, answer = mix._make_mt_prompt(rec, direction, rng, cfg.stage2_tag_dropout)
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": answer},
                    ],
                    "task": f"mt_{grade}_{direction}",
                    "variant": rec["variant"],
                    "words": mix.word_count(user) + mix.word_count(answer),
                }
            )
    rng.shuffle(rows)
    return rows


def make_rl(pairs: list[Row], cfg: mix.MixConfig, base: Path, min_words: int) -> list[Row]:
    # Follow v3's held-in RL policy, variant balancing and 65:35 direction mix.
    # Length is a deterministic difficulty proxy. Keep the v3 upper bound.
    candidates = [
        rec
        for rec in pairs
        if living(rec["variant"])
        and min_words <= rec["nah_w"] <= 55
        and mix.word_count(rec["other_text"]) >= 5
    ]
    if not candidates or not cfg.stage3_rl_pairs:
        return []
    old = base_mt_keys(base)
    pool: list[Row] = []
    for rec in candidates:
        nah, other = dedup_key(rec["nah_text"]), dedup_key(rec["other_text"])
        if (nah, other) not in old and (other, nah) not in old:
            pool.append(rec)
    return mix.build_stage3_rl_prompts(pool, cfg)


def output_sides(frame: pl.DataFrame) -> Iterator[tuple[str, str]]:
    for row in frame.iter_rows(named=True):
        if "messages" in row:
            user, assistant = row["messages"]
            prompt, answer = user["content"], assistant["content"]
        else:
            prompt, answer = row["prompt"], row["reference"]
        yield prompt.partition("\n")[2], answer


def verify_outputs(sft: pl.DataFrame, rl: pl.DataFrame, guard: LeakGuardV4) -> None:
    """Recheck the serialized source (without template) and answer for every emitted row."""
    checked: set[str] = set()
    for frame in (sft, rl):
        for sides in output_sides(frame):
            for text in sides:
                if text not in checked:
                    if not text or guard.is_leaked(text)[0]:
                        raise ValueError("Empty text or LeakGuardV4 collision in final output")
                    checked.add(text)


def assemble(args: argparse.Namespace) -> Row:
    if pl.read_parquet_schema(args.base_sft_parquet) != SFT_SCHEMA:
        raise ValueError("Incompatible base SFT schema")
    limits = Thresholds(**{k: getattr(args, k) for k in asdict(Thresholds())})
    if not all(math.isfinite(v) for v in asdict(limits).values()):
        raise ValueError("Thresholds must be finite")
    if not 5 <= args.rl_min_words <= 55 or args.rl_max_pairs < 0:
        raise ValueError("RL requires 5..55 minimum words and a nonnegative prompt budget")
    guard = load_guard(args.benchmarks, args.contrasts_key)
    cfg = mix.MixConfig(seed=args.seed, stage3_rl_pairs=args.rl_max_pairs)
    manifest: Row = {
        "thresholds": asdict(limits),
        "seed": args.seed,
        "rl_min_words": args.rl_min_words,
        "rl_max_pairs": args.rl_max_pairs,
        "benchmark_sha256": file_hash(args.benchmarks),
        "contrast_sha256": file_hash(args.contrasts_key),
    }
    pairs = select_pairs(args, limits, guard, manifest)
    sft = pl.DataFrame(make_sft(pairs, cfg), schema=SFT_SCHEMA)
    rl = pl.DataFrame(
        make_rl(pairs, cfg, args.base_sft_parquet, args.rl_min_words), schema=RL_SCHEMA
    )
    # Keep per-example promotion provenance out of the fixed trainer schemas.
    promoted = {
        (r["nah_text"], r["other_text"]) for r in pairs if r["variant_source"] == "variant_id_4b"
    }

    def promoted_indices(frame: pl.DataFrame) -> list[int]:
        return [
            i
            for i, (a, b) in enumerate(output_sides(frame))
            if (a, b) in promoted or (b, a) in promoted
        ]

    manifest.update(
        by_source=Counter(r["source"] for r in pairs),
        by_bucket=Counter(r["bucket"] for r in pairs),
        by_variant=Counter(r["variant"] for r in pairs),
        by_variant_source=Counter(r["variant_source"] for r in pairs),
        variant_id_4b_promotions=len(promoted),
        promotions={
            "variant_source": "variant_id_4b",
            "sft_indices": promoted_indices(sft),
            "rl_indices": promoted_indices(rl),
        },
        sft_rows=sft.height,
        rl_rows=rl.height,
        by_task=Counter(sft["task"]),
        by_direction={"to_nah": len(pairs), "from_nah": len(pairs)},
        by_language_pair=Counter(
            direction
            for r in pairs
            for direction in (f"{r['other_lang']}->nah", f"nah->{r['other_lang']}")
        ),
        rl_by_direction=Counter(rl["direction"]),
        rl_by_variant=Counter(rl["variant"]),
    )
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        sft.write_parquet(stage / SFT)
        rl.write_parquet(stage / RL)
        verify_outputs(pl.read_parquet(stage / SFT), pl.read_parquet(stage / RL), guard)
        manifest.update(leaks=0, sha256={name: file_hash(stage / name) for name in (SFT, RL)})
        write_summary(stage / MANIFEST, manifest)
        for name in (SFT, RL, MANIFEST):
            (stage / name).replace(out / name)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract-extra", help="Extract Tier-S PDFs and human CSV pairs")
    stage = commands.add_parser("stage-extra", help="Create an isolated GPU scoring harvest")
    build = commands.add_parser(
        "assemble", help="Filter and render audited pairs and accepted links"
    )
    for command, out in (
        (extract, OUT),
        (stage, OUT / "extra_scoring"),
        (build, ROOT / "data/mix_v4"),
    ):
        command.add_argument("--benchmarks", type=Path, default=BENCH)
        command.add_argument("--contrasts-key", type=Path, default=CONTRAST)
        command.add_argument("--output-dir", type=Path, default=out)
    extract.add_argument("--pdf-dir", type=Path, default=RAW / "tier_s_fresh")
    extract.add_argument("--csv", type=Path, default=RAW / "wilbert_crispin_sheet.csv")
    extract.add_argument("--profile-parquet", type=Path, default=OUT / PARALLEL)
    stage.add_argument("--harvest-dir", type=Path, default=OUT)
    stage.add_argument("--only-new", action="store_true", help="Skip pairs and books in Track #2")
    build.add_argument("--audit-parquets", type=Path, nargs="+", required=True)
    build.add_argument("--aligned-jsonls", type=Path, nargs="+", required=True)
    build.add_argument("--base-sft-parquet", type=Path, default=BASE)
    build.add_argument("--rl-min-words", type=int, default=12)
    build.add_argument("--rl-max-pairs", type=int, default=20000)
    build.add_argument("--seed", type=int, default=3407)
    for key, value in asdict(Thresholds()).items():
        build.add_argument(
            "--" + key.replace("_", "-"), type=float, default=value, help=f"default {value}"
        )
    args = parser.parse_args(argv)
    if args.command == "extract-extra":
        result = extract_extra(args)
    elif args.command == "stage-extra":
        result = stage_extra(args)
    else:
        result = assemble(args)
        result = {
            k: result[k]
            for k in ("kept_pairs", "sft_rows", "rl_rows", "variant_id_4b_promotions", "leaks")
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
