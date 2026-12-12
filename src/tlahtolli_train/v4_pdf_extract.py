"""Harvest v2.1 pairs and unaligned bilingual PDF sentences without any GPU dependencies.

Run from the repository root. Ship the whole output directory to GPU workers, including
the compact index of both sides of *all* v2.1 train rows, even excluded domains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl

from tlahtolli_train import orthography
from tlahtolli_train.orthography import dedup_key, normalize_text

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "tlahtolli/data"
OUT = ROOT / "data/v4_harvest"
BENCH = ROOT / "data/mix_v3/eval_benchmarks.json"
CONTRAST = ROOT / "reports/natural_contrasts/key.jsonl"
DIRECTORIES = (
    "v21_inpi_books",
    "v21_modern_pdfs",
    "v20_books",
    "v21_archive_books",
    "v21_archive_wave2",
    "v21_unam_iih_books",
)
TIERS = ("parallel_gold", "parallel_silver")
type Row = dict[str, Any]


def digest(text: str) -> bytes:
    return hashlib.blake2b(dedup_key(text).encode(), digest_size=16).digest()


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quarantine(data: Path) -> list[Row]:
    paths = sorted((data / "interim_quarantine").glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(data / "interim_quarantine")
    return [
        {**json.loads(line), "origin": p.name}
        for p in paths
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _digests(texts: list[str]) -> list[bytes]:
    return [digest(t) for t in texts]


def existing_index(train: Path, extra: list[Row], out: Path, workers: int) -> int:
    """Cache only fingerprints. Include nonparallel train text and all quarantine text."""
    path = out / "v21_keys.parquet"
    info = out / "v21_keys.meta.json"
    signature = [
        file_hash(train),
        file_hash(Path(orthography.__file__)),
        hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest(),
        "b2-128-v1",
    ]
    if path.is_file() and info.is_file():
        meta = json.loads(info.read_text())
        if meta["signature"] == signature and file_hash(path) == meta["sha256"]:
            return int(meta["count"])
    keys: set[bytes] = set()
    with ProcessPoolExecutor(workers) as pool:
        for col in ("src_text", "tgt_text"):
            series = pl.read_parquet(train, columns=[col])[col].drop_nulls().unique()
            print(f"Indexing {len(series):,} distinct {col} strings", flush=True)
            for start in range(0, len(series), 50000):
                batch = series.slice(start, 50000)
                chunks = [batch.slice(i, 500).to_list() for i in range(0, len(batch), 500)]
                for part in pool.map(_digests, chunks):
                    keys.update(part)
    keys.update(digest(r[c]) for r in extra for c in ("src_text", "tgt_text") if r[c])
    tmp = path.with_suffix(".tmp")
    pl.DataFrame({"key": sorted(keys)}, schema={"key": pl.Binary}).write_parquet(tmp)
    tmp.replace(path)
    info.write_text(
        json.dumps({"signature": signature, "sha256": file_hash(path), "count": len(keys)})
    )
    return len(keys)


def excluded(bench: Path, contrast: Path) -> tuple[set[bytes], set[bytes]]:
    """Read only both-side exclusion fingerprints. Fail closed on absent/empty inputs."""
    splits: dict[str, list[Row]] = json.loads(bench.read_text(encoding="utf-8"))
    if not all(any(f"_{split}_" in k and splits[k] for k in splits) for split in ("dev", "test")):
        raise ValueError("Expected nonempty dev and test splits")
    texts = {row[c] for rows in splits.values() for row in rows for c in ("src", "tgt")}
    contrasts = {
        row[field][c]
        for line in contrast.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
        for field in ("reference", "same_es_row", "changed_es_row")
        for c in ("es_text", "nah_text")
    }
    if not contrasts:
        raise ValueError("Empty contrast exclusion list")
    return set(_digests(sorted(texts))), set(_digests(sorted(contrasts)))


def harvest_pairs(
    train: Path,
    extra: list[Row],
    out: Path,
    blocked: tuple[set[bytes], set[bytes]],
    pool: ProcessPoolExecutor,
) -> Row:
    cols = (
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
        "is_synthetic",
        "human_verified",
    )
    df = (
        pl.scan_parquet(train)
        .filter(pl.col("tier").is_in(TIERS) & (pl.col("domain") != "religious").fill_null(True))
        .select(cols)
        .collect()
    )
    tmp = [
        {**{c: r.get(c) for c in cols}, "origin": r["origin"]}
        for r in extra
        if r["tier"] in TIERS and r["domain"] != "religious"
    ]
    frame = df.with_columns(pl.lit("train").alias("origin"))
    if tmp:
        frame = pl.concat([frame, pl.DataFrame(tmp, schema=frame.schema)])
    texts = [t for c in ("src_text", "tgt_text") for t in frame[c]]
    if not all(t and t.strip() for t in texts):
        raise ValueError("Empty side in parallel corpus")
    chunks = (texts[i : i + 500] for i in range(0, len(texts), 500))
    keys = [k for batch in pool.map(_digests, chunks) for k in batch]
    n = len(frame)
    counts: Counter[str] = Counter()
    keep: list[bool] = []
    for a, b in zip(keys[:n], keys[n:], strict=True):
        reason = (
            "benchmark"
            if a in blocked[0] or b in blocked[0]
            else "contrast"
            if a in blocked[1] or b in blocked[1]
            else "keep"
        )
        counts[reason] += 1
        keep.append(reason == "keep")
    result = frame.filter(pl.Series(keep))
    path = out / "v21_secular_parallel.parquet"
    result.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return {
        "train_input": len(df),
        "quarantine_records": len(extra),
        "quarantine_parallel": len(tmp),
        "excluded_benchmark": counts["benchmark"],
        "excluded_contrast": counts["contrast"],
        "rows": len(result),
        "by_origin": dict(Counter(result["origin"].to_list())),
        "by_tier": dict(Counter(result["tier"].to_list())),
        "directions": dict(
            Counter(a + "->" + b for a, b in result.select("src_lang", "tgt_lang").iter_rows())
        ),
        "sha256": file_hash(path),
    }


def fold(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", s.casefold()) if not unicodedata.combining(c)
    )


def variant_hint(path: str) -> str:
    name = re.sub("[^a-z0-9]+", " ", fold(path))
    code = re.search(r"\b(nhe|azz|nlv|nhn|ncl|nhm|nci|ppl|ngu|nhg|nhw|nhi)\b", name)
    if code:
        return code[1]
    for pattern, variant in (
        ("huasteca", "nhe"),
        ("cuetzalan", "azz"),
        ("zongolica", "nlv"),
        ("milpa alta|xochimilco|porfirio zapata", "nhn"),
        ("michoacan", "ncl"),
        ("morelos", "nhm"),
        ("pipil", "ppl"),
        ("nahuatl guerrero", "ngu"),
        ("classical|clasico|unam|cantares mexicanos|florentine", "nci"),
    ):
        if re.search(pattern, name):
            return variant
    return "unknown"


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


ES = _words("""el la los las un una unos unas de del que y en por con al se para es esta
son ha hay su sus era le les entre pero como mas cuando habian habia donde
si entonces porque yo ella muy ya ese desde este tambien sin fue ni esa eso
todos lo me no sobre asi a ser todo estaba hasta estaban estos tiene dijo
dos despues cada otro mi quien hizo nos tu aquel pues cuales tenia o tanto
manera tiempo hacia otra solo nuestro puede""")
NAH = _words("""auh ihuan huan iuan uan wan uhuan ipan inin inon intla ca quenin yehuatl
niman nimantzin tehuan yehuan tehuantin ihcuac ikuak ijkuak itech itechpa
amo quito quihua quitohua quitoa quitoque ika ica tla tlacatl tlakatl cenca
huel uel wel axan ce zan san tlen tlein inique quimocuep quimati nochi tein
nejin nehin timo tlenoh ihcon ihquin oncan ompa ic nican nikan nika quema
huallauh hualla tlalli tlatolli occeppa cohuatl ma ayamo cemanahuac timochi
mochintin altepetl macehualtin tech kampa kemej kipia ijkon ijki kenik
ijkino nochin kuali qualli motenehua itzpan onca icpac quichihua itoca axka
tleno kenin nik nekij nech nemi pal ne muchi tutun sekin maseual kali
kalmej tehua itztoya panpa yehua iuhqui""")
FOREIGN = _words("""the and of was for that he is his on as be from an with are were it not
this which by who they have or but had their there she will would out has
what all when where can its at we your you our these to into also them
english than did her been et est qui sunt sed ut quod cum enim hoc atque
autem non quam ad les des dans""")
MARK = re.compile(
    r"tl|tz|hu[aiueo]|[aiueo]uh|chih|[aeio]lli$|[aeio]qui$|"
    r"(?:queh|keh|meh|tzin|tli|tika|tiuh|kayot|chiua|chiuaj|poua|tok|tiaj|tij|kej|katl|mej)$|"
    r"^(?:nech|mits|mitz|quim|quin|oqui|quilh|timo|nimo|nimit|nik|tik|kin|kix|kij|kimo|kiu|kita)"
)
BAD = re.compile(
    r"©|https?[:/]|www\.|\.mx/|isbn|instituto nacional de los pueblos|"
    r"universidad nacional aut[oó]noma|investigaciones hist[oó]ricas|derechos reservados|"
    r"publicado en l[ií]nea|disponible en:|impreso en m[eé]xico|primera edici[oó]n|"
    r"prohibida (?:la|su) reproducci[oó]n|\.{3,}\s*\d|…+\s*\d|\b(?:vol|pp|p[aá]g|tomo)\.\s*\d|"
    r"\b(?:figura|cuadro|l[aá]mina|cap[ií]tulo)\s+\d|@|\ufffd",
    re.I,
)
BIB = re.compile(
    r"^(?:bibliografia|referencias(?: bibliograficas)?|fuentes consultadas|"
    r"obras citadas|bibliography|references|literatura citada)\s*[:.]?$"
)
NUMBER = re.compile(r"^[-.·\s–—]*(?:\d{1,5}|[ivxlcdm]{1,8})[-.·\s–—]*$", re.I)


def language(text: str) -> str:
    """Abstain on mixed prose, short captions, OCR noise and unsupported languages."""
    if not 18 <= len(text) <= 650 or BAD.search(text) or text.isupper():
        return ""
    if re.search(
        r"[|~*^£±\\{}<>#=_&]|[a-z][A-Z][a-z]|[a-zA-Z]\d|\d[a-zA-Z]|[,;:\-]$|"
        r"\b(?:recolecci[oó]n|edici[oó]n|versi[oó]n biling[uü]e|editorial)\b|"
        r"\(\d{4}[a-z]?\)|\[\d+[rv]?\]",
        text,
    ):
        return ""
    words = re.findall("[a-z]+", fold(text))
    n = len(words)
    if n < 4 or sum(map(len, words)) < len(text) * 0.65 or max(map(len, words)) > 43:
        return ""
    if sum(w in FOREIGN for w in words) >= max(2, 0.11 * n):
        return ""
    es = sum(w in ES for w in words)
    marks = sum(bool(MARK.search(w)) for w in words)
    hits = sum(w in NAH or bool(MARK.search(w)) for w in words)
    # "in" is common in Classical Nahuatl but not sufficient evidence on its own.
    if (
        es <= 0.14 * n
        and hits >= max(2, 0.21 * n)
        and (marks >= 2 or (marks and hits >= 3) or len(set(words) & NAH) >= 3)
    ):
        return "nah"
    if es >= max(2, 0.22 * n) and hits <= max(1, 0.12 * n) and len(set(words) & ES) >= 2:
        return "es"
    return ""


def trigrams(text: str) -> list[str]:
    return [
        w[i : i + 3]
        for token in re.findall("[a-z]+", fold(text))
        for w in [" " + token + " "]
        for i in range(len(token))
    ]


def fit_profiles(path: Path) -> dict[str, float]:
    """Train a character likelihood-ratio check on filtered ES/NAH pairs only."""
    counts: dict[str, Counter[str]] = {"es": Counter(), "nah": Counter()}
    df = pl.read_parquet(path).filter((pl.col("src_lang") == "es") | (pl.col("tgt_lang") == "es"))
    for lang, a, b in (
        df.select("src_lang", "src_text", "tgt_text")
        .sample(n=min(20000, len(df)), seed=42)
        .iter_rows()
    ):
        counts[lang].update(trigrams(a))
        counts["es" if lang == "nah" else "nah"].update(trigrams(b))
    es, nah = counts["es"], counts["nah"]
    scale = (es.total() + 1) / (nah.total() + 1)
    return {
        k: math.log(scale * (nah[k] + 2) / (es[k] + 2))
        for k in es.keys() | nah.keys()
        if es[k] + nah[k] >= 4
    }


def plausible(text: str, lang: str, profile: dict[str, float]) -> bool:
    grams = trigrams(text)
    if sum(g not in profile for g in grams) > max(1, 0.08 * len(grams)):
        return False
    score = sum(profile.get(g, 0.0) for g in grams) / max(1, len(grams))
    return score > 0.35 if lang == "nah" else score < -0.35


def columns(lines: list[str]) -> list[list[str]]:
    """Find a sustained whitespace gutter. Split even if column baselines differ."""
    gaps: Counter[int] = Counter()
    for line in lines:
        for gap in re.finditer(r"(?<=\S) {3,}(?=\S)", line):
            if gap.start() >= 14 and len(line) - gap.end() >= 10:
                gaps.update(range(gap.start() + 1, gap.end()))
    if not gaps:
        return [lines]
    peak = max(gaps.values())
    if peak < max(3, 0.20 * sum(bool(s.strip()) for s in lines)):
        return [lines]
    best = sorted(k for k, v in gaps.items() if v == peak)
    cut = best[len(best) // 2]
    if sum(len(s) > cut and not s[cut - 1 : cut + 1].isspace() for s in lines) > 0.2 * len(lines):
        return [lines]
    left: list[str] = []
    right: list[str] = []
    for line in lines:
        a, b = line[:cut], line[cut:]
        # Drop capitals often protrude into the gutter. A row printed in only
        # one column must not terminate a wrapped sentence in the other.
        if len(a.strip()) == 1 and a.strip().isupper() and len(a) - len(a.lstrip()) >= cut - 6:
            a, b = "", line
        if a.strip() or not line.strip():
            left.append(a)
        if b.strip() or not line.strip():
            right.append(b)
    return [left, right]


def header(s: str) -> str:
    return re.sub(r"\d+", "#", " ".join(s.lower().split()))


def edge_lines(page: str) -> set[str]:
    lines = [s.strip() for s in page.splitlines() if s.strip()]
    return {header(s) for s in lines[:3] + lines[-3:] if len(s) < 105}


def sentences(lines: list[str], repeated: set[str]) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for raw in [*lines, ""]:
        s = raw.strip()
        if (
            NUMBER.fullmatch(s)
            or BAD.search(s)
            or header(s) in repeated
            or s.lower() in {"español", "náhuatl", "nahuatl", "castellano"}
            or (len(s) > 3 and s.isupper() and not s.endswith((".", "?", "!")))
        ):
            s = ""
        if not s or (buf and s.startswith(("—", "¿", "¡"))):
            if buf:
                chunks.append(buf)
                buf = ""
            if not s:
                continue
        s = re.sub(r"^([A-ZÁÉÍÓÚÑ]) {2,}(?=[a-záéíóúñ])", r"\1", s)
        s = re.sub(r"(?<!\w)(?:[^\W\d_] ){2,}[^\W\d_](?!\w)", lambda m: m[0].replace(" ", ""), s)
        if buf.endswith(("-", "‐", "\xad")) and s[0].islower():
            buf = buf[:-1] + s
        else:
            buf = (buf + " " + s).strip()
    result: list[str] = []
    for paragraph in chunks:
        chunk = normalize_text(paragraph.replace("\xad", ""))
        chunk = re.sub(r"(?<=[.!?])\d{1,3}(?=\s|$)", "", chunk)
        chunk = re.sub(r"^\d{1,3}\s+(?=[A-Z])", "", chunk)
        chunk = re.sub(
            r"\b(Sr|Sra|Dr|Dra|Prof|Lic|Fr|San|etc|núm)\. ", lambda m: m[1] + "\x01 ", chunk
        )
        result.extend(
            phrase.replace("\x01", ".").strip()
            for phrase in re.split(r'(?<=[.!?…])\s+|(?<=[.!?][»”"])\s+', chunk)
        )
    return result


def extract_pdf(path: Path) -> Row:
    name = path.relative_to(
        next(p for p in path.parents if p.name in DIRECTORIES).parent
    ).as_posix()
    doc: Row = {
        "doc_id": name,
        "variant_hint": variant_hint(name),
        "es_sents": [],
        "nah_sents": [],
        "es_pages": [],
        "nah_pages": [],
    }
    try:
        raw = subprocess.run(
            ["pdftotext", "-q", "-layout", "-enc", "UTF-8", str(path), "-"],
            check=True,
            capture_output=True,
            timeout=180,
        ).stdout.decode("utf-8", "replace")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        doc["error"] = str(e)
        return doc
    pages = raw.rstrip("\f").split("\f")
    doc["pages"] = len(pages)
    if not raw.strip():
        doc["empty"] = True
        return doc
    counts = Counter(key for page in pages for key in edge_lines(page))
    repeated = {k for k, v in counts.items() if v >= max(3, len(pages) * 0.12)}
    for i, page in enumerate(pages, 1):
        lines = page.splitlines()
        content = [fold(s.strip()) for s in lines if s.strip()]
        if not content or (i == 1 and "unam_iih" in name and BAD.search(page)):
            continue
        if any(BIB.fullmatch(s) for s in content[:5]) and i >= 0.5 * len(pages):
            break
        if (
            any(
                s in {"indice", "contenido", "tabla de contenido", "contents", "sumario"}
                or BIB.fullmatch(s)
                for s in content[:4]
            )
            or len(re.findall(r"(?:\.{3,}|…+)\s*\d", page)) >= 3
            or len(re.findall(r"(?m)^\s*\(?[12]\d{3}\b", page)) >= 4
        ):
            continue
        for col in columns(lines):
            for s in sentences(col, repeated):
                lang = language(s)
                if lang:
                    doc[lang + "_sents"].append(s)
                    doc[lang + "_pages"].append(i)
    return doc


def harvest_books(data: Path, out: Path, banned: set[bytes], pool: ProcessPoolExecutor) -> Row:
    dirs = [data / "raw" / name for name in DIRECTORIES]
    for d in dirs:
        if not d.is_dir():
            raise FileNotFoundError(d)
    paths = sorted(
        p for d in dirs for p in d.rglob("*") if p.suffix.lower() == ".pdf" and p.is_file()
    )
    path = out / "bilingual_docs_raw.jsonl"
    profile = fit_profiles(out / "v21_secular_parallel.parquet")
    stats: list[Row] = []
    kept, es, nah, dropped = 0, 0, 0, 0
    with path.with_suffix(".tmp").open("w", encoding="utf-8") as f:
        for doc in pool.map(extract_pdf, paths):
            for lang in ("es", "nah"):
                sents, pages = lang + "_sents", lang + "_pages"
                candidates = [
                    (s, p)
                    for s, p in zip(doc[sents], doc[pages], strict=True)
                    if plausible(s, lang, profile)
                ]
                good = [(s, p) for s, p in candidates if digest(s) not in banned]
                dropped += len(candidates) - len(good)
                doc[sents] = [s for s, _ in good]
                doc[pages] = [p for _, p in good]
            ne, nn = len(doc["es_sents"]), len(doc["nah_sents"])
            status = (
                "error"
                if doc.get("error")
                else "no_text"
                if doc.get("empty")
                else "kept"
                if min(ne, nn) >= 15
                else "below_minimum"
            )
            stats.append(
                {
                    "doc_id": doc["doc_id"],
                    "status": status,
                    "es": ne,
                    "nah": nn,
                    "variant_hint": doc["variant_hint"],
                    "error": doc.get("error"),
                }
            )
            if status == "kept":
                kept += 1
                es += ne
                nah += nn
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    path.with_suffix(".tmp").replace(path)
    return {
        "scanned": len(paths),
        "kept": kept,
        "es": es,
        "nah": nah,
        "excluded_sentences": dropped,
        "statuses": dict(Counter(r["status"] for r in stats)),
        "sha256": file_hash(path),
        "files": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--benchmarks", type=Path, default=BENCH)
    parser.add_argument("--contrasts-key", type=Path, default=CONTRAST)
    parser.add_argument("--workers", type=int, default=min(7, os.cpu_count() or 1))
    args = parser.parse_args()
    if not shutil.which("pdftotext"):
        parser.error("Poppler pdftotext must be installed")
    data: Path = args.data_root
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    train = data / "releases/v2.1_research_all/data/train.parquet"
    extra = quarantine(data)
    blocked = excluded(args.benchmarks, args.contrasts_key)
    n_keys = existing_index(train, extra, out, args.workers)
    with ProcessPoolExecutor(args.workers) as pool:
        print("Filtering both sides of all secular pairs", flush=True)
        pairs = harvest_pairs(train, extra, out, blocked, pool)
        print(pairs, flush=True)
        books = harvest_books(data, out, blocked[0] | blocked[1], pool)
    summary = {
        "parallel": pairs,
        "books": books,
        "v21_keys": n_keys,
        "v21_keys_sha256": file_hash(out / "v21_keys.parquet"),
        "benchmark_keys": len(blocked[0]),
        "contrast_keys": len(blocked[1]),
        "benchmark_sha256": file_hash(args.benchmarks),
        "contrast_sha256": file_hash(args.contrasts_key),
    }
    (out / "harvest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print({k: v for k, v in books.items() if k != "files"})


if __name__ == "__main__":
    main()
