"""Qwen3.5-4B two-stage training mix builder (Stage-1 CPT + Stage-2 Secular SFT + Val + Holdouts).

Design goals
------------
1. Eliminate cross-source exact duplicates (`ebible_*NT` vs `ebible_*_es`, `openslr92`, `ud_floco`,
   `mdc_*`) while preserving the highest-value tier (`parallel_gold > parallel_silver > cpt_mono >
   lexical_morph`).
2. Enforce *row-level* true religious vs. true secular classification (catching unlabeled Bible/JW
   rows inside `hf_finepdfs_*`, `hf_fishfood_*`, `fineweb2_*`, `jw_org_ncx_es`, and `axolotl_unam`).
3. Apply variant temperature sampling ($p_v \\propto N_v^{1/T}$ with $T = 2.5$, capped per-row
   repeat) so tail Nahuan variants and Pipil (`ppl`) remain strong without overfitting tiny slices.
4. Build clean Stage-1 CPT documents, Stage-2 multi-task secular SFT chat examples (matching
   Qwen3.5's `<|im_start|>` template with `enable_thinking=False`), stratified internal `val`
   splits strictly from `dev.parquet`, and a zero-leakage external benchmark JSON from
   `data/eval_holdout/` (AmericasNLP 2021 + Meta BOUQuET).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from tlahtolli_train.orthography import Orthography, convert_orthography, normalize_text

# Row-level religious detector covering both Spanish/English and Nahuatl ecclesiastical markers.
RELIGIOUS_TEXT_RE = re.compile(
    r"\b(?:"
    r"Jes[uú]s|Jesucristo|Jehov[aá]|Cristo|Dios|Toteco|Totekotsin|Toteotzin|Totajtzin|"
    r"toTajtsin|toYejwatzi|NoTeko|Toteotsin|Temaquixtij\w*|Satan[aá]s|Mois[eé]s|"
    r"Abraham|Isaac|Jacob|Jud[aá]|Israel|israelita\w*|noisraelita|Jerusal[eé]n|"
    r"Mateo|Marcos|Lucas|Juan|Pablo|Pedro|David|Salom[oó]n|Joab|Siba|Renf[aá]n|"
    r"Isa[ií]as|Jerem[ií]as|Ezequiel|G[eé]nesis|[EÉ]xodo|Salmo|Corintios|Romanos|"
    r"G[aá]latas|Efesios|Hebreos?|Apocalipsis|Tesal[oó]nica|Biblia|Evangelio|Ap[oó]stol|"
    r"profeta|fariseo|fariseos|disc[ií]pulo|Esp[ií]ritu\s+Santo|Bautista|iglesia|"
    r"tiopan\w*|teopixqui|tlaneltocani|tlaneltokani|tiocamanaloj\w*|tatitanil|"
    r"tlahtlacolli|tlajtlakoli|tlacajcahualistli|resucit\w*|crucifi\w*|[aá]ngel|"
    r"diablo|galilea|judea|nazaret|bel[eé]n|babilonia|egipto|herodes|pilato|caif[aá]s|"
    r"zorobabel|salatiel|jos[ií]as|jecon[ií]as|fara[oó]n|sacerdote|bautiz\w*|benjam[ií]n"
    r")\b",
    re.IGNORECASE,
)

# Verse-number pattern common in scraped Bible PDFs (e.g. "21 Ijkuakó Pedro...")
VERSE_NUM_RE = re.compile(r"(?:^\s*\d{1,3}\s+[A-ZÁÉÍÓÚ¡¿—―\"']|\s\d{1,2}\s+[A-ZÁÉÍÓÚ][a-z]+\s)")

RELIGIOUS_SOURCE_PREFIXES = (
    "jw_org_",
    "ebible_",
    "scriptureearth_",
)

# Web/PDF dumps verified by corpus audit to be >90% unlabeled Bible PDFs
# (only hf_finepdfs_ncx is genuinely secular modern civic/health Nahuatl at 96% secular).
BIBLE_HEAVY_WEB_SOURCES = frozenset(
    {
        "hf_finepdfs_nhe",
        "hf_finepdfs_nhw",
        "hf_finepdfs_nhi",
        "hf_finepdfs_azz",
        "hf_finepdfs_ncl",
        "hf_finepdfs_nhg",
        "hf_finepdfs_ngu",
        "hf_finepdfs_nsu",
        "hf_finepdfs_ncj",
        "hf_finepdfs_nhy",
        "hf_fishfood_nhe",
        "hf_fishfood_ngu",
    }
)

RELIGIOUS_SOURCE_SUBSTRINGS = (
    "sermonario",
    "sermones",
    "biblia",
    "bible",
    "evangeliarium",
    "doctrina",
    "confessionario",
    "camino_del_cielo",
    "espejo_divino",
    "promptuario",
    "decontemptu",
    "miseria",
    "vida_antonio",
    "explicacion",
)

WEB_PDF_PREFIXES = (
    "hf_finepdfs_",
    "hf_fishfood_",
    "fineweb2_",
    "madlad400_",
    "glot500_",
)

UI_L10N_PREFIXES = (
    "opus_translatewiki",
    "opus_mozilla",
    "hf_pontoon_",
    "hf_minecraft_",
)

SPOKEN_TRANSCRIPT_PREFIXES = (
    "openslr92",
    "mdc_amith_",
    "mdc_tequila_",
    "mdc_zacatlan_",
    "hf_omnilingual_asr_",
)

# Linguistic transcription cleanup: Jonathan Amith / ELAN corpora encode phonemic vowel length
# with colons (`a:mo`, `wa:n`, `yo:n`) and morpheme restorations in short brackets (`[ni]`).
VOWEL_LENGTH_COLON_RE = re.compile(r"([aeiouáéíóúAEIOUÁÉÍÓÚ]):")
LINGUISTIC_BRACKET_RE = re.compile(r"\[([^\[\]]{1,12})\]")
SPOKEN_HESITATION_RE = re.compile(
    r"(?:\.{2,}|\b(\w{1,4}),\s*\1\b|\(no\s+est[aá]\s+claro\))",
    re.IGNORECASE,
)
IDIEZ_QUOTE_RE = re.compile(r'"([^"]{20,320})"')
IDIEZ_CITATION_RE = re.compile(r"\[[A-Z][a-z]{1,4}\.\s*\d")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

LIVING_CORE_VARIANTS = frozenset(
    {
        "nhe",
        "nhw",
        "nch",
        "azz",
        "nlv",
        "ngu",
        "ncx",
        "ncj",
        "nhi",
        "ncl",
        "nhg",
        "nsu",
        "ppl",
        "nhx",
        "nhn",
    }
)

TIER_PRIORITY: dict[str, int] = {
    "parallel_gold": 0,
    "parallel_silver": 1,
    "cpt_mono": 2,
    "lexical_morph": 3,
}

VARIANT_NAMES_ES: dict[str, str] = {
    "nhe": "náhuatl de la Huasteca Oriental",
    "nhw": "náhuatl de la Huasteca Occidental",
    "nch": "náhuatl de la Huasteca Central",
    "nci": "náhuatl clásico",
    "ngu": "náhuatl de Guerrero",
    "ncj": "náhuatl del Norte de Puebla",
    "ncx": "náhuatl del Centro de Puebla",
    "azz": "náhuatl de la Sierra de Puebla",
    "nhi": "náhuatl de Zacatlán-Ahuacatlán-Tepetzintla",
    "ncl": "náhuatl de Michoacán",
    "nhg": "náhuatl de Tetelcingo",
    "nhy": "náhuatl del Norte de Oaxaca",
    "nsu": "náhuatl de la Sierra Negra",
    "nlv": "náhuatl de Orizaba",
    "nhx": "náhuatl del Istmo-Mecayapan",
    "nhn": "náhuatl central",
    "nhk": "náhuatl del Istmo-Cosoleacaque",
    "npl": "náhuatl del Sureste de Puebla",
    "ppl": "náhuat pipil de El Salvador",
}

VARIANT_NAMES_EN: dict[str, str] = {
    "nhe": "Eastern Huasteca Nahuatl",
    "nhw": "Western Huasteca Nahuatl",
    "nch": "Central Huasteca Nahuatl",
    "nci": "Classical Nahuatl",
    "ngu": "Guerrero Nahuatl",
    "ncj": "Northern Puebla Nahuatl",
    "ncx": "Central Puebla Nahuatl",
    "azz": "Highland Puebla Nahuatl",
    "nhi": "Zacatlán-Ahuacatlán-Tepetzintla Nahuatl",
    "ncl": "Michoacán Nahuatl",
    "nhg": "Tetelcingo Nahuatl",
    "nhy": "Northern Oaxaca Nahuatl",
    "nsu": "Sierra Negra Nahuatl",
    "nlv": "Orizaba Nahuatl",
    "nhx": "Isthmus-Mecayapan Nahuatl",
    "nhn": "Central Nahuatl",
    "nhk": "Isthmus-Cosoleacaque Nahuatl",
    "npl": "Southeastern Puebla Nahuatl",
    "ppl": "Pipil (Nawat)",
}

LANG_NAMES_ES: dict[str, str] = {
    "es": "español",
    "en": "inglés",
    "fr": "francés",
    "la": "latín",
}

LANG_NAMES_EN: dict[str, str] = {
    "es": "Spanish",
    "en": "English",
    "fr": "French",
    "la": "Latin",
}

TAIL_VARIANTS_FOR_STAGE2 = frozenset(
    {"nhk", "npl", "nhy", "nhx", "nhm", "nuz", "ncj", "nch", "ngu", "nsu", "ncl", "nhg"}
)

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class MixConfig:
    """Knobs controlling the Tlahtolli Mix v3 multi-stage training bundle."""

    seed: int = 3407
    variant_temperature: float = 2.5
    max_row_repeat: int = 3
    # Stage-1 CPT word budgets (Tlahtolli portion; +25% ES/EN replay added during CPT)
    stage1_secular_mono_words: int = 4_500_000
    stage1_secular_parallel_words: int = 8_200_000
    stage1_religious_words: int = 12_000_000
    stage1_lexical_words: int = 1_500_000
    stage1b_secular_anneal_words: int = 4_500_000
    stage1_header_dropout: float = 0.30
    # Stage-2 SFT example budgets (Mix v3: pure living secular MT + rescued spoken OpenSLR)
    stage2_max_silver_pairs: int = 25_000
    stage2_max_openslr_clean: int = 18_000
    stage2_max_ui_l10n: int = 600
    stage2_max_nci_pairs: int = 6_000
    stage2_max_fr_la_pairs: int = 1_500
    stage2_mono_cont_examples: int = 15_000
    stage2_lex_qa_examples: int = 28_000
    stage2_orth_conv_examples: int = 15_000
    stage2_tail_rel_examples: int = 8_000
    stage2_tag_dropout: float = 0.30
    # Lossless ES->EN pivot, living secular NAH->ES/EN back-translation & Stage-3 RL sizes
    pivot_es_pairs: int = 50_000
    backtrans_mono_sentences: int = 45_000
    stage3_rl_pairs: int = 20_000
    # Validation sizes (drawn strictly from dev.parquet)
    val_cpt_per_bucket: dict[str, int] | None = None
    val_sft_per_bucket: dict[str, int] | None = None


def is_ui_l10n_source(source: str | None) -> bool:
    """Return True if record originates from software/game UI localization strings."""
    return bool(source) and source.lower().startswith(UI_L10N_PREFIXES)


def is_spoken_transcript_source(source: str | None) -> bool:
    """Return True if record originates from ELAN/Amith/ASR oral transcription corpora."""
    return bool(source) and source.lower().startswith(SPOKEN_TRANSCRIPT_PREFIXES)


def clean_spoken_transcript(text: str) -> str:
    """Normalize linguistic vowel-length colons (`a:mo` -> `amo`) and short bracket restorations."""
    if not text:
        return ""
    cleaned = VOWEL_LENGTH_COLON_RE.sub(r"\1", text)
    cleaned = LINGUISTIC_BRACKET_RE.sub(r"\1", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def is_noisy_spoken_transcript(rec: dict[str, Any]) -> bool:
    """Return True if record is a broken spoken fragment with ellipses, stutters, or <4 words."""
    if not is_spoken_transcript_source(str(rec.get("source") or "")):
        return False
    nah = str(rec.get("nah_text") or "")
    oth = str(rec.get("other_text") or "")
    if SPOKEN_HESITATION_RE.search(nah) or "..." in oth or ".." in oth:
        return True
    return len(nah.split()) < 4 or (bool(oth) and len(oth.split()) < 4)


def is_religious_source(source: str) -> bool:
    """Return True if a source identifier is known to be predominantly religious."""
    lower = source.lower()
    if lower in BIBLE_HEAVY_WEB_SOURCES:
        return True
    if lower.startswith(RELIGIOUS_SOURCE_PREFIXES):
        return True
    return any(sub in lower for sub in RELIGIOUS_SOURCE_SUBSTRINGS)


def is_true_religious(domain: str | None, source: str | None, text: str) -> bool:
    """Classify a record as religious using domain metadata, source ID, and lexical/verse cues."""
    if domain in ("religious", "biblical", "colonial_religious"):
        return True
    if source and is_religious_source(source):
        return True
    if RELIGIOUS_TEXT_RE.search(text):
        return True
    return bool(source and is_web_pdf_source(source) and VERSE_NUM_RE.search(text))


def is_web_pdf_source(source: str | None) -> bool:
    """Return True if record originates from web crawl / FinePDFs / Fishfood."""
    return bool(source) and source.startswith(WEB_PDF_PREFIXES)


def extract_idiez_everyday_sentences(text: str) -> list[str]:
    """Extract clean, natural quoted example sentences from IDIEZ monolingual Nahuatl entries."""
    if not text or '"' not in text:
        return []
    out: list[str] = []
    for match in IDIEZ_QUOTE_RE.findall(text):
        sent = _WS_RE.sub(" ", match).strip()
        if not sent or IDIEZ_CITATION_RE.search(sent):
            continue
        if RELIGIOUS_TEXT_RE.search(sent):
            continue
        if 5 <= word_count(sent) <= 60:
            out.append(sent)
    return out


def norm_key(text: str) -> str:
    """Whitespace-collapsed lowercase dedup key."""
    return _WS_RE.sub(" ", text).strip().lower()


def word_count(text: str) -> int:
    """Fast whitespace word count."""
    return len(text.split()) if text else 0


def _extract_sides(row: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(nah_text, other_text, other_lang)` regardless of `src_lang`/`tgt_lang` order."""
    src_lang = row.get("src_lang") or "nah"
    tgt_lang = row.get("tgt_lang") or ""
    src_text = (row.get("src_text") or "").strip()
    tgt_text = (row.get("tgt_text") or "").strip()
    if src_lang == "nah":
        return src_text, tgt_text, tgt_lang
    return tgt_text, src_text, src_lang


def load_and_dedup_split(parquet_path: Path) -> list[dict[str, Any]]:
    """Load a v2.1 Parquet split, deduplicate across overlapping sources, and tag true religious."""
    df = pl.read_parquet(parquet_path)
    cols = [
        "record_id",
        "tier",
        "src_lang",
        "tgt_lang",
        "src_text",
        "tgt_text",
        "variant",
        "orthography",
        "domain",
        "source",
        "morph_gloss",
    ]
    present = [c for c in cols if c in df.columns]
    df = df.select(present)

    # Sort by tier priority so parallel_gold wins over parallel_silver / cpt_mono on exact overlap.
    df = df.with_columns(
        pl.col("tier").replace_strict(TIER_PRIORITY, default=9).alias("_tier_rank")
    ).sort(["_tier_rank", "record_id"])

    seen_pair: set[tuple[str, str]] = set()
    seen_parallel_nah: set[str] = set()
    records: list[dict[str, Any]] = []

    for row in df.iter_rows(named=True):
        nah_text, other_text, other_lang = _extract_sides(row)
        if not nah_text:
            continue
        source = str(row.get("source") or "")
        if is_spoken_transcript_source(source):
            nah_text = clean_spoken_transcript(nah_text)
            if not nah_text:
                continue
        nk = norm_key(nah_text)
        if not nk:
            continue

        tier = str(row["tier"])
        pair_key = (nk, other_lang or "none")
        if pair_key in seen_pair:
            continue

        # Avoid double-counting the exact same Nahuatl sentence in cpt_mono if already parallel.
        if tier == "cpt_mono" and nk in seen_parallel_nah:
            continue

        seen_pair.add(pair_key)
        if tier in ("parallel_gold", "parallel_silver") and other_text:
            seen_parallel_nah.add(nk)

        nah_w = word_count(nah_text)
        other_w = word_count(other_text)
        combined = f"{nah_text} {other_text}" if other_text else nah_text
        domain = str(row.get("domain") or "unknown")

        records.append(
            {
                "record_id": str(row["record_id"]),
                "tier": tier,
                "nah_text": nah_text,
                "other_text": other_text,
                "other_lang": other_lang or "",
                "variant": str(row.get("variant") or "unknown"),
                "orthography": str(row.get("orthography") or "unknown"),
                "domain": domain,
                "source": source,
                "morph_gloss": str(row.get("morph_gloss") or ""),
                "nah_w": nah_w,
                "tot_w": nah_w + other_w,
                "true_rel": is_true_religious(domain, source, combined),
                "is_web_pdf": is_web_pdf_source(source),
                "nah_key": nk,
            }
        )
    return records


def sample_by_variant_temperature(
    items: list[dict[str, Any]],
    target_words: int,
    *,
    temperature: float,
    max_repeat: int,
    rng: random.Random,
    curated_boost: float = 1.0,
) -> list[dict[str, Any]]:
    """Sample up to `target_words` with variant temperature weighting ($p_v \\propto N_v^{1/T}$).

    Caps per-record repeats at `max_repeat` so tiny tail variants are boosted cleanly without
    memorizing individual sentences 50x.
    """
    if not items or target_words <= 0:
        return []

    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    var_words: dict[str, float] = defaultdict(float)
    for it in items:
        v = str(it["variant"])
        by_variant[v].append(it)
        boost = curated_boost if not it["is_web_pdf"] else 1.0
        var_words[v] += float(it["tot_w"]) * boost

    variants = sorted(by_variant.keys())
    raw_weights = {v: (max(var_words[v], 1.0) ** (1.0 / temperature)) for v in variants}
    total_w = sum(raw_weights.values())

    selected: list[dict[str, Any]] = []
    # Compute target word allocation per variant
    for v in variants:
        v_target = round(target_words * (raw_weights[v] / total_w))
        pool = list(by_variant[v])
        # Sort curated ahead of web_pdf, then deterministic shuffle inside each group
        curated = [r for r in pool if not r["is_web_pdf"]]
        web = [r for r in pool if r["is_web_pdf"]]
        rng.shuffle(curated)
        rng.shuffle(web)
        ordered = curated + web

        acc_w = 0
        for rep in range(max_repeat):
            if acc_w >= v_target:
                break
            pass_items = ordered if rep == 0 else list(ordered)
            if rep > 0:
                rng.shuffle(pass_items)
            for rec in pass_items:
                if acc_w >= v_target:
                    break
                selected.append(rec)
                acc_w += int(rec["tot_w"])

    # If cap prevented hitting target_words, top up once from largest secular/available variants
    current_words = sum(int(r["tot_w"]) for r in selected)
    if current_words < target_words:
        counts = Counter(r["record_id"] for r in selected)
        remaining = [r for r in items if counts[r["record_id"]] < max_repeat]
        rng.shuffle(remaining)
        for rec in remaining:
            if current_words >= target_words:
                break
            selected.append(rec)
            current_words += int(rec["tot_w"])

    return selected


def format_cpt_mono(rec: dict[str, Any], rng: random.Random, header_dropout: float) -> str:
    """Format a monolingual Nahuatl record for Stage-1 CPT."""
    text = rec["nah_text"]
    if rng.random() < header_dropout:
        return text
    v = rec["variant"]
    orth = rec["orthography"]
    dom = rec["domain"]
    parts = ["Nahuatl"]
    if v and v != "unknown":
        parts.append(f"variant: {v}")
    if orth and orth != "unknown":
        parts.append(f"orthography: {orth}")
    if dom and dom != "unknown":
        parts.append(f"domain: {dom}")
    return f"[{' | '.join(parts)}]\n{text}"


def format_cpt_parallel(
    rec: dict[str, Any],
    direction: str,
    rng: random.Random,
    header_dropout: float,
) -> str:
    """Format a bilingual parallel record for Stage-1 CPT in either direction."""
    nah = rec["nah_text"]
    oth = rec["other_text"]
    lang = (rec["other_lang"] or "es").upper()
    v = rec["variant"]
    orth = rec["orthography"]
    meta = ""
    if rng.random() >= header_dropout:
        tags = [t for t in (v if v != "unknown" else "", orth if orth != "unknown" else "") if t]
        tag_str = f" ({', '.join(tags)})" if tags else ""
        if direction == "to_nah":
            meta = f"[{lang} -> NAH{tag_str}]\n"
        else:
            meta = f"[NAH{tag_str} -> {lang}]\n"
    if direction == "to_nah":
        return f"{meta}{lang}: {oth}\nNAH: {nah}"
    return f"{meta}NAH: {nah}\n{lang}: {oth}"


def pack_lexical_pages(
    items: list[dict[str, Any]],
    *,
    entries_per_page: int,
    target_words: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Group short lexical/dictionary rows into coherent glossary blocks for Stage-1 CPT."""
    if not items or target_words <= 0:
        return []
    by_var: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in items:
        by_var[str(r["variant"])].append(r)

    pages: list[dict[str, Any]] = []
    acc_w = 0
    variants = sorted(by_var.keys())
    for v in variants:
        pool = list(by_var[v])
        rng.shuffle(pool)
        for i in range(0, len(pool), entries_per_page):
            chunk = pool[i : i + entries_per_page]
            lines = [f"[Nahuatl Glossary | variant: {v}]"]
            for c in chunk:
                gloss = f" ({c['morph_gloss']})" if c["morph_gloss"] else ""
                if c["other_text"]:
                    lang = (c["other_lang"] or "es").upper()
                    lines.append(f"- {c['nah_text']}{gloss} = {lang}: {c['other_text']}")
                else:
                    lines.append(f"- {c['nah_text']}{gloss}")
            text = "\n".join(lines)
            wc = word_count(text)
            pages.append({"text": text, "bucket": "lexical_morph", "variant": v, "words": wc})
            acc_w += wc
    rng.shuffle(pages)
    out: list[dict[str, Any]] = []
    running = 0
    for p in pages:
        if running >= target_words:
            break
        out.append(p)
        running += int(p["words"])
    return out


def build_stage1_cpt(
    records: list[dict[str, Any]],
    cfg: MixConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Stage-1 CPT examples with exact secular/religious balance & variant sampling."""
    rng = random.Random(cfg.seed)

    sec_mono = [
        r for r in records if r["tier"] == "cpt_mono" and not r["true_rel"] and r["nah_w"] >= 5
    ]
    sec_gold = [
        r for r in records if r["tier"] == "parallel_gold" and not r["true_rel"] and r["other_text"]
    ]
    sec_silver = [
        r
        for r in records
        if r["tier"] == "parallel_silver" and not r["true_rel"] and r["other_text"]
    ]
    sec_lex = [r for r in records if r["tier"] == "lexical_morph" and not r["true_rel"]]

    # Religious backbone: modern jw_org parallel (45%), rare-variant ebible (25%),
    # living-variant Bible PDF mono (22%), and curated colonial classical sermons (8%).
    rel_jw = [
        r
        for r in records
        if r["true_rel"]
        and r["source"].startswith("jw_org_")
        and r["tier"] == "parallel_gold"
        and r["other_text"]
    ]
    rel_ebible = [
        r
        for r in records
        if r["true_rel"]
        and r["source"].startswith("ebible_")
        and r["tier"] in ("parallel_gold", "parallel_silver")
        and r["other_text"]
    ]
    rel_bible_mono = [
        r
        for r in records
        if r["true_rel"]
        and r["source"].lower() in BIBLE_HEAVY_WEB_SOURCES
        and r["tier"] == "cpt_mono"
        and r["nah_w"] >= 8
    ]
    rel_colonial = [
        r
        for r in records
        if r["true_rel"]
        and not r["is_web_pdf"]
        and r["variant"] == "nci"
        and r["tier"] in ("cpt_mono", "parallel_gold")
    ]

    out: list[dict[str, Any]] = []

    # 1. Pure Secular mono (100% Bible-free, including clean IDIEZ everyday sentences)
    sampled_mono = sample_by_variant_temperature(
        sec_mono,
        cfg.stage1_secular_mono_words,
        temperature=cfg.variant_temperature,
        max_repeat=cfg.max_row_repeat,
        rng=rng,
        curated_boost=2.0,
    )
    for r in sampled_mono:
        txt = format_cpt_mono(r, rng, cfg.stage1_header_dropout)
        out.append(
            {
                "text": txt,
                "bucket": "secular_mono",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )

    # 2. Secular parallel: include EVERY gold pair in BOTH directions first, then temp-sample silver
    par_words = 0
    for r in sec_gold:
        for direction in ("to_nah", "from_nah"):
            txt = format_cpt_parallel(r, direction, rng, cfg.stage1_header_dropout)
            w = word_count(txt)
            out.append(
                {
                    "text": txt,
                    "bucket": "secular_parallel_gold",
                    "variant": r["variant"],
                    "words": w,
                }
            )
            par_words += w

    silver_budget = max(0, cfg.stage1_secular_parallel_words - par_words)
    clean_sec_silver = [r for r in sec_silver if not is_noisy_spoken_transcript(r)]
    sampled_silver = sample_by_variant_temperature(
        clean_sec_silver,
        silver_budget,
        temperature=cfg.variant_temperature,
        max_repeat=2,
        rng=rng,
    )
    for idx, r in enumerate(sampled_silver):
        direction = "to_nah" if idx % 2 == 0 else "from_nah"
        txt = format_cpt_parallel(r, direction, rng, cfg.stage1_header_dropout)
        out.append(
            {
                "text": txt,
                "bucket": "secular_parallel_silver",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )

    # 3. Capped religious morphology backbone (strictly bounded at cfg.stage1_religious_words)
    jw_target = int(cfg.stage1_religious_words * 0.45)
    ebible_target = int(cfg.stage1_religious_words * 0.25)
    bible_mono_target = int(cfg.stage1_religious_words * 0.22)
    col_target = cfg.stage1_religious_words - jw_target - ebible_target - bible_mono_target

    for pool, budget, bname in (
        (rel_jw, jw_target, "rel_jw_parallel"),
        (rel_ebible, ebible_target, "rel_ebible_parallel"),
        (rel_bible_mono, bible_mono_target, "rel_bible_mono"),
        (rel_colonial, col_target, "rel_colonial_nci"),
    ):
        picked = sample_by_variant_temperature(
            pool,
            budget,
            temperature=cfg.variant_temperature,
            max_repeat=1,
            rng=rng,
        )
        for idx, r in enumerate(picked):
            if r["other_text"]:
                direction = "to_nah" if idx % 2 == 0 else "from_nah"
                txt = format_cpt_parallel(r, direction, rng, cfg.stage1_header_dropout)
            else:
                txt = format_cpt_mono(r, rng, cfg.stage1_header_dropout)
            out.append(
                {
                    "text": txt,
                    "bucket": bname,
                    "variant": r["variant"],
                    "words": word_count(txt),
                }
            )

    # 4. Lexical glossary pages
    lex_pages = pack_lexical_pages(
        sec_lex,
        entries_per_page=20,
        target_words=cfg.stage1_lexical_words,
        rng=rng,
    )
    out.extend(lex_pages)

    rng.shuffle(out)

    bucket_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"examples": 0, "words": 0})
    var_words: Counter[str] = Counter()
    for ex in out:
        b = str(ex["bucket"])
        bucket_stats[b]["examples"] += 1
        bucket_stats[b]["words"] += int(ex["words"])
        var_words[str(ex["variant"])] += int(ex["words"])

    stats = {
        "total_examples": len(out),
        "total_words": sum(int(ex["words"]) for ex in out),
        "buckets": dict(bucket_stats),
        "top_variants_words": dict(var_words.most_common(25)),
    }
    return out, stats


def build_stage1b_secular_anneal(
    records: list[dict[str, Any]],
    cfg: MixConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 100% living secular Phase-1B annealing CPT docs (zero Bible, zero SFT leakage)."""
    rng = random.Random(cfg.seed + 55)
    living_sec_mono: list[dict[str, Any]] = []
    living_sec_par: list[dict[str, Any]] = []
    seen_idiez: set[str] = set()

    for r in records:
        if r["true_rel"] or r["variant"] not in LIVING_CORE_VARIANTS:
            continue
        if is_ui_l10n_source(r["source"]) or is_noisy_spoken_transcript(r):
            continue
        if r["tier"] == "cpt_mono":
            if "idiez" in r["source"].lower():
                for sent in extract_idiez_everyday_sentences(r["nah_text"]):
                    k = norm_key(sent)
                    if k not in seen_idiez:
                        seen_idiez.add(k)
                        living_sec_mono.append(
                            {
                                **r,
                                "nah_text": sent,
                                "nah_w": word_count(sent),
                                "tot_w": word_count(sent),
                                "domain": "conversational",
                            }
                        )
            elif r["nah_w"] >= 8:
                living_sec_mono.append(r)
        elif (
            r["tier"] in ("parallel_gold", "parallel_silver")
            and r["other_text"]
            and r["other_lang"] in ("es", "en")
            and r["nah_w"] >= 4
        ):
            living_sec_par.append(r)

    mono_budget = int(cfg.stage1b_secular_anneal_words * 0.45)
    par_budget = cfg.stage1b_secular_anneal_words - mono_budget

    out: list[dict[str, Any]] = []
    for r in sample_by_variant_temperature(
        living_sec_mono,
        mono_budget,
        temperature=cfg.variant_temperature,
        max_repeat=2,
        rng=rng,
        curated_boost=2.0,
    ):
        txt = format_cpt_mono(r, rng, cfg.stage1_header_dropout)
        out.append(
            {
                "text": txt,
                "bucket": "anneal_living_mono",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )

    for idx, r in enumerate(
        sample_by_variant_temperature(
            living_sec_par,
            par_budget,
            temperature=cfg.variant_temperature,
            max_repeat=2,
            rng=rng,
            curated_boost=2.0,
        )
    ):
        direction = "to_nah" if idx % 2 == 0 else "from_nah"
        txt = format_cpt_parallel(r, direction, rng, cfg.stage1_header_dropout)
        out.append(
            {
                "text": txt,
                "bucket": "anneal_living_parallel",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )

    rng.shuffle(out)
    var_words: Counter[str] = Counter()
    for ex in out:
        var_words[str(ex["variant"])] += int(ex["words"])
    stats = {
        "total_examples": len(out),
        "total_words": sum(int(ex["words"]) for ex in out),
        "idiez_everyday_sentences": len(seen_idiez),
        "top_variants_words": dict(var_words.most_common(20)),
    }
    return out, stats


def _make_mt_prompt(
    rec: dict[str, Any],
    direction: str,
    rng: random.Random,
    tag_dropout: float,
) -> tuple[str, str]:
    """Create a natural bilingual translation prompt and clean direct target answer."""
    nah = rec["nah_text"]
    oth = rec["other_text"]
    lang = rec["other_lang"] or "es"
    v = rec["variant"]
    orth = rec["orthography"]
    use_tags = rng.random() >= tag_dropout

    if lang == "es":
        if direction == "to_nah":
            spec = ""
            if use_tags:
                parts: list[str] = []
                if v in VARIANT_NAMES_ES:
                    parts.append(f"variante: {VARIANT_NAMES_ES[v]} ({v})")
                if orth not in ("unknown", "mixed", ""):
                    parts.append(f"ortografía: {orth}")
                if parts:
                    spec = f" ({', '.join(parts)})"
            templates = [
                f"Traduce al náhuatl{spec}:\n{oth}",
                f"¿Cómo se traduce al náhuatl{spec} la siguiente oración?\n{oth}",
                f"Traduce del español al náhuatl{spec}. Responde solo con la traducción.\n{oth}",
            ]
            return rng.choice(templates), nah
        # from_nah -> es
        src_spec = f" ({VARIANT_NAMES_ES[v]})" if (use_tags and v in VARIANT_NAMES_ES) else ""
        templates = [
            f"Traduce del náhuatl{src_spec} al español:\n{nah}",
            f"¿Qué significa en español el siguiente texto en náhuatl{src_spec}?\n{nah}",
            f"Traduce al español. Responde solo con la traducción.\n{nah}",
        ]
        return rng.choice(templates), oth

    # English / French / Latin prompts in English (or Spanish for Latin)
    lang_en = LANG_NAMES_EN.get(lang, lang)
    if direction == "to_nah":
        spec = ""
        if use_tags:
            parts = []
            if v in VARIANT_NAMES_EN:
                parts.append(f"{VARIANT_NAMES_EN[v]} ({v})")
            if orth not in ("unknown", "mixed", ""):
                parts.append(f"{orth} orthography")
            if parts:
                spec = f" ({', '.join(parts)})"
        templates = [
            f"Translate from {lang_en} to Nahuatl{spec}:\n{oth}",
            f"Translate the following text into Nahuatl{spec}. Output only the translation.\n{oth}",
        ]
        return rng.choice(templates), nah

    src_spec = f" ({VARIANT_NAMES_EN[v]})" if (use_tags and v in VARIANT_NAMES_EN) else ""
    templates = [
        f"Translate from Nahuatl{src_spec} to {lang_en}:\n{nah}",
        (
            f"Translate the following Nahuatl{src_spec} text into {lang_en}. "
            f"Output only the translation.\n{nah}"
        ),
    ]
    return rng.choice(templates), oth


_DICT_BOILERPLATE_RE = re.compile(
    r"(?:\btlach\d\.|\bnic\./|\bnimo\.|\bpanoc\.|\btlaomp\.|\btzinpehua\.|\biyollo:)",
    re.IGNORECASE,
)


def _make_mono_continuation(
    rec: dict[str, Any],
    rng: random.Random,
    tag_dropout: float,
) -> tuple[str, str] | None:
    """Split a clean secular Nahuatl passage into a continuation task (sentence-aligned first)."""
    text = str(rec["nah_text"] or "").strip()
    if not text or _DICT_BOILERPLATE_RE.search(text) or IDIEZ_CITATION_RE.search(text):
        return None
    words = text.split()
    if len(words) < 36:
        return None

    prefix = ""
    suffix = ""
    sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sents) >= 2:
        acc: list[str] = []
        acc_w = 0
        for idx, s in enumerate(sents[:-1]):
            acc.append(s)
            acc_w += word_count(s)
            rem_w = len(words) - acc_w
            if acc_w >= 10 and rem_w >= 15:
                prefix = " ".join(acc)
                suffix = " ".join(sents[idx + 1 :])
                break
    if not prefix or not suffix:
        split_at = max(12, min(len(words) - 18, int(len(words) * 0.30)))
        prefix = " ".join(words[:split_at])
        suffix = " ".join(words[split_at:])

    v = rec["variant"]
    use_tag = rng.random() >= tag_dropout and v in VARIANT_NAMES_ES
    v_es = f" en {VARIANT_NAMES_ES[v]} ({v})" if use_tag else " en náhuatl"
    v_en = f" in {VARIANT_NAMES_EN[v]} ({v})" if use_tag else " in Nahuatl"
    prompts = [
        f"Continúa el siguiente texto{v_es} manteniendo el mismo estilo y variante:\n{prefix}",
        (
            f"Continue the following passage{v_en}, "
            f"preserving the same dialect and orthography:\n{prefix}"
        ),
    ]
    return rng.choice(prompts), suffix


def _make_lex_qa(rec: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """Create dictionary/lexical lookup Q&A pairs."""
    nah = rec["nah_text"]
    oth = rec["other_text"]
    lang = rec["other_lang"] or "es"
    if not nah or not oth or len(nah) > 120 or len(oth) > 250:
        return None
    gloss = f"\nAnálisis morfológico: {rec['morph_gloss']}" if rec["morph_gloss"] else ""
    v = rec["variant"]
    v_tag = f" ({VARIANT_NAMES_ES[v]})" if v in VARIANT_NAMES_ES else ""
    if lang == "es":
        if rng.random() < 0.65:
            return (
                f"¿Qué significa «{nah}» en náhuatl{v_tag}?",
                f"En español, «{nah}» significa: {oth}.{gloss}",
            )
        return (
            f"¿Cómo se dice «{oth}» en náhuatl{v_tag}?",
            f"{nah}{gloss}",
        )
    lang_en = LANG_NAMES_EN.get(lang, lang)
    v_en = f" ({VARIANT_NAMES_EN[v]})" if v in VARIANT_NAMES_EN else ""
    return (
        f"What does the Nahuatl{v_en} word or phrase '{nah}' mean in {lang_en}?",
        f"{oth}{gloss}",
    )


def _make_orth_conversion(rec: dict[str, Any], rng: random.Random) -> tuple[str, str] | None:
    """Create deterministic Traditional/ACK/SEP <-> INALI/SEP orthography normalization pairs."""
    nah = rec["nah_text"]
    wc = rec["nah_w"]
    if wc < 6 or wc > 120:
        return None
    target = Orthography.INALI if rng.random() < 0.55 else Orthography.SEP
    converted = convert_orthography(nah, target, keep_macrons=False)
    if normalize_text(converted).lower() == normalize_text(nah).lower():
        return None
    if target == Orthography.INALI:
        prompt = rng.choice(
            [
                (
                    "Normaliza el siguiente texto náhuatl a la ortografía fonémica INALI "
                    f"(k, kw, w, s, ts, tl, ch, h):\n{nah}"
                ),
                f"Convert the following Nahuatl text to INALI phonemic orthography:\n{nah}",
            ]
        )
    else:
        prompt = rng.choice(
            [
                (
                    "Convierte el siguiente texto náhuatl a la ortografía moderna SEP "
                    f"(saltillo con j):\n{nah}"
                ),
                f"Convert the following Nahuatl text to modern SEP orthography:\n{nah}",
            ]
        )
    return prompt, converted


def build_stage2_sft(
    records: list[dict[str, Any]],
    cfg: MixConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Stage-2 Secular Annealing + Multi-Task Chat SFT examples."""
    rng = random.Random(cfg.seed + 101)
    out: list[dict[str, Any]] = []

    def add_ex(user: str, assistant: str, task: str, variant: str) -> None:
        out.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
                "task": task,
                "variant": variant,
                "words": word_count(user) + word_count(assistant),
            }
        )

    # 1. Clean secular parallel_gold (Mix v2: cap UI/l10n, fr/la, and Classical nci;
    #    boost living modern dialects 2x-3x so living Nahuatl dominates Stage 2!)
    sec_gold_all = [
        r for r in records if r["tier"] == "parallel_gold" and not r["true_rel"] and r["other_text"]
    ]
    ui_pool: list[dict[str, Any]] = []
    fr_la_pool: list[dict[str, Any]] = []
    nci_pool: list[dict[str, Any]] = []
    living_gold: list[dict[str, Any]] = []
    other_gold: list[dict[str, Any]] = []

    for r in sec_gold_all:
        if is_ui_l10n_source(r["source"]):
            ui_pool.append(r)
        elif r["other_lang"] in ("fr", "la"):
            fr_la_pool.append(r)
        elif r["variant"] == "nci":
            nci_pool.append(r)
        elif r["variant"] in LIVING_CORE_VARIANTS:
            living_gold.append(r)
        else:
            other_gold.append(r)

    rng.shuffle(ui_pool)
    rng.shuffle(fr_la_pool)
    rng.shuffle(nci_pool)

    # Living gold pairs: include 100% in BOTH directions, plus upsample sparse living
    # variants (nlv, azz, nhw, ngu, nhe, ppl, ncl, nhg, nsu, nhx, nhn) up to 2x!
    by_living_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in living_gold:
        by_living_v[r["variant"]].append(r)

    for v, v_rows in sorted(by_living_v.items()):
        # Give clean sparse living variants (e.g. nlv, azz, nhw, ngu, ppl) an extra pass
        # with fresh random prompt templates so modern dialects are well balanced.
        reps = 2 if len(v_rows) < 4000 else 1
        for _ in range(reps):
            for r in v_rows:
                for direction in ("to_nah", "from_nah"):
                    u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
                    add_ex(u, a, f"mt_gold_{direction}", v)

    for r in other_gold:
        for direction in ("to_nah", "from_nah"):
            u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
            add_ex(u, a, f"mt_gold_{direction}", r["variant"])

    for r in nci_pool[: cfg.stage2_max_nci_pairs]:
        for direction in ("to_nah", "from_nah"):
            u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
            add_ex(u, a, f"mt_gold_{direction}", r["variant"])

    for r in fr_la_pool[: cfg.stage2_max_fr_la_pairs]:
        for direction in ("to_nah", "from_nah"):
            u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
            add_ex(u, a, f"mt_gold_{direction}", r["variant"])

    # 2. Secular parallel_silver (Mix v2: exclude OpenSLR hesitations, cap clean OpenSLR & UI)
    sec_silver_all = [
        r
        for r in records
        if r["tier"] == "parallel_silver" and not r["true_rel"] and r["other_text"]
    ]
    openslr_clean: list[dict[str, Any]] = []
    silver_prose: list[dict[str, Any]] = []
    for r in sec_silver_all:
        if is_ui_l10n_source(r["source"]):
            ui_pool.append(r)
        elif r["source"].startswith("openslr92"):
            if not is_noisy_spoken_transcript(r):
                openslr_clean.append(r)
        else:
            silver_prose.append(r)

    rng.shuffle(openslr_clean)
    rng.shuffle(silver_prose)
    rng.shuffle(ui_pool)

    silver_selected = (
        silver_prose[: cfg.stage2_max_silver_pairs]
        + openslr_clean[: cfg.stage2_max_openslr_clean]
        + ui_pool[: cfg.stage2_max_ui_l10n]
    )
    rng.shuffle(silver_selected)
    for idx, r in enumerate(silver_selected):
        direction = "to_nah" if idx % 2 == 0 else "from_nah"
        u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
        add_ex(u, a, f"mt_silver_{direction}", r["variant"])

    # 3. Clean secular monolingual continuations (living secular curated first, no noisy ASR/dict)
    sec_mono_long = [
        r
        for r in records
        if r["tier"] == "cpt_mono"
        and not r["true_rel"]
        and not is_noisy_spoken_transcript(r)
        and 36 <= r["nah_w"] <= 350
    ]
    living_curated_mono = [
        r for r in sec_mono_long if r["variant"] in LIVING_CORE_VARIANTS and not r["is_web_pdf"]
    ]
    other_curated_mono = [
        r for r in sec_mono_long if r["variant"] not in LIVING_CORE_VARIANTS and not r["is_web_pdf"]
    ]
    web_mono = [r for r in sec_mono_long if r["is_web_pdf"]]
    rng.shuffle(living_curated_mono)
    rng.shuffle(other_curated_mono)
    rng.shuffle(web_mono)
    mono_added = 0
    for r in living_curated_mono + web_mono + other_curated_mono:
        if mono_added >= cfg.stage2_mono_cont_examples:
            break
        pair = _make_mono_continuation(r, rng, cfg.stage2_tag_dropout)
        if pair is not None:
            add_ex(pair[0], pair[1], "mono_continuation", r["variant"])
            mono_added += 1

    # 4. Lexical / dictionary Q&A
    sec_lex = [
        r for r in records if r["tier"] == "lexical_morph" and not r["true_rel"] and r["other_text"]
    ]
    rng.shuffle(sec_lex)
    lex_added = 0
    for r in sec_lex:
        if lex_added >= cfg.stage2_lex_qa_examples:
            break
        pair = _make_lex_qa(r, rng)
        if pair is not None:
            add_ex(pair[0], pair[1], "lexical_qa", r["variant"])
            lex_added += 1

    # 5. Deterministic orthography conversion tasks (Traditional/ACK/SEP -> INALI / SEP)
    orth_candidates = [
        r
        for r in records
        if not r["true_rel"]
        and r["tier"] in ("cpt_mono", "parallel_gold")
        and r["orthography"] in ("traditional", "ack", "sep", "mixed")
        and 6 <= r["nah_w"] <= 120
    ]
    rng.shuffle(orth_candidates)
    orth_added = 0
    for r in orth_candidates:
        if orth_added >= cfg.stage2_orth_conv_examples:
            break
        pair = _make_orth_conversion(r, rng)
        if pair is not None:
            add_ex(pair[0], pair[1], "orthography_conv", r["variant"])
            orth_added += 1

    # 6. Tail-variant religious parallel (strictly <= 4% of Stage 2, prioritizing non-preachy rows)
    tail_pool = [
        r
        for r in records
        if r["true_rel"]
        and r["tier"] == "parallel_gold"
        and r["other_text"]
        and r["variant"] in TAIL_VARIANTS_FOR_STAGE2
        and 5 <= r["nah_w"] <= 60
    ]
    # Prefer rows that don't mention explicit Bible book/figure names in the sentence itself
    soft_tail = [
        r for r in tail_pool if not RELIGIOUS_TEXT_RE.search(f"{r['nah_text']} {r['other_text']}")
    ]
    hard_tail = [
        r for r in tail_pool if RELIGIOUS_TEXT_RE.search(f"{r['nah_text']} {r['other_text']}")
    ]
    rng.shuffle(soft_tail)
    rng.shuffle(hard_tail)
    tail_ordered = soft_tail + hard_tail
    by_v_tail: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tail_ordered:
        by_v_tail[r["variant"]].append(r)

    per_v = max(1, cfg.stage2_tail_rel_examples // max(1, len(by_v_tail)))
    tail_added = 0
    for v in sorted(by_v_tail.keys()):
        for idx, r in enumerate(by_v_tail[v][:per_v]):
            if tail_added >= cfg.stage2_tail_rel_examples:
                break
            direction = "to_nah" if idx % 2 == 0 else "from_nah"
            u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
            add_ex(u, a, "tail_variant_mt", v)
            tail_added += 1

    rng.shuffle(out)

    task_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"examples": 0, "words": 0})
    var_counts: Counter[str] = Counter()
    for ex in out:
        t = str(ex["task"])
        task_stats[t]["examples"] += 1
        task_stats[t]["words"] += int(ex["words"])
        var_counts[str(ex["variant"])] += 1

    stats = {
        "total_examples": len(out),
        "total_words": sum(int(ex["words"]) for ex in out),
        "tasks": dict(task_stats),
        "top_variants_examples": dict(var_counts.most_common(25)),
    }
    return out, stats


def build_validation_splits(
    dev_records: list[dict[str, Any]],
    train_nah_keys: set[str],
    cfg: MixConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build stratified `val_cpt` and `val_sft` strictly from `dev.parquet` (0 train overlap)."""
    rng = random.Random(cfg.seed + 202)
    clean_dev = [r for r in dev_records if r["nah_key"] not in train_nah_keys]

    val_cpt_quotas = cfg.val_cpt_per_bucket or {
        "secular_mono": 800,
        "secular_parallel": 800,
        "lexical_morph": 400,
        "religious_parallel": 400,
    }
    val_sft_quotas = cfg.val_sft_per_bucket or {
        "secular_mt": 1000,
        "secular_mono_cont": 400,
        "lexical_orth": 300,
        "religious_mt": 300,
    }

    sec_mono = [
        r for r in clean_dev if r["tier"] == "cpt_mono" and not r["true_rel"] and r["nah_w"] >= 8
    ]
    sec_par = [
        r
        for r in clean_dev
        if r["tier"] in ("parallel_gold", "parallel_silver")
        and not r["true_rel"]
        and r["other_text"]
    ]
    sec_lex = [
        r
        for r in clean_dev
        if r["tier"] == "lexical_morph" and not r["true_rel"] and r["other_text"]
    ]
    rel_par = [
        r for r in clean_dev if r["true_rel"] and r["tier"] == "parallel_gold" and r["other_text"]
    ]

    def stratified_pick(pool: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        if len(pool) <= n:
            return list(pool)
        by_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_v[r["variant"]].append(r)
        for lst in by_v.values():
            rng.shuffle(lst)
        picked: list[dict[str, Any]] = []
        # Round-robin across variants so tail variants & ppl are guaranteed representation
        variants = sorted(by_v.keys())
        idx = 0
        while len(picked) < n:
            added_any = False
            for v in variants:
                if len(picked) >= n:
                    break
                if idx < len(by_v[v]):
                    picked.append(by_v[v][idx])
                    added_any = True
            if not added_any:
                break
            idx += 1
        return picked

    val_cpt: list[dict[str, Any]] = []
    for r in stratified_pick(sec_mono, val_cpt_quotas["secular_mono"]):
        txt = format_cpt_mono(r, rng, cfg.stage1_header_dropout)
        val_cpt.append(
            {
                "text": txt,
                "bucket": "secular_mono",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )
    for i, r in enumerate(stratified_pick(sec_par, val_cpt_quotas["secular_parallel"])):
        txt = format_cpt_parallel(
            r, "to_nah" if i % 2 == 0 else "from_nah", rng, cfg.stage1_header_dropout
        )
        val_cpt.append(
            {
                "text": txt,
                "bucket": "secular_parallel",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )
    for r in stratified_pick(sec_lex, val_cpt_quotas["lexical_morph"]):
        lang_tag = (r["other_lang"] or "es").upper()
        txt = (
            f"[Nahuatl Glossary | variant: {r['variant']}]\n"
            f"- {r['nah_text']} = {lang_tag}: {r['other_text']}"
        )
        val_cpt.append(
            {
                "text": txt,
                "bucket": "lexical_morph",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )
    for i, r in enumerate(stratified_pick(rel_par, val_cpt_quotas["religious_parallel"])):
        txt = format_cpt_parallel(
            r, "to_nah" if i % 2 == 0 else "from_nah", rng, cfg.stage1_header_dropout
        )
        val_cpt.append(
            {
                "text": txt,
                "bucket": "religious_parallel",
                "variant": r["variant"],
                "words": word_count(txt),
            }
        )

    val_sft: list[dict[str, Any]] = []
    for i, r in enumerate(stratified_pick(sec_par, val_sft_quotas["secular_mt"])):
        direction = "to_nah" if i % 2 == 0 else "from_nah"
        u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
        val_sft.append(
            {
                "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                "bucket": "secular_mt",
                "variant": r["variant"],
                "words": word_count(u) + word_count(a),
            }
        )
    sec_mono_long = [r for r in sec_mono if 36 <= r["nah_w"] <= 350]
    for r in stratified_pick(sec_mono_long, val_sft_quotas["secular_mono_cont"]):
        pair = _make_mono_continuation(r, rng, cfg.stage2_tag_dropout)
        if pair:
            val_sft.append(
                {
                    "messages": [
                        {"role": "user", "content": pair[0]},
                        {"role": "assistant", "content": pair[1]},
                    ],
                    "bucket": "secular_mono_cont",
                    "variant": r["variant"],
                    "words": word_count(pair[0]) + word_count(pair[1]),
                }
            )
    for r in stratified_pick(sec_lex, val_sft_quotas["lexical_orth"] // 2):
        pair = _make_lex_qa(r, rng)
        if pair:
            val_sft.append(
                {
                    "messages": [
                        {"role": "user", "content": pair[0]},
                        {"role": "assistant", "content": pair[1]},
                    ],
                    "bucket": "lexical_orth",
                    "variant": r["variant"],
                    "words": word_count(pair[0]) + word_count(pair[1]),
                }
            )
    orth_dev = [r for r in sec_mono + sec_par if 6 <= r["nah_w"] <= 120]
    for r in stratified_pick(orth_dev, val_sft_quotas["lexical_orth"] // 2):
        pair = _make_orth_conversion(r, rng)
        if pair:
            val_sft.append(
                {
                    "messages": [
                        {"role": "user", "content": pair[0]},
                        {"role": "assistant", "content": pair[1]},
                    ],
                    "bucket": "lexical_orth",
                    "variant": r["variant"],
                    "words": word_count(pair[0]) + word_count(pair[1]),
                }
            )
    for i, r in enumerate(stratified_pick(rel_par, val_sft_quotas["religious_mt"])):
        direction = "to_nah" if i % 2 == 0 else "from_nah"
        u, a = _make_mt_prompt(r, direction, rng, cfg.stage2_tag_dropout)
        val_sft.append(
            {
                "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                "bucket": "religious_mt",
                "variant": r["variant"],
                "words": word_count(u) + word_count(a),
            }
        )

    stats = {
        "dev_dedup_total": len(dev_records),
        "dev_after_train_leak_filter": len(clean_dev),
        "val_cpt_examples": len(val_cpt),
        "val_cpt_buckets": dict(Counter(x["bucket"] for x in val_cpt)),
        "val_sft_examples": len(val_sft),
        "val_sft_buckets": dict(Counter(x["bucket"] for x in val_sft)),
    }
    return val_cpt, val_sft, stats


def build_eval_benchmarks(eval_holdout_dir: Path) -> dict[str, list[dict[str, str]]]:
    """Package AmericasNLP 2021 dev + Meta BOUQuET dev/test into one clean JSON for Colab eval."""
    benchmarks: dict[str, list[dict[str, str]]] = {}

    anlp_es_path = eval_holdout_dir / "americasnlp2021" / "dev.es"
    anlp_nah_path = eval_holdout_dir / "americasnlp2021" / "dev.nah"
    if anlp_es_path.exists() and anlp_nah_path.exists():
        es_lines = anlp_es_path.read_text(encoding="utf-8").splitlines()
        nah_lines = anlp_nah_path.read_text(encoding="utf-8").splitlines()
        benchmarks["americasnlp2021_dev_es_to_nah"] = [
            {
                "src": e.strip(),
                "tgt": n.strip(),
                "src_lang": "es",
                "tgt_lang": "nah",
                "variant": "unknown",
            }
            for e, n in zip(es_lines, nah_lines, strict=True)
            if e.strip() and n.strip()
        ]
        benchmarks["americasnlp2021_dev_nah_to_es"] = [
            {
                "src": n.strip(),
                "tgt": e.strip(),
                "src_lang": "nah",
                "tgt_lang": "es",
                "variant": "unknown",
            }
            for e, n in zip(es_lines, nah_lines, strict=True)
            if e.strip() and n.strip()
        ]

    bouquet_base = eval_holdout_dir / "bouquet" / "benchmark_data" / "sentence_level"
    for split in ("dev", "test"):
        split_dir = bouquet_base / split
        if not split_dir.exists():
            continue
        for variant in ("nhe", "azz", "nlv"):
            for other_code, short_lang in (("spa_Latn", "es"), ("eng_Latn", "en")):
                # nah -> other
                p_from = split_dir / f"{variant}_Latn-{other_code}.parquet"
                if p_from.exists():
                    df = pl.read_parquet(p_from)
                    benchmarks[f"bouquet_{split}_{variant}_to_{short_lang}"] = [
                        {
                            "src": str(r["src_text"]).strip(),
                            "tgt": str(r["tgt_text"]).strip(),
                            "src_lang": "nah",
                            "tgt_lang": short_lang,
                            "variant": variant,
                        }
                        for r in df.iter_rows(named=True)
                    ]
                # other -> nah
                p_to = split_dir / f"{other_code}-{variant}_Latn.parquet"
                if p_to.exists():
                    df = pl.read_parquet(p_to)
                    benchmarks[f"bouquet_{split}_{short_lang}_to_{variant}"] = [
                        {
                            "src": str(r["src_text"]).strip(),
                            "tgt": str(r["tgt_text"]).strip(),
                            "src_lang": short_lang,
                            "tgt_lang": "nah",
                            "variant": variant,
                        }
                        for r in df.iter_rows(named=True)
                    ]
    return benchmarks


def build_pivot_es_sources(
    records: list[dict[str, Any]],
    cfg: MixConfig,
) -> list[dict[str, Any]]:
    """Select clean human-Nahuatl `es <-> nah` pairs for lossless ES->EN pivoting on GPU.

    Never synthesizes Nahuatl: only the Spanish side is translated to English so every
    resulting `en <-> nah` example uses 100% authentic human Nahuatl across living variants.
    """
    rng = random.Random(cfg.seed + 303)
    candidates: list[dict[str, Any]] = []
    for r in records:
        if r["other_lang"] != "es" or not r["other_text"]:
            continue
        if r["tier"] not in ("parallel_gold", "parallel_silver"):
            continue
        if is_ui_l10n_source(r["source"]) or is_noisy_spoken_transcript(r):
            continue
        if r["variant"] == "nci":
            continue
        if not (5 <= r["nah_w"] <= 70):
            continue
        # Exclude rows with explicit Bible/religious names, and never pivot raw ebible verses
        if r["true_rel"] and (
            not r["source"].startswith("jw_org_")
            or RELIGIOUS_TEXT_RE.search(f"{r['nah_text']} {r['other_text']}")
        ):
            continue
        candidates.append(r)

    # Exhaust 100% of true secular living variants first (round-robin), then top up from
    # non-preachy living jw_org rows only if budget remains.
    secular_c = [r for r in candidates if not r["true_rel"]]
    soft_c = [r for r in candidates if r["true_rel"]]

    def _round_robin_pick(pool: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
        if limit <= 0 or not pool:
            return []
        by_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_v[r["variant"]].append(r)
        for lst in by_v.values():
            rng.shuffle(lst)
        out_rows: list[dict[str, Any]] = []
        variants = sorted(by_v.keys())
        idx = 0
        while len(out_rows) < limit:
            added = False
            for v in variants:
                if len(out_rows) >= limit:
                    break
                if idx < len(by_v[v]):
                    r = by_v[v][idx]
                    out_rows.append(
                        {
                            "record_id": r["record_id"],
                            "nah_text": r["nah_text"],
                            "es_text": r["other_text"],
                            "variant": r["variant"],
                            "orthography": r["orthography"],
                            "source": r["source"],
                        }
                    )
                    added = True
            if not added:
                break
            idx += 1
        return out_rows

    picked = _round_robin_pick(secular_c, cfg.pivot_es_pairs)
    if len(picked) < cfg.pivot_es_pairs:
        picked.extend(_round_robin_pick(soft_c, cfg.pivot_es_pairs - len(picked)))
    return picked


def build_stage3_rl_prompts(
    records: list[dict[str, Any]],
    cfg: MixConfig,
) -> list[dict[str, Any]]:
    """Build clean held-in living-variant translation prompts for verifiable-reward GRPO/GSPO RL."""
    rng = random.Random(cfg.seed + 404)
    pool = [
        r
        for r in records
        if r["tier"] in ("parallel_gold", "parallel_silver")
        and not r["true_rel"]
        and r["other_text"]
        and r["other_lang"] in ("es", "en")
        and not is_ui_l10n_source(r["source"])
        and not is_noisy_spoken_transcript(r)
        and r["variant"] != "nci"
        and 5 <= r["nah_w"] <= 55
    ]
    by_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pool:
        by_v[r["variant"]].append(r)
    for lst in by_v.values():
        rng.shuffle(lst)

    rl_rows: list[dict[str, Any]] = []
    variants = sorted(by_v.keys())
    idx = 0
    # Weight 65% into-Nahuatl (our highest-leverage RL target!) + 35% from-Nahuatl
    while len(rl_rows) < cfg.stage3_rl_pairs:
        added = False
        for v in variants:
            if len(rl_rows) >= cfg.stage3_rl_pairs:
                break
            if idx < len(by_v[v]):
                r = by_v[v][idx]
                direction = "to_nah" if (len(rl_rows) % 20) < 13 else "from_nah"
                prompt, ref = _make_mt_prompt(r, direction, rng, tag_dropout=0.20)
                rl_rows.append(
                    {
                        "prompt": prompt,
                        "reference": ref,
                        "direction": direction,
                        "src_lang": r["other_lang"] if direction == "to_nah" else "nah",
                        "tgt_lang": "nah" if direction == "to_nah" else r["other_lang"],
                        "variant": r["variant"],
                        "orthography": r["orthography"],
                    }
                )
                added = True
        if not added:
            break
        idx += 1
    rng.shuffle(rl_rows)
    return rl_rows


def build_backtrans_mono_sources(
    records: list[dict[str, Any]],
    holdout_keys: set[str],
    cfg: MixConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract clean living secular monolingual Nahuatl sentences for NAH->ES/EN back-translation.

    Every resulting sentence is 100% authentic human-written living-variant Nahuatl (IDIEZ
    everyday sentences, Zongolica `nlv`, Zacatlán `nhi`, modern `hf_finepdfs_ncx`, `wikipedia_ppl`,
    Tetelcingo `nhg`, etc.) with zero Bible contamination and zero eval-holdout overlap.
    """
    rng = random.Random(cfg.seed + 353)
    seen_keys: set[str] = set(holdout_keys)
    # Exclude sentences already present in parallel training pairs
    for r in records:
        if r["tier"] in ("parallel_gold", "parallel_silver") and r["other_text"]:
            seen_keys.add(str(r["nah_key"]))

    candidates_by_var: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def maybe_add(
        sent: str,
        rec: dict[str, Any],
        *,
        domain_override: str | None = None,
        priority: int = 1,
    ) -> None:
        cleaned = _WS_RE.sub(" ", sent).strip()
        if not cleaned or "..." in cleaned or ".." in cleaned:
            return
        if _DICT_BOILERPLATE_RE.search(cleaned) or IDIEZ_CITATION_RE.search(cleaned):
            return
        if RELIGIOUS_TEXT_RE.search(cleaned) or VERSE_NUM_RE.search(cleaned):
            return
        nw = word_count(cleaned)
        if not (6 <= nw <= 55):
            return
        nk = norm_key(cleaned)
        if nk in seen_keys:
            return
        seen_keys.add(nk)
        v = str(rec["variant"])
        candidates_by_var[v].append(
            {
                "record_id": f"{rec['record_id']}_bt{len(candidates_by_var[v])}",
                "nah_text": cleaned,
                "variant": v,
                "orthography": str(rec["orthography"]),
                "source": str(rec["source"]),
                "domain": domain_override or str(rec["domain"]),
                "nah_w": nw,
                "_priority": priority,
            }
        )

    for r in records:
        if r["tier"] != "cpt_mono" or r["true_rel"]:
            continue
        if r["variant"] not in LIVING_CORE_VARIANTS:
            continue
        if is_ui_l10n_source(r["source"]):
            continue
        src_l = str(r["source"]).lower()
        # Exclude noisy OCR web crawls (madlad400_*_noisy_*) from back-translation targets
        if "noisy" in src_l or src_l.startswith("madlad400_"):
            continue
        if "idiez" in src_l:
            for sent in extract_idiez_everyday_sentences(r["nah_text"]):
                maybe_add(sent, r, domain_override="conversational", priority=0)
            continue
        if is_spoken_transcript_source(src_l):
            if SPOKEN_HESITATION_RE.search(r["nah_text"]):
                # Still salvage clean individual sentences inside longer oral transcripts
                for sent in SENTENCE_SPLIT_RE.split(r["nah_text"]):
                    if not SPOKEN_HESITATION_RE.search(sent):
                        maybe_add(sent, r, domain_override="conversational", priority=0)
            else:
                for sent in SENTENCE_SPLIT_RE.split(r["nah_text"]):
                    maybe_add(sent, r, domain_override="conversational", priority=0)
            continue
        # Modern secular civic / encyclopedic / literary living-variant prose
        is_clean_prose = src_l in ("hf_finepdfs_ncx", "finepdfs_strict_nah") or not r["is_web_pdf"]
        prio = 1 if is_clean_prose else 2
        for sent in SENTENCE_SPLIT_RE.split(r["nah_text"]):
            maybe_add(sent, r, priority=prio)

    # Guarantee all gold everyday/spoken (priority 0: IDIEZ, Zongolica, Zacatlan, Tetelcingo)
    # sentences are included first, then round-robin priority 1/2 across variants.
    gold_everyday: list[dict[str, Any]] = []
    rest_by_var: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v, lst in candidates_by_var.items():
        p0 = [x for x in lst if x["_priority"] == 0]
        p1 = [x for x in lst if x["_priority"] == 1]
        p2 = [x for x in lst if x["_priority"] >= 2]
        rng.shuffle(p0)
        rng.shuffle(p1)
        rng.shuffle(p2)
        gold_everyday.extend(p0)
        rest_by_var[v] = p1 + p2
    rng.shuffle(gold_everyday)

    picked: list[dict[str, Any]] = []
    for item in gold_everyday[: cfg.backtrans_mono_sentences]:
        row = dict(item)
        row.pop("_priority", None)
        picked.append(row)

    variants = sorted(rest_by_var.keys())
    idx = 0
    while len(picked) < cfg.backtrans_mono_sentences:
        added = False
        for v in variants:
            if len(picked) >= cfg.backtrans_mono_sentences:
                break
            if idx < len(rest_by_var[v]):
                row = dict(rest_by_var[v][idx])
                row.pop("_priority", None)
                picked.append(row)
                added = True
        if not added:
            break
        idx += 1

    by_var = Counter(str(x["variant"]) for x in picked)
    by_src = Counter(str(x["source"]) for x in picked)
    stats = {
        "total_sentences": len(picked),
        "total_words": sum(int(x["nah_w"]) for x in picked),
        "by_variant": dict(by_var.most_common(20)),
        "top_sources": dict(by_src.most_common(15)),
    }
    return picked, stats


def materialize_qwen35_bundle(
    release_dir: Path,
    eval_holdout_dir: Path,
    output_dir: Path,
    cfg: MixConfig | None = None,
) -> dict[str, Any]:
    """End-to-end build of Mix v3 (Stage-1/1B CPT, Stage-2 SFT, Pivot, Backtrans, RL, Val)."""
    config = cfg or MixConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_and_dedup_split(release_dir / "data" / "train.parquet")
    dev_records = load_and_dedup_split(release_dir / "data" / "dev.parquet")

    benchmarks = build_eval_benchmarks(eval_holdout_dir)
    # Build exact holdout key set to enforce 0 eval leakage as a hard runtime invariant
    holdout_keys: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            if r["src_lang"] == "nah":
                holdout_keys.add(norm_key(r["src"]))
            if r["tgt_lang"] == "nah":
                holdout_keys.add(norm_key(r["tgt"]))

    train_before = len(train_records)
    train_records = [r for r in train_records if r["nah_key"] not in holdout_keys]
    train_leak_removed = train_before - len(train_records)

    train_nah_keys = {r["nah_key"] for r in train_records}

    stage1, s1_stats = build_stage1_cpt(train_records, config)
    stage1b, s1b_stats = build_stage1b_secular_anneal(train_records, config)
    stage2, s2_stats = build_stage2_sft(train_records, config)
    pivot_es = build_pivot_es_sources(train_records, config)
    backtrans_mono, bt_stats = build_backtrans_mono_sources(train_records, holdout_keys, config)
    rl_prompts = build_stage3_rl_prompts(train_records, config)
    val_cpt, val_sft, val_stats = build_validation_splits(dev_records, train_nah_keys, config)

    pl.DataFrame(stage1).write_parquet(output_dir / "stage1_cpt.parquet")
    if stage1b:
        pl.DataFrame(stage1b).write_parquet(output_dir / "stage1b_secular_anneal.parquet")
    pl.DataFrame(stage2).write_parquet(output_dir / "stage2_sft.parquet")
    if pivot_es:
        pl.DataFrame(pivot_es).write_parquet(output_dir / "pivot_es_source.parquet")
    if backtrans_mono:
        pl.DataFrame(backtrans_mono).write_parquet(output_dir / "backtrans_mono_source.parquet")
    if rl_prompts:
        pl.DataFrame(rl_prompts).write_parquet(output_dir / "stage3_rl_prompts.parquet")
    pl.DataFrame(val_cpt).write_parquet(output_dir / "val_cpt.parquet")
    pl.DataFrame(val_sft).write_parquet(output_dir / "val_sft.parquet")
    (output_dir / "eval_benchmarks.json").write_text(
        json.dumps(benchmarks, ensure_ascii=False),
        encoding="utf-8",
    )

    manifest: dict[str, Any] = {
        "mix_version": "v3",
        "release_dir": str(release_dir),
        "train_dedup_records": len(train_records),
        "holdout_leak_removed_from_train": train_leak_removed,
        "stage1_cpt": s1_stats,
        "stage1b_secular_anneal": s1b_stats,
        "stage2_sft": s2_stats,
        "pivot_es_source_rows": len(pivot_es),
        "backtrans_mono_source": bt_stats,
        "stage3_rl_prompt_rows": len(rl_prompts),
        "validation": val_stats,
        "benchmarks": {k: len(v) for k, v in benchmarks.items()},
    }
    (output_dir / "mix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    """CLI entrypoint to build the Qwen3.5-4B training bundle locally."""
    import argparse

    parser = argparse.ArgumentParser(description="Build Qwen3.5-4B Tlahtolli training bundle.")
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path("data/releases/v2.1_research_all"),
    )
    parser.add_argument(
        "--eval-holdout-dir",
        type=Path,
        default=Path("data/eval_holdout"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/training/qwen35_4b_v21"),
    )
    args = parser.parse_args()
    manifest = materialize_qwen35_bundle(args.release_dir, args.eval_holdout_dir, args.output_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
