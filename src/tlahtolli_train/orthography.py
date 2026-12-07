"""Nahuatl orthography normalization, detection, conversion, and dedup keys.

Design philosophy
-----------------
- Input robustness: read ALL orthographies (INALI, SEP, ACK/IDIEZ, Traditional/folk).
- Canonical internal backbone: INALI phonemic (`k, kw, w, s, ts, tl, ch, h`).
- Saltillo preservation: NEVER strip `h`/`j` saltillos when converting between modern
  standards—dropping saltillos destroys plural and preterite grammar.
- Cross-orthography deduplication: fold spelling conventions into a canonical phonemic
  skeleton so `cualli`, `kwalli`, `kwali`, and `kuali` collide as near-duplicates.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum

import ftfy


class Orthography(StrEnum):
    INALI = "inali"
    SEP = "sep"
    ACK = "ack"
    TRADITIONAL = "traditional"
    MIXED = "mixed"
    UNKNOWN = "unknown"


_WHITESPACE_RE = re.compile(r"\s+")
_SALTILLO_GLYPHS_RE = re.compile(r"[Ꞌꞌʼʔ]")

# Diagnostic patterns for orthography detection (evaluated case-insensitively on tokens).
_MACRON_RE = re.compile(r"[āēīōĀĒĪŌ]")
_ACK_TRAD_RE = re.compile(
    r"(?:qu[ei]|hu[aeio]|cu[aeio]|(?:^|[aeio])uh\b|tz|z|c[ei])", re.IGNORECASE
)
_INALI_CORE_RE = re.compile(
    r"(?:\b|[^a-z])(?:[a-z]*(?:kw|ts|w[aeio]|[aeio]w|k)[a-z]*)", re.IGNORECASE
)
# Saltillo as `h` (not preceded by `c`, not followed by `u` as in `hu`)
_INALI_H_SALTILLO_RE = re.compile(r"(?<=[aeioāēīō])h(?![u])", re.IGNORECASE)
# Saltillo as `j` (post-vocalic coda/intervocalic `j` in SEP, e.g. ijkuak, tlajtolli, tekitij)
_SEP_J_SALTILLO_RE = re.compile(r"(?<=[aeio])j(?=[bcdfghklmnpqrstvwxyz]|\b)", re.IGNORECASE)

_MACRON_TRANS = str.maketrans("āēīōĀĒĪŌ", "aeioAEIO")

# Token-level regex helpers for Traditional/ACK -> INALI conversion.
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōꞋꞌʼʔ']+")


@dataclass(frozen=True, slots=True)
class OrthographyReport:
    """Detected orthography and diagnostic counts for a text span."""

    orthography: Orthography
    has_macrons: bool
    ack_trad_hits: int
    phonemic_hits: int
    inali_h_hits: int
    sep_j_hits: int


def normalize_text(text: str) -> str:
    """Repair mojibake, normalize to Unicode NFC, and collapse whitespace (idempotent)."""
    current = text
    for _ in range(3):
        repaired = ftfy.fix_text(current)
        normalized = unicodedata.normalize("NFC", repaired)
        collapsed = _WHITESPACE_RE.sub(" ", normalized).strip()
        if collapsed == current:
            return collapsed
        current = collapsed
    return current


def strip_macrons(text: str) -> str:
    """Remove Nahuatl vowel-length macrons while preserving other diacritics."""
    return text.translate(_MACRON_TRANS)


def detect_orthography(text: str) -> OrthographyReport:
    """Classify the orthographic convention used in a Nahuatl text snippet."""
    cleaned = normalize_text(text)
    has_macrons = bool(_MACRON_RE.search(cleaned))
    ack_trad_hits = len(_ACK_TRAD_RE.findall(cleaned))
    phonemic_hits = len(_INALI_CORE_RE.findall(cleaned))
    inali_h_hits = len(_INALI_H_SALTILLO_RE.findall(cleaned))
    sep_j_hits = len(_SEP_J_SALTILLO_RE.findall(cleaned))

    if ack_trad_hits > 0 and phonemic_hits > 0:
        detected = Orthography.MIXED
    elif ack_trad_hits > 0 or has_macrons:
        detected = Orthography.ACK if (has_macrons or inali_h_hits > 0) else Orthography.TRADITIONAL
    elif sep_j_hits > 0 and inali_h_hits > 0:
        detected = Orthography.MIXED
    elif sep_j_hits > 0:
        detected = Orthography.SEP
    elif phonemic_hits > 0 or inali_h_hits > 0:
        detected = Orthography.INALI
    else:
        detected = Orthography.UNKNOWN

    return OrthographyReport(
        orthography=detected,
        has_macrons=has_macrons,
        ack_trad_hits=ack_trad_hits,
        phonemic_hits=phonemic_hits,
        inali_h_hits=inali_h_hits,
        sep_j_hits=sep_j_hits,
    )


def inali_to_sep(text: str) -> str:
    """Convert canonical INALI text to SEP by mapping post-vocalic saltillo `h` -> `j`.

    Preserves `ch` intact and leaves word-initial Spanish loanword `h` (e.g., `hora`,
    `hermano`) untouched so only genuine Nahuatl post-vocalic saltillos become `j`.
    """
    return re.sub(
        r"(?<=[aeioAEIOāēīōĀĒĪŌ])([hH])(?![uU])",
        lambda m: "J" if m.group(1) == "H" else "j",
        text,
    )


def sep_to_inali(text: str) -> str:
    """Convert canonical SEP text to INALI by mapping post-vocalic saltillo `j` -> `h`."""
    return re.sub(
        r"(?<=[aeioAEIOāēīōĀĒĪŌ])([jJ])(?=[bcdfghklmnpqrstvwxyzBCDFGHKLMNPQRSTVWXYZ]|u[aeioAEIO]|\b)",
        lambda m: "H" if m.group(1) == "J" else "h",
        text,
    )


def _match_case(template: str, replacement: str) -> str:
    if template.isupper():
        return replacement.upper()
    if template and template[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _protect_ch(m: re.Match[str]) -> str:
    c, h = m.group(1), m.group(2)
    if c.isupper() and h.isupper():
        return "\x03"
    if c.isupper():
        return "\x02"
    return "\x01"


def _traditional_word_to_inali(word: str, *, keep_macrons: bool = False) -> str:
    """Convert a single Traditional/ACK/SEP Nahuatl token into canonical INALI.

    Rules follow standard Nahuatl grapheme-to-phoneme correspondences while keeping
    `ch` and `tl` strictly intact (including ALL-CAPS `CH`).
    """
    if not keep_macrons:
        word = strip_macrons(word)

    # Normalize Unicode saltillo glyphs and word-internal apostrophe saltillos to `h`.
    word = _SALTILLO_GLYPHS_RE.sub("h", word)
    word = re.sub(r"(?<=[aeioAEIOāēīōĀĒĪŌ])'(?=[a-zA-Z]|$)", "h", word)

    # Convert SEP post-vocalic saltillo `j` before glide `u`+V (e.g. `yejuantin` -> `yehwantin`)
    # directly so the subsequent Traditional `hu`+V -> `w` rule never eats the saltillo `h`!
    word = re.sub(
        r"(?<=[aeioAEIOāēīōĀĒĪŌ])([jJ])([uU])(?=[aeioAEIOāēīōĀĒĪŌ])",
        lambda m: _match_case(m.group(1), "h") + _match_case(m.group(2), "w"),
        word,
    )

    # Convert remaining SEP post-vocalic saltillo `j` -> `h`.
    word = re.sub(
        r"(?<=[aeioAEIOāēīōĀĒĪŌ])([jJ])(?=[bcdfghklmnpqrstvwxyzBCDFGHKLMNPQRSTVWXYZ]|$)",
        lambda m: _match_case(m.group(1), "h"),
        word,
    )

    # Protect `ch` / `Ch` / `CH` using sentinels so `c` rules never corrupt it.
    word = re.sub(r"([cC])([hH])", _protect_ch, word)

    # Labiovelars & glides: `cu`+V -> `kw`, colonial `qu`+[ao] -> `kw`, `hu`+V -> `w`,
    # `uh`+(C|$) -> `w`, `uc`+(C|$) -> `kw`
    word = re.sub(
        r"(cu)(?=[aeioāēīō])", lambda m: _match_case(m.group(1), "kw"), word, flags=re.IGNORECASE
    )
    word = re.sub(
        r"(qu)(?=[aoāō])", lambda m: _match_case(m.group(1), "kw"), word, flags=re.IGNORECASE
    )
    word = re.sub(
        r"(hu)(?=[aeioāēīō])", lambda m: _match_case(m.group(1), "w"), word, flags=re.IGNORECASE
    )
    word = re.sub(
        r"(uh)(?=[bcdfghklmnpqrstvwxyz\x01\x02\x03]|$)",
        lambda m: _match_case(m.group(1), "w"),
        word,
        flags=re.IGNORECASE,
    )
    word = re.sub(
        r"(uc)(?=[bcdfghklmnpqrstvwxyz\x01\x02\x03]|$)",
        lambda m: _match_case(m.group(1), "kw"),
        word,
        flags=re.IGNORECASE,
    )

    # Velar /k/: `qu` before e/i -> `k`, remaining `c` before e/i -> `s`, other `c` -> `k`
    word = re.sub(
        r"(qu)(?=[eiēī])", lambda m: _match_case(m.group(1), "k"), word, flags=re.IGNORECASE
    )
    word = re.sub(
        r"(c)(?=[eiēī])", lambda m: _match_case(m.group(1), "s"), word, flags=re.IGNORECASE
    )
    word = re.sub(r"(c)", lambda m: _match_case(m.group(1), "k"), word, flags=re.IGNORECASE)

    # Sibilants & affricates: `tz` -> `ts`, `z` -> `s`
    word = re.sub(r"(tz)", lambda m: _match_case(m.group(1), "ts"), word, flags=re.IGNORECASE)
    word = re.sub(r"(z)", lambda m: _match_case(m.group(1), "s"), word, flags=re.IGNORECASE)

    # Restore protected `ch` / `Ch` / `CH`
    return word.replace("\x01", "ch").replace("\x02", "Ch").replace("\x03", "CH")


def to_inali(text: str, *, keep_macrons: bool = False) -> str:
    """Convert Traditional, ACK, or SEP Nahuatl text into canonical INALI (idempotent)."""
    current = normalize_text(text)
    for _ in range(3):
        converted = _WORD_RE.sub(
            lambda m: _traditional_word_to_inali(m.group(0), keep_macrons=keep_macrons),
            current,
        )
        if converted == current:
            return converted
        current = converted
    return current


def convert_orthography(
    text: str,
    target: Orthography,
    *,
    keep_macrons: bool = False,
) -> str:
    """Convert Nahuatl text to a requested target orthography (`INALI` or `SEP`).

    Raises ValueError for non-deterministic target orthographies (e.g., `ACK` requires
    etymological vowel-length dictionaries that cannot be inferred from unmarked text).
    """
    if target == Orthography.INALI:
        return to_inali(text, keep_macrons=keep_macrons)
    if target == Orthography.SEP:
        return inali_to_sep(to_inali(text, keep_macrons=keep_macrons))
    msg = (
        f"Deterministic conversion to {target.value!r} is not supported without a lexicon; "
        "supported deterministic targets are 'inali' and 'sep'."
    )
    raise ValueError(msg)


def to_inali_norm(text: str) -> str:
    """Single source of truth for INALI-normalized evaluation & RL reward comparison."""
    return to_inali(text, keep_macrons=False).lower()


def dedup_key(text: str) -> str:
    """Return a cross-orthography canonical skeleton for exact/near deduplication.

    Folds case, accents/diacritics, punctuation, macrons, orthography (ACK/SEP/INALI),
    `ku+V`~`kw+V`, `u+V`~`w+V`, and geminate `ll`~`l` so spelling variants like `cualli`,
    `kwalli`, `kwali`, `kuali`, `náhuatl`, and `nahuatl` collide cleanly.
    """
    inali = to_inali(text, keep_macrons=False).lower()
    # Strip combining diacritics (e.g. á->a, ó->o, ñ->n) before non-ASCII removal
    inali = "".join(
        ch for ch in unicodedata.normalize("NFKD", inali) if unicodedata.category(ch) != "Mn"
    )
    # Fold SEP `ku`+vowel / `u`+vowel glides and dialectal `ll`~`l` gemination
    inali = re.sub(r"ku(?=[aeio])", "kw", inali)
    inali = re.sub(r"(?<![k])u(?=[aeio])", "w", inali)
    inali = re.sub(r"l{2,}", "l", inali)
    # Strip punctuation and normalize spacing
    alnum = re.sub(r"[^a-z0-9\s]", " ", inali)
    return _WHITESPACE_RE.sub(" ", alnum).strip()
