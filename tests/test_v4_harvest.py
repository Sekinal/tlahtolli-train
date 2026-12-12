"""CPU checks for extraction and the boundary between GPU scoring and ingestion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tlahtolli_train.v4_corpus_audit_and_align import (
    assign_books,
    audit_status,
    book_status,
    finalize,
    link_keys,
    read_jsonl,
    write_jsonl,
)
from tlahtolli_train.v4_pdf_extract import columns, digest, language, sentences, variant_hint

if TYPE_CHECKING:
    from pathlib import Path

    from tlahtolli_train.v4_pdf_extract import Row


def test_layout_and_wrapping() -> None:
    lines = [
        "L  os primeros rayos del sol acla-",
        "raban todos los hogares.",
        " " * 39 + "P    eua tonaltontiuj",
        "El pueblo de Cuetzalan".ljust(43) + "kalimej itech neyin",
        "en la Sierra de Puebla".ljust(43) + "uan itech in altepet",
        "entre verdes montañas.".ljust(43) + "xolal Cuetzalteco.",
        "22",
    ]
    left, right = columns(lines)
    assert sentences(left, set()) == [
        "Los primeros rayos del sol aclaraban todos los hogares.",
        "El pueblo de Cuetzalan en la Sierra de Puebla entre verdes montañas.",
    ]
    assert sentences(right, set())[0].startswith("Peua tonaltontiuj")
    assert not sentences(["67", "ÍNDICE", "Prefacio ........ 97", "ISBN: 1234"], set())


def test_filter_and_variant() -> None:
    assert language("Es un lugar con encanto, rodeado de montañas.") == "es"
    assert language("In altepet chiutok ika maseual xolalmej totonakos uan nauas.") == "nah"
    assert not language("This is a study of the languages of the Americas.")
    assert variant_hint("v21_unam_iih_books/cantares.pdf") == "nci"
    assert variant_hint("2024_Milpa-Alta.pdf") == "nhn"
    assert variant_hint("Cuentos de la Huasteca.pdf") == "nhe"
    assert variant_hint("v21_modern_pdfs/unknown.pdf") == "unknown"


def test_conservative_audit() -> None:
    row: Row = {
        "truncated": False,
        "src_lang": "nah",
        "tgt_lang": "es",
        "src": "x",
        "tgt": "y",
        "qe_fwd": -3.0,
        "qe_rev": -2.0,
        "len_ratio": 0.1,
        "cosine": 0.2,
        "variant": "azz",
        "tier": "parallel_silver",
        "origin": "train",
        "human_verified": False,
    }
    assert audit_status(row, rare=False) == "noisy_drop"
    assert audit_status(row, rare=True) == "borderline"
    for k, v in {
        "origin": "unam.jsonl",
        "tier": "parallel_gold",
        "truncated": True,
        "human_verified": True,
        "qe_rev": 1.0,
        "tgt_lang": "fr",
    }.items():
        assert audit_status({**row, k: v}, rare=False) == "borderline"


@pytest.mark.parametrize("n", [1, 8])
def test_shards_and_merged_exclusions(tmp_path: Path, n: int) -> None:
    docs: list[Row] = [
        {"doc_id": i, "es_sents": ["a"] * (i + 1), "nah_sents": ["b"]} for i in range(25)
    ]
    shards = assign_books(docs, n)
    assert sorted(d["doc_id"] for s in shards for d in s) == list(range(25))
    row: Row = {
        "src": "El pueblo de la sierra.",
        "tgt": "In altepet chiutok ika maseual.",
        "components": ["El pueblo", "de la sierra.", "In altepet chiutok ika maseual."],
        "qe_fwd": 2.0,
        "qe_rev": 2.0,
        "src_pages": [1, 2],
        "tgt_pages": [3],
        "margin": 1.3,
        "src_span": [0, 2],
        "len_ratio": 0.8,
        "cosine": 0.95,
        "truncated": False,
    }
    assert digest("de la sierra") in link_keys(row)
    assert digest("El pueblo de la sierra") in link_keys(row)
    assert book_status(row, 1.12, 0.85, 1.0) == "accepted"
    assert book_status({**row, "qe_fwd": -1}, 1.12, 0.85, 1.0) == "review"
    parts = [tmp_path / f"{i}.jsonl" for i in range(n)]
    for i, path in enumerate(parts):
        finalize(parts, tmp_path)
        assert not (tmp_path / "accepted.jsonl").exists()
        write_jsonl(
            path,
            [
                {
                    **row,
                    "doc_id": i,
                    "status": "accepted" if i == n - 1 else "review",
                    "fingerprints": [k.hex() for k in link_keys(row)],
                }
            ],
        )
    finalize(parts, tmp_path)
    assert [r["doc_id"] for r in read_jsonl(tmp_path / "accepted.jsonl")] == [n - 1]
    assert not read_jsonl(tmp_path / "review.jsonl")
