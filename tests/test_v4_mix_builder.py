"""CPU-only integration tests for both sides of the v4 scoring boundary."""

from __future__ import annotations

import csv
import json
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import polars as pl
import pytest

from tlahtolli_train import v4_mix_builder as builder
from tlahtolli_train.qwen35_4b_think_coldstart import read_pairs
from tlahtolli_train.v4_corpus_audit_and_align import read_jsonl, write_jsonl
from tlahtolli_train.v4_pdf_extract import file_hash

if TYPE_CHECKING:
    from pathlib import Path

    from tlahtolli_train.leakguard_v4 import LeakGuardV4
    from tlahtolli_train.v4_pdf_extract import Row

ES = "El pueblo de la sierra se encuentra entre las montañas."
NAH = "In altepet chiutok ika maseual xolalmej totonakos uan nauas."
BENCH_ES = "Las flores del jardín de mi abuela crecen en la primavera."
BENCH_NAH = "Naman nikchiwa se yankuik tlapohuali ipan altepetl."
CONTRAST = "Nochi tecme huan totome nojquía motlascamatiyayaj ininhuaya nopa sapome."


@pytest.fixture
def exclusions(tmp_path: Path) -> list[str]:
    bench, contrast = tmp_path / "bench.json", tmp_path / "key.jsonl"
    builder.write_summary(
        bench, {f"nhe_{s}_es": [{"src": BENCH_ES, "tgt": BENCH_NAH}] for s in ("dev", "test")}
    )
    write_jsonl(
        contrast,
        [
            {
                k: {"es_text": "Un contraste reservado para evaluación.", "nah_text": CONTRAST}
                for k in ("reference", "same_es_row", "changed_es_row")
            }
        ],
    )
    return ["--benchmarks", str(bench), "--contrasts-key", str(contrast)]


@pytest.fixture
def guard(tmp_path: Path, exclusions: list[str]) -> LeakGuardV4:
    return builder.load_guard(tmp_path / "bench.json", tmp_path / "key.jsonl")


def test_crispin_strict_projection_and_filters(tmp_path: Path, guard: LeakGuardV4) -> None:
    sheet = tmp_path / "sheet.csv"
    header = ["Claude Tlahtoltlanextilli", "Coyotlahtolli", "LLM", "Nahuatlahtolli"]

    def extract(poison: str) -> tuple[pl.DataFrame, dict[str, int]]:
        with sheet.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows([["Title"], ["Crispin"], header, header])
            for es, nah in [
                ("  " + ES.replace(" ", "  \n"), NAH + "  "),
                (ES.upper(), NAH.rstrip(".")),
                ("", NAH),
                (ES, ""),
                ("short", NAH),
                (ES, "n" * 11),
                ("s" * 43, "n" * 12),
                ("s" * 12, "n" * 43),
                ("s" * 42, "n" * 12),
                (BENCH_ES, NAH),
                (ES, CONTRAST),
            ]:
                writer.writerow([poison, es, poison, nah])
        return builder.extract_crispin(sheet, guard)

    frame, counts = extract("Claude output never belongs here")
    altered, other_counts = extract(BENCH_ES)
    assert frame.equals(altered)
    assert (
        counts
        == other_counts
        == {"kept": 2, "empty": 2, "tiny": 2, "length_ratio": 2, "duplicate": 1, "leaked": 2}
    )
    assert frame.select("src_text", "tgt_text").rows() == [(ES, NAH), ("s" * 42, "n" * 12)]
    assert frame.schema == builder.PAIR_SCHEMA
    assert not frame["is_synthetic"].any()
    assert frame["variant"].to_list() == ["nhe", "nhe"]
    assert frame["record_id"].n_unique() == 2


@pytest.mark.parametrize(
    "header",
    [
        "Nahuatlahtolli,Claude Tlahtoltlanextilli",
        "Nahuatlahtolli,Coyotlahtolli,Coyotlahtolli",
    ],
)
def test_no_llm_fallback(tmp_path: Path, guard: LeakGuardV4, header: str) -> None:
    sheet = tmp_path / "bad.csv"
    sheet.write_text(header + "\n" + NAH + "," + ES)
    with pytest.raises(ValueError, match="header"):
        builder.extract_crispin(sheet, guard)


def test_tier_s_layout_page_alignment_and_staging(
    tmp_path: Path, exclusions: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "harvest"
    root.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in builder.BOOKS:
        (raw / name).touch()
    sheet = raw / "sheet.csv"
    sheet.write_text(f"Nahuatlahtolli,Coyotlahtolli\n{NAH},{ES}\n{NAH},Otro texto muy distinto.")
    profile = root / builder.PARALLEL
    pl.DataFrame(
        [{"src_text": NAH, "src_lang": "nah", "tgt_text": ES, "tgt_lang": "es"}],
        schema=builder.PAIR_SCHEMA,
    ).write_parquet(profile)

    # Only stub Poppler and language model fitting. Exercise the real layout and language helpers.
    def poppler(command: list[str], **kwargs: object) -> SimpleNamespace:
        assert command[0] == "pdftotext"
        assert command[-2].endswith(builder.BOOKS)
        return SimpleNamespace(stdout=f"{BENCH_ES}\n\n{ES}\f{NAH}\n\n{BENCH_NAH}\f".encode())

    monkeypatch.setattr(builder.pdf.subprocess, "run", poppler)
    monkeypatch.setattr(builder.pdf, "fit_profiles", lambda _: {})
    monkeypatch.setattr(builder.pdf, "plausible", lambda *_: True)
    builder.main(
        [
            "extract-extra",
            "--pdf-dir",
            str(raw),
            "--csv",
            str(sheet),
            "--profile-parquet",
            str(profile),
            "--output-dir",
            str(root),
            *exclusions,
        ]
    )
    docs = read_jsonl(root / builder.EXTRA_BOOKS)
    assert len(docs) == 3
    for doc, name, variant in zip(docs, builder.BOOKS, ("nhe", "azz", "nhe"), strict=True):
        assert doc == {
            "doc_id": "tier_s_fresh/" + name,
            "variant_hint": variant,
            "pages": 2,
            "es_sents": [ES],
            "nah_sents": [NAH],
            "es_pages": [1],
            "nah_pages": [2],
        }
    assert pl.read_parquet_schema(root / builder.EXTRA_PAIRS) == pl.read_parquet_schema(profile)
    write_jsonl(root / builder.DOCS, [])
    idx = root / "v21_keys.parquet"
    pl.DataFrame(schema={"key": pl.Binary}).write_parquet(idx)
    builder.write_summary(root / "v21_keys.meta.json", {"sha256": file_hash(idx)})
    builder.write_summary(
        root / "harvest_summary.json",
        {
            "benchmark_sha256": file_hash(tmp_path / "bench.json"),
            "contrast_sha256": file_hash(tmp_path / "key.jsonl"),
            "v21_keys_sha256": file_hash(idx),
            "parallel": {"sha256": file_hash(profile)},
            "books": {"sha256": file_hash(root / builder.DOCS)},
        },
    )
    out = tmp_path / "scoring"
    command = [
        "stage-extra",
        "--harvest-dir",
        str(root),
        "--output-dir",
        str(out),
        "--only-new",
        *exclusions,
    ]
    builder.main(command)
    summary = json.loads((out / "harvest_summary.json").read_text())
    assert summary["parallel"] == {"rows": 1, "sha256": file_hash(out / builder.PARALLEL)}
    assert summary["books"] == {"kept": 3, "sha256": file_hash(out / builder.DOCS)}
    assert pl.read_parquet(out / builder.PARALLEL)["src_text"].item() == "Otro texto muy distinto."
    assert pl.read_parquet(profile)["src_text"].item() == NAH
    idx.write_bytes(b"changed")
    with pytest.raises(ValueError, match="exclusion"):
        builder.main(command)


@pytest.mark.parametrize(
    ("variant", "conf", "expected"),
    [
        ("unknown", 0.84, "unknown"),
        (None, 0.85, "azz"),
        ("", 0.86, "azz"),
        ("unknown", 0.86, "azz"),
        ("nhe", 1.0, "nhe"),
        ("nci", 0.99, "nci"),
        (None, math.nan, "unknown"),
        ("", None, "unknown"),
    ],
)
def test_variant_promotion(variant: str | None, conf: float | None, expected: str) -> None:
    row = builder.promote_variant(
        {"variant": variant, "pred_variant": "azz", "pred_variant_conf": conf}
    )
    assert row["variant"] == expected
    assert (row.get("variant_source") == "variant_id_4b") == (expected == "azz")


@pytest.mark.parametrize(
    ("bucket", "qe", "emb", "variant", "reason"),
    [
        ("clean_gold", 0.72, 0.55, "nci", ""),
        ("clean_gold", 0.719, 0.9, "azz", "gold_threshold"),
        ("clean_gold", 0.85, 0.549, "nhe", "gold_threshold"),
        ("borderline", 0.65, 0.55, "nhe", ""),
        ("borderline", 0.649, 0.75, "nhe", "borderline_threshold"),
        ("borderline", 0.88, 0.549, "nhe", "borderline_threshold"),
        ("borderline", 0.99, 0.99, "nci", "not_living"),
        ("borderline", 0.99, 0.99, "unknown", "not_living"),
        ("clean_gold", 0.54, 0.9, "nhe", "noisy_drop"),
        ("borderline", 0.95, 0.39, "nhe", "noisy_drop"),
        ("noisy_drop", 1.0, 1.0, "nhe", "noisy_drop"),
        ("accepted", 0.8, 0.62, "nhe", ""),
        ("accepted", 0.799, 1.0, "nhe", "book_threshold"),
        ("accepted", 1.0, 0.619, "nhe", "book_threshold"),
        ("accepted", math.inf, 0.99, "nhe", "invalid_score"),
        ("clean_gold", 1.0, math.nan, "azz", "invalid_score"),
    ],
)
def test_thresholds(bucket: str, qe: float, emb: float, variant: str, reason: str) -> None:
    row = {"qe_score": qe, "emb_cos": emb, "variant": variant}
    assert builder.reject_reason(row, bucket, bucket == "accepted", builder.Thresholds()) == reason


def test_assemble_native_and_exported_scores(
    tmp_path: Path, exclusions: list[str], guard: LeakGuardV4
) -> None:
    base = tmp_path / "stage2_sft.parquet"
    old_nah = NAH + " ipan altepetl itech inin altepetl."
    old_es = ES + " El sol ya se esconde."
    pl.DataFrame(
        [
            {
                "messages": [
                    {"role": "user", "content": "Traduce al náhuatl:\n" + old_es},
                    {"role": "assistant", "content": old_nah},
                ],
                "variant": "azz",
                "task": "mt_gold_to_nah",
                "words": 30,
            }
        ],
        schema=builder.SFT_SCHEMA,
    ).write_parquet(base)
    native, exported = tmp_path / "native.parquet", tmp_path / "exported.parquet"
    first: Row = {
        "src_lang": "nah",
        "tgt_lang": "es",
        "src_text": NAH,
        "tgt_text": ES,
        "variant": "nhe",
        "pred_variant": "azz",
        "pred_variant_conf": 0.99,
        "source": "audit",
        "audit_status": "clean_gold",
        "cosine": 0.65,
        "qe_bi": 1.2,
        "is_synthetic": False,
    }
    pl.DataFrame(
        [
            first,
            {**first, "is_synthetic": True, "src_text": NAH + " synthetic"},
            {**first, "src_text": CONTRAST},
            {**first, "tgt_text": BENCH_ES},
            {**first, "src_text": BENCH_NAH.replace("nikchiwa", "nikchiwe")},
            {**first, "src_text": old_nah, "tgt_text": old_es, "variant": "azz"},
        ]
    ).write_parquet(native)
    new_nah = NAH + " inin kalmej itech neyin."
    new_es = ES + " La gente se reúne."
    second: Row = {
        "src_text": new_es,
        "tgt_text": new_nah,
        "src_lang": "es",
        "tgt_lang": "nah",
        "source": "crispin",
        "variant": None,
        "pred_variant": "nhe",
        "pred_variant_conf": 0.86,
        "audit_bucket": "borderline",
        "qe_score": 0.65,
        "emb_cos": 0.55,
    }
    pl.DataFrame(
        [second, {**second, "pred_variant_conf": 0.84}],
        schema_overrides={"qe_score": pl.Float32, "emb_cos": pl.Float32},
    ).write_parquet(exported)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    book: Row = {
        "doc_id": "fresh",
        "src": ES + " Llegan las lluvias.",
        "tgt": NAH + " uan in altepet.",
        "status": "accepted",
        "qe_bi": 1.35,
        "cosine": 0.92,
        "variant": "unknown",
        "pred_variant": "azz",
        "pred_variant_conf": 0.86,
    }
    write_jsonl(
        a,
        [
            book,
            {**book, "status": "review"},
            {**book, "src": ES.upper(), "tgt": NAH[:-1]},
            {**book, "src": ES + " Otra frase", "components": [CONTRAST, ES]},
        ],
    )
    write_jsonl(
        b,
        [
            {
                "src": ES + " Más",
                "tgt": NAH + " san",
                "status": "accepted",
                "qe_score": 0.79,
                "emb_cos": 0.8,
                "variant": "nhe",
            }
        ],
    )
    output = tmp_path / "v4"
    command = [
        "assemble",
        "--audit-parquets",
        str(native),
        str(exported),
        "--aligned-jsonls",
        str(a),
        str(b),
        "--base-sft-parquet",
        str(base),
        "--output-dir",
        str(output),
        *exclusions,
    ]
    builder.main(command)
    sft = pl.read_parquet(output / builder.SFT)
    rl = pl.read_parquet(output / builder.RL)
    manifest = json.loads((output / builder.MANIFEST).read_text())
    assert manifest["rejected"] == {
        "leaked": 4,
        "synthetic": 1,
        "duplicate": 1,
        "book_threshold": 1,
        "unaccepted": 1,
        "not_living": 1,
    }
    assert manifest["leaks"] == 0
    assert manifest["by_bucket"] == {"clean_gold": 2, "borderline": 1, "accepted": 1}
    assert manifest["by_source"] == {"audit": 2, "crispin": 1, "fresh": 1}
    assert manifest["by_variant"] == {"nhe": 2, "azz": 2}
    assert manifest["by_direction"] == {"to_nah": 4, "from_nah": 4}
    assert manifest["by_language_pair"] == {"es->nah": 4, "nah->es": 4}
    assert manifest["variant_id_4b_promotions"] == 2
    assert manifest["promotions"]["variant_source"] == "variant_id_4b"
    assert len(manifest["promotions"]["sft_indices"]) == 4
    assert len(manifest["promotions"]["rl_indices"]) == 2
    assert sft.schema == pl.read_parquet_schema(base)
    assert sft.height == 8
    expected = {(NAH, ES), (old_nah, old_es), (new_nah, new_es), (book["tgt"], book["src"])}
    actual: set[tuple[str, str]] = set()
    for i, row in enumerate(sft.iter_rows(named=True)):
        user, assistant = row["messages"]
        assert (user["role"], assistant["role"]) == ("user", "assistant")
        prompt, answer = user["content"], assistant["content"]
        src = prompt.partition("\n")[2]
        assert row["words"] == len(prompt.split()) + len(answer.split())
        assert not guard.is_pair_leaked(src, answer)[0]
        assert (i in manifest["promotions"]["sft_indices"]) == (
            new_nah in (src, answer) or book["tgt"] in (src, answer)
        )
        actual.add((src, answer))
    assert actual == expected | {(es, nah) for nah, es in expected}
    assert rl.height == 2
    assert rl.schema == builder.RL_SCHEMA
    assert set(rl["reference"]) == {new_nah, book["tgt"]}
    assert len(read_pairs(output / builder.SFT, "stage2", set())) == 6
    assert len(read_pairs(output / builder.RL, "living", set())) == 2
    builder.main([*command, "--book-qe", "0.79"])
    assert pl.read_parquet(output / builder.SFT).height == 10
    builder.main([*command, "--gold-qe", "4", "--borderline-qe", "4", "--book-qe", "4"])
    assert pl.read_parquet(output / builder.SFT).schema == builder.SFT_SCHEMA
    assert pl.read_parquet(output / builder.RL).schema == builder.RL_SCHEMA
    assert pl.read_parquet(output / builder.SFT).is_empty()


def test_final_check_blocks_serialized_leak(guard: LeakGuardV4) -> None:
    sft = pl.DataFrame(schema=builder.SFT_SCHEMA)
    for source, target in ((BENCH_ES, NAH), (ES, CONTRAST)):
        rl = pl.DataFrame(
            [{"prompt": "Traduce:\n" + source, "reference": target}], schema=builder.RL_SCHEMA
        )
        with pytest.raises(ValueError, match="LeakGuardV4"):
            builder.verify_outputs(sft, rl, guard)


def test_missing_exclusions_fail_closed(tmp_path: Path, exclusions: list[str]) -> None:
    with pytest.raises(FileNotFoundError):
        builder.load_guard(tmp_path / "bench.json", tmp_path / "absent")
    (tmp_path / "key.jsonl").write_text("")
    with pytest.raises(ValueError, match="Empty contrast"):
        builder.load_guard(tmp_path / "bench.json", tmp_path / "key.jsonl")


@pytest.mark.parametrize(
    ("path", "schema"),
    [
        (builder.BASE, builder.SFT_SCHEMA),
        (builder.BASE.with_name("stage3_rl_prompts.parquet"), builder.RL_SCHEMA),
        (builder.OUT / builder.PARALLEL, builder.PAIR_SCHEMA),
    ],
)
def test_live_schema_contract(path: Path, schema: pl.Schema) -> None:
    if not path.is_file():
        pytest.skip("Local v3/harvest assets unavailable")
    assert pl.read_parquet_schema(path) == schema
