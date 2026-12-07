"""Unit tests for Stage-1 CPT Phase-1B annealing helpers and balanced replay."""

from __future__ import annotations

from tlahtolli_train.frontier_cpt import (
    _is_clean_secular_parallel_doc,
    _resolve_doc_sep_id,
    convert_parallel_doc_to_inali,
    sample_balanced_replay,
)


class _DummyTokenizer:
    eos_token_id = 248046
    unk_token_id = None

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 248044 if tok == "<|endoftext|>" else -1


def test_convert_parallel_doc_to_inali_only_touches_nah_lines() -> None:
    doc = (
        "[NAH (azz, sep) -> ES]\n"
        "NAH: Keyej tikneki tichokas?\n"
        "ES: Por qué quieres llorar? Common Voice"
    )
    out = convert_parallel_doc_to_inali(doc)
    lines = out.splitlines()
    assert len(lines) == 3
    assert lines[0] == "[NAH (azz, inali) -> ES]"
    assert lines[1] == "NAH: Keyeh tikneki tichokas?"
    # Spanish line must remain 100% untouched (no `kieres` or `Kommon Voise`!)
    assert lines[2] == "ES: Por qué quieres llorar? Common Voice"


def test_is_clean_secular_parallel_doc_filters_french_and_es_leakage() -> None:
    clean = "[ES -> NAH (nhe, inali)]\nES: Buenos días.\nNAH: Kwalli tonalli."
    fr_doc = "FR: bonjour\nNAH: cualli tonalli"
    cv_leak = (
        "EN: Is the goal of Common Voice to build a voice assistant?\n"
        "NAH: ¿Es el objetivo de Common Voice construir un asistente de voz?"
    )
    assert _is_clean_secular_parallel_doc(clean)
    assert not _is_clean_secular_parallel_doc(fr_doc)
    assert not _is_clean_secular_parallel_doc(cv_leak)


def test_sample_balanced_replay_preserves_es_en_ratio() -> None:
    rows = [{"text": f"es {i}", "bucket": "replay_es", "variant": "es"} for i in range(100)] + [
        {"text": f"en {i}", "bucket": "replay_en", "variant": "en"} for i in range(100)
    ]
    sample = sample_balanced_replay(rows, 60, seed=42)
    assert len(sample) == 60
    n_es = sum(1 for r in sample if r["variant"] == "es")
    n_en = sum(1 for r in sample if r["variant"] == "en")
    assert n_es == 40
    assert n_en == 20


def test_resolve_doc_sep_prefers_endoftext() -> None:
    assert _resolve_doc_sep_id(_DummyTokenizer()) == 248044
