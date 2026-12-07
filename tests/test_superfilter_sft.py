"""Unit tests for superfilter_sft cleaning, purity checks, and prompt harmonization."""

from __future__ import annotations

from tlahtolli_train.eval_chrf import build_prompt
from tlahtolli_train.superfilter_sft import (
    _detect_mt_direction,
    clean_turn_text,
    harmonize_eval_prompt,
    is_clean_mt_pair,
)


def test_clean_turn_text_preserves_newlines_and_strips_brackets() -> None:
    raw = "Traduce del español al náhuatl.   \n  Hola   mundo [1]  "
    assert clean_turn_text(raw) == "Traduce del español al náhuatl.\nHola mundo"
    assert clean_turn_text("Tlazohcamati [") == "Tlazohcamati"


def test_is_clean_mt_pair_accepts_valid_and_rejects_dirty() -> None:
    good_u = "Traduce del español al náhuatl (variante: nlv).\nBuenos días amigo mío."
    good_a = "Kwalli tonalli noikniw."
    assert is_clean_mt_pair(good_u, good_a, "mt_gold_to_nah")
    # Valid Mexican-orthography Nahuatl interrogatives with `¿` must be kept!
    assert is_clean_mt_pair(
        "Traduce del español al náhuatl (nhe).\n¿Dónde está el mercado?",
        "¿Kanin itstok tiankistli?",
        "mt_gold_to_nah",
    )

    # Reject Spanish contamination inside *_to_nah target
    bad_es_a = "El objetivo de la casa es para todos los niños con comida"
    assert not is_clean_mt_pair(good_u, bad_es_a, "mt_gold_to_nah")

    # Reject URLs, stubs, and leaked ALLCAPS dictionary headwords
    assert not is_clean_mt_pair(good_u, "https://example.org/nah", "mt_gold_to_nah")
    assert not is_clean_mt_pair(good_u, "ipan .", "mt_gold_to_nah")
    assert not is_clean_mt_pair(good_u, "TLAKATL n. hombre", "mt_gold_from_nah")


def test_detect_mt_direction_and_harmonize_matches_eval_chrf() -> None:
    u_to = "Traduce del español al náhuatl (azz, sep):\nBuenos días."
    u_from = "Traduce del náhuatl (azz) al español:\nKwalli tonalli."
    assert _detect_mt_direction("tail_variant_mt", u_to) == "tail_variant_mt_to_nah"
    assert _detect_mt_direction("tail_variant_mt", u_from) == "tail_variant_mt_from_nah"

    harm_es_nah = harmonize_eval_prompt(
        "Traduce del español al náhuatl (variante: nhe, ortografía: sep).\nBuenos días.",
        "mt_gold_to_nah",
        "nhe",
    )
    expected = build_prompt(
        {"src": "Buenos días.", "src_lang": "es", "tgt_lang": "nah", "variant": "nhe"}
    )
    assert harm_es_nah == expected

    harm_en_nah = harmonize_eval_prompt(
        "Translate from English to Nahuatl (nhe, sep):\nGood morning.",
        "mt_pivot_en_to_nah",
        "nhe",
    )
    expected_en = build_prompt(
        {"src": "Good morning.", "src_lang": "en", "tgt_lang": "nah", "variant": "nhe"}
    )
    assert harm_en_nah == expected_en

    # Ambiguous "Translate the following text into Nahuatl" (may be FR/LA) must NOT become English!
    ambig = "Translate the following text into Nahuatl.\nTout est vérité."
    assert harmonize_eval_prompt(ambig, "mt_gold_to_nah", "nci") == ambig

    # Explicit INALI dual-view prompt carries orthography tag to avoid target collision
    dv = harmonize_eval_prompt(
        "Traduce del español al náhuatl (variante: nhe, ortografía: sep).\nBuenos días.",
        "mt_gold_to_nah",
        "nhe",
        explicit_orth="inali",
    )
    assert "ortografía: inali" in dv
    assert dv != expected
