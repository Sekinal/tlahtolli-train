"""Unit tests for Nahuatl orthography normalization, conversion, and dedup keys."""

from __future__ import annotations

import pytest

from tlahtolli_train.orthography import (
    Orthography,
    convert_orthography,
    dedup_key,
    detect_orthography,
    inali_to_sep,
    sep_to_inali,
    to_inali,
    to_inali_norm,
)


def test_to_inali_preserves_all_caps_ch_and_converts_colonial_qu() -> None:
    assert to_inali("CHIKWASE") == "CHIKWASE"
    assert to_inali("Chichimecatl") == "Chichimekatl"
    assert to_inali("qualli") == "kwalli"
    assert to_inali("QUALLI") == "KWALLI"
    assert to_inali("cualli tonalli") == "kwalli tonalli"
    assert to_inali("huēyi tlācatl") == "weyi tlakatl"
    assert to_inali("tlajtolli") == "tlahtolli"
    assert to_inali("yejuantin") == "yehwantin"
    assert to_inali("tlājtōlli", keep_macrons=True) == "tlāhtōlli"
    assert to_inali("tlahtolli") == to_inali(to_inali("tlahtolli"))


def test_inali_to_sep_preserves_word_initial_h_and_ch() -> None:
    assert inali_to_sep("tlahtolli") == "tlajtolli"
    assert inali_to_sep("hora hermano chikwase") == "hora hermano chikwase"
    assert inali_to_sep("TLAHTOL") == "TLAJTOL"
    assert sep_to_inali("tlajtolli ijkuak") == "tlahtolli ihkuak"
    assert sep_to_inali("jueves") == "jueves"


def test_convert_orthography_and_dedup_key() -> None:
    assert convert_orthography("cualli", Orthography.INALI) == "kwalli"
    assert convert_orthography("tlahtolli", Orthography.SEP) == "tlajtolli"
    with pytest.raises(ValueError, match="Deterministic conversion"):
        convert_orthography("kwalli", Orthography.ACK)

    keys = {dedup_key(w) for w in ("cualli", "qualli", "kwalli", "kwali", "kuali")}
    assert len(keys) == 1
    assert dedup_key("náhuatl") == dedup_key("nahuatl")
    assert dedup_key("xóchitl") == dedup_key("xochitl")
    assert to_inali_norm("Cualli Tlāhtōlli!") == "kwalli tlahtolli!"


def test_detect_orthography_variants() -> None:
    assert detect_orthography("huēyi tlācatl").orthography == Orthography.ACK
    assert detect_orthography("kwalli tlahtolli").orthography == Orthography.INALI
    assert detect_orthography("tlajtolli ijkuak").orthography == Orthography.SEP
