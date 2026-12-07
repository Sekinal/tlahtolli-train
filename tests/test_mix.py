"""Unit tests for the Qwen3.5-4B two-stage Tlahtolli training mix builder."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from tlahtolli_train.mix import (
    MixConfig,
    build_pivot_es_sources,
    build_stage1_cpt,
    build_stage2_sft,
    build_stage3_rl_prompts,
    build_validation_splits,
    is_noisy_spoken_transcript,
    is_true_religious,
    is_ui_l10n_source,
    load_and_dedup_split,
    materialize_qwen35_bundle,
)


def _sample_rows() -> list[dict[str, object]]:
    return [
        # Duplicate pair across parallel_gold and parallel_silver + cpt_mono: gold must win
        {
            "record_id": "r1",
            "tier": "parallel_gold",
            "src_lang": "nah",
            "tgt_lang": "es",
            "src_text": "Cualli tonalli nochintin tocnihuan ipan altepetl.",
            "tgt_text": "Buenos días a todos nuestros amigos en el pueblo.",
            "variant": "nhe",
            "orthography": "traditional",
            "domain": "conversational",
            "source": "inpi_stories",
            "morph_gloss": None,
        },
        {
            "record_id": "r2",
            "tier": "parallel_silver",
            "src_lang": "nah",
            "tgt_lang": "es",
            "src_text": "Cualli tonalli nochintin tocnihuan ipan altepetl.",
            "tgt_text": "Buenos días a todos nuestros amigos en el pueblo.",
            "variant": "nhe",
            "orthography": "traditional",
            "domain": "conversational",
            "source": "dup_source",
            "morph_gloss": None,
        },
        {
            "record_id": "r3",
            "tier": "cpt_mono",
            "src_lang": "nah",
            "tgt_lang": None,
            "src_text": "Cualli tonalli nochintin tocnihuan ipan altepetl.",
            "tgt_text": None,
            "variant": "nhe",
            "orthography": "traditional",
            "domain": "conversational",
            "source": "mono_dup",
            "morph_gloss": None,
        },
        # Unlabeled Bible text inside hf_finepdfs_nhe -> must be caught as true_rel
        {
            "record_id": "r4",
            "tier": "cpt_mono",
            "src_lang": "nah",
            "tgt_lang": None,
            "src_text": "Mateo 1 Huan Jesús quiitac nopa tlacatl ipan tlali Israel.",
            "tgt_text": None,
            "variant": "nhe",
            "orthography": "traditional",
            "domain": "unknown",
            "source": "hf_finepdfs_nhe",
            "morph_gloss": None,
        },
        # Genuine long secular Pipil mono passage (>= 36 words for continuation)
        {
            "record_id": "r5",
            "tier": "cpt_mono",
            "src_lang": "nah",
            "tgt_lang": None,
            "src_text": " ".join(
                [
                    "Tik ne techan Izalco nemit miak tajtaketzalis pal ne tutekuwan",
                    "wan ne tunanwan kaj kichiwa ne atul wan ne tamal pal muchi",
                    "ne techanchanejket ipal ne kuskatan wan ne kalpuli ipal ne",
                    "shiwit yajki wan ne yankwik tunal nemi yek pal muchi ne",
                    "pijpipil wan ne lamatzin wan ne chulujket tik ne mil.",
                ]
            ),
            "tgt_text": None,
            "variant": "ppl",
            "orthography": "sep",
            "domain": "literary",
            "source": "wikipedia_ppl_2026",
            "morph_gloss": None,
        },
        # Lexical entry
        {
            "record_id": "r6",
            "tier": "lexical_morph",
            "src_lang": "nah",
            "tgt_lang": "es",
            "src_text": "atl",
            "tgt_text": "agua",
            "variant": "nci",
            "orthography": "traditional",
            "domain": "dictionary",
            "source": "molina_1571_vocabulario",
            "morph_gloss": "a-tl (ABS)",
        },
        # Religious JW parallel (modern living variant)
        {
            "record_id": "r7",
            "tier": "parallel_gold",
            "src_lang": "nah",
            "tgt_lang": "es",
            "src_text": "Jehová techpaleuia matikpiakan pakilistli ipan tokali mojmostla.",
            "tgt_text": "Jehová nos ayuda a tener alegría en nuestro hogar todos los días.",
            "variant": "ncj",
            "orthography": "sep",
            "domain": "news",
            "source": "jw_org_ncj_es",
            "morph_gloss": None,
        },
    ]


def test_is_true_religious_catches_unlabeled_bible_and_jw() -> None:
    assert is_true_religious("unknown", "hf_finepdfs_nhe", "Huan Jesús quiitac Israel")
    assert is_true_religious("news", "jw_org_ncx_es", "Kuali tonali ipan kalpan")
    assert not is_true_religious(
        "literary",
        "inpi_stories",
        "In xochitl cualli mochiua ipan milpan.",
    )


def test_mix_v2_filters_ui_and_noisy_openslr() -> None:
    assert is_ui_l10n_source("hf_minecraft_nah_es")
    assert is_ui_l10n_source("opus_translatewiki")
    assert is_ui_l10n_source("hf_pontoon_ppl")
    assert not is_ui_l10n_source("inpi_stories")

    assert is_noisy_spoken_transcript(
        {
            "source": "openslr92_highland_puebla_azz_es",
            "nah_text": "Itech Egipto, i:n, i:n tamal, mahmaxaltik...",
            "other_text": "En Egipto...",
        }
    )
    assert not is_noisy_spoken_transcript(
        {
            "source": "openslr92_highland_puebla_azz_es",
            "nah_text": "Kihkixtiliah tein kikwi tahsol ipan milpan",
            "other_text": "Les quitamos las basuritas en la milpa",
        }
    )


def test_pivot_and_rl_prompt_builders(tmp_path: Path) -> None:
    train_pq = tmp_path / "train.parquet"
    pl.DataFrame(_sample_rows()).write_parquet(train_pq)
    records = load_and_dedup_split(train_pq)
    cfg = MixConfig(pivot_es_pairs=10, stage3_rl_pairs=10)
    piv = build_pivot_es_sources(records, cfg)
    rl = build_stage3_rl_prompts(records, cfg)
    assert len(piv) >= 1
    assert all(p["variant"] != "nci" for p in piv)
    assert len(rl) >= 1
    assert rl[0]["direction"] in ("to_nah", "from_nah")


def test_dedup_and_stage_builders(tmp_path: Path) -> None:
    train_pq = tmp_path / "train.parquet"
    pl.DataFrame(_sample_rows()).write_parquet(train_pq)

    records = load_and_dedup_split(train_pq)
    # r2 (silver dup) and r3 (mono dup of gold) must be dropped -> 5 unique records remain
    assert len(records) == 5
    by_id = {r["record_id"]: r for r in records}
    assert "r1" in by_id
    assert "r2" not in by_id
    assert "r3" not in by_id
    assert by_id["r4"]["true_rel"] is True
    assert by_id["r7"]["true_rel"] is True
    assert by_id["r5"]["true_rel"] is False

    cfg = MixConfig(
        seed=42,
        stage1_secular_mono_words=200,
        stage1_secular_parallel_words=200,
        stage1_religious_words=100,
        stage1_lexical_words=50,
        stage2_mono_cont_examples=10,
        stage2_lex_qa_examples=10,
        stage2_orth_conv_examples=10,
        stage2_tail_rel_examples=4,
    )
    s1, s1_stats = build_stage1_cpt(records, cfg)
    assert len(s1) > 0
    assert s1_stats["total_words"] > 0
    buckets = set(s1_stats["buckets"].keys())
    assert "secular_mono" in buckets
    assert "secular_parallel_gold" in buckets
    assert "rel_jw_parallel" in buckets

    s2, s2_stats = build_stage2_sft(records, cfg)
    assert len(s2) > 0
    tasks = set(s2_stats["tasks"].keys())
    assert "mt_gold_to_nah" in tasks
    assert "mt_gold_from_nah" in tasks
    assert "mono_continuation" in tasks
    assert "lexical_qa" in tasks
    assert "orthography_conv" in tasks
    for ex in s2:
        assert len(ex["messages"]) == 2
        assert ex["messages"][0]["role"] == "user"
        assert ex["messages"][1]["role"] == "assistant"


def test_materialize_enforces_zero_leakage(tmp_path: Path) -> None:
    rel_dir = tmp_path / "release"
    (rel_dir / "data").mkdir(parents=True)
    rows = _sample_rows()
    # Inject a deliberate holdout leak into train to ensure hard filter strips it
    rows.append(
        {
            "record_id": "r_leak",
            "tier": "parallel_gold",
            "src_lang": "nah",
            "tgt_lang": "es",
            "src_text": "Niquitta ce cualli xochitl.",
            "tgt_text": "Veo una hermosa flor.",
            "variant": "nhe",
            "orthography": "traditional",
            "domain": "literary",
            "source": "leaked_src",
            "morph_gloss": None,
        }
    )
    pl.DataFrame(rows).write_parquet(rel_dir / "data" / "train.parquet")
    pl.DataFrame(rows[:5]).write_parquet(rel_dir / "data" / "dev.parquet")

    holdout = tmp_path / "eval_holdout"
    (holdout / "americasnlp2021").mkdir(parents=True)
    (holdout / "americasnlp2021" / "dev.es").write_text("Veo una hermosa flor.\n", encoding="utf-8")
    (holdout / "americasnlp2021" / "dev.nah").write_text(
        "Niquitta ce cualli xochitl.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    manifest = materialize_qwen35_bundle(
        rel_dir,
        holdout,
        out_dir,
        MixConfig(
            stage1_secular_mono_words=200,
            stage1_secular_parallel_words=200,
            stage1_religious_words=100,
            stage1_lexical_words=50,
        ),
    )
    assert manifest["holdout_leak_removed_from_train"] == 1
    assert (out_dir / "stage1_cpt.parquet").exists()
    assert (out_dir / "stage2_sft.parquet").exists()
    assert (out_dir / "val_cpt.parquet").exists()
    assert (out_dir / "val_sft.parquet").exists()
    benches = json.loads((out_dir / "eval_benchmarks.json").read_text(encoding="utf-8"))
    assert len(benches["americasnlp2021_dev_es_to_nah"]) == 1

    # Validation must exclude records present in train
    dev_recs = load_and_dedup_split(rel_dir / "data" / "dev.parquet")
    train_keys = {r["nah_key"] for r in load_and_dedup_split(rel_dir / "data" / "train.parquet")}
    val_cpt, val_sft, vstats = build_validation_splits(dev_recs, train_keys, MixConfig())
    assert vstats["dev_after_train_leak_filter"] == 0
    assert val_cpt == []
    assert val_sft == []
