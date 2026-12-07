"""Frontier Blackwell (B200/B300) Stage-1 CPT + 2-Phase WSD Mid-Training Annealing for Qwen3.5.

Implements our verified 1.08 PFLOPS Blackwell stack + late-2026 frontier lab recipe
(Kimi K2/K3, DeepSeek-V4.1, GLM-5/5.3, OLMo-2 Dolmino, Liquid LFM2.5/3):
  1. FLA 0.6.1 Triton 3.9 GDN2 + Triton causal_conv1d + fused rms_norm_gated (24 GDN layers)
  2. TorchAO MXFP8 (tcgen05 1x32 block-scaled FP8) w/ high-precision bf16/fp32 islands
  3. Per-layer torch.compile + LigerFusedLinearCrossEntropyLoss (248k vocab)
  4. Native PyTorch 2.12 torch.optim.Muon (2D hidden matrices, match_rms_adamw) + fused AdamW
     with FP32 master weights (zero bf16 sub-ULP underflow during WSD cooldown)
  5. Variant-Coherent Packing (75% same-(variant,bucket) / 25% mixed) for Gated DeltaNet state
  6. True 2-Phase WSD Mid-Training:
     - Phase 1A (Stable, 80%): broad Mix v2 CPT + 15% ES/EN replay -> saves WSD Stable Trunk
     - Phase 1B (Decay,  20%): 100% ultra-clean secular parallel + lexical_morph + pivoted EN<->NAH
       + rendered secular SFT turns + NAH-only INALI orthography bridges + 67/33 ES/EN replay
  7. Live Nahuatl per-bucket + ES/EN catastrophic-forgetting probes + clean HF bf16 export
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from tlahtolli_train.b300_engine import (
    build_frontier_optimizers,
    compute_wsd_decay_start,
    lr_schedule_multiplier,
    patch_qwen35_frontier_kernels,
    save_clean_bf16_checkpoint,
)
from tlahtolli_train.orthography import to_inali

if TYPE_CHECKING:
    from numpy.typing import NDArray

_HEADER_ORTH_RE = re.compile(r"\(([a-z0-9_]+),\s*(?:sep|traditional|ack|mixed|unknown)\)")
_ES_CONTAM_WORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "de",
        "del",
        "en",
        "con",
        "por",
        "para",
        "que",
        "una",
        "uno",
        "un",
        "es",
        "son",
        "construir",
        "objetivo",
        "asistente",
        "voz",
        "sobre",
        "entre",
        "como",
        "pero",
        "también",
        "cuando",
        "donde",
    }
)


def _source_fingerprint(paths: list[Path | None], extra: str = "") -> str:
    """Short deterministic SHA256 tag over input file stems, sizes, and mtimes."""
    h = hashlib.sha256()
    h.update(extra.encode("utf-8"))
    for p in paths:
        if p is not None and p.exists():
            st = p.stat()
            h.update(f"|{p.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:10]


def _resolve_doc_sep_id(tokenizer: Any) -> int | None:
    """Use `<|endoftext|>` as CPT document separator so chat `<|im_end|>` is never doubled."""
    eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    if isinstance(eot, int) and eot >= 0 and eot != getattr(tokenizer, "unk_token_id", None):
        return eot
    eos = getattr(tokenizer, "eos_token_id", None)
    return int(eos) if eos is not None else None


def convert_parallel_doc_to_inali(txt: str) -> str:
    """Convert ONLY `NAH: ` lines in a parallel CPT document to INALI, preserving ES/EN & `\\n`."""
    lines = txt.splitlines()
    changed = False
    out_lines: list[str] = []
    for line in lines:
        if line.startswith("NAH: "):
            orig_nah = line[5:]
            norm_nah = to_inali(orig_nah)
            if norm_nah != orig_nah:
                changed = True
            out_lines.append(f"NAH: {norm_nah}")
        elif line.startswith("[") and line.endswith("]"):
            out_lines.append(_HEADER_ORTH_RE.sub(r"(\1, inali)", line))
        else:
            out_lines.append(line)
    if not changed:
        return txt
    return "\n".join(out_lines)


def _is_clean_secular_parallel_doc(txt: str) -> bool:
    """Reject French/Latin or Spanish-leaked `NAH:` lines from Phase-1B annealing upsampling."""
    lines = txt.splitlines()
    if any(ln.startswith(("FR: ", "LA: ")) for ln in lines):
        return False
    for ln in lines:
        if ln.startswith("NAH: "):
            nah = ln[5:].strip()
            if "Common Voice" in nah:
                return False
            toks = re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]+", nah.lower())
            if len(toks) >= 5:
                es_hits = sum(1 for t in toks if t in _ES_CONTAM_WORDS)
                if es_hits / len(toks) >= 0.35:
                    return False
    return True


def sample_balanced_replay(
    replay_rows: list[dict[str, Any]],
    n_rep: int,
    *,
    seed: int = 3407,
) -> list[dict[str, Any]]:
    """Sample balanced 67% ES / 33% EN replay rows instead of slicing only the ES prefix."""
    if n_rep <= 0 or not replay_rows:
        return []
    rng = random.Random(seed)
    es_rows = [r for r in replay_rows if str(r.get("variant", "")) == "es"]
    en_rows = [r for r in replay_rows if str(r.get("variant", "")) == "en"]
    other_rows = [r for r in replay_rows if str(r.get("variant", "")) not in ("es", "en")]
    rng.shuffle(es_rows)
    rng.shuffle(en_rows)
    rng.shuffle(other_rows)

    n_es = min(len(es_rows), round(n_rep * 0.67))
    n_en = min(len(en_rows), n_rep - n_es)
    picked = es_rows[:n_es] + en_rows[:n_en]
    rem = n_rep - len(picked)
    if rem > 0:
        leftover = es_rows[n_es:] + en_rows[n_en:] + other_rows
        picked.extend(leftover[:rem])
    rng.shuffle(picked)
    return picked


def load_es_en_replay_standalone(target_words: int, seed: int = 3407) -> list[dict[str, Any]]:
    """Stream clean ES Wikipedia (67%) + EN FineWeb-Edu (33%) without importing Unsloth."""
    from datasets import load_dataset

    es_target = int(target_words * 0.67)
    en_target = target_words - es_target
    rows: list[dict[str, Any]] = []
    print(
        f"[replay] Streaming ES Wikipedia (~{es_target:,} w) + "
        f"EN FineWeb-Edu (~{en_target:,} w)...",
        flush=True,
    )
    try:
        ds_es = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
        ds_es = ds_es.shuffle(seed=seed, buffer_size=2000)
        acc = 0
        for item in ds_es:
            txt = str(item.get("text") or "").strip()
            if len(txt) < 200:
                continue
            words = txt.split()
            if len(words) > 600:
                txt = " ".join(words[:600])
                wc = 600
            else:
                wc = len(words)
            rows.append({"text": txt, "bucket": "replay_es", "variant": "es", "words": wc})
            acc += wc
            if acc >= es_target:
                break
        print(f"[replay] Loaded {len(rows):,} ES docs ({acc:,} words)", flush=True)
    except Exception as exc:
        print(f"[replay] WARNING: ES Wikipedia failed ({exc})", flush=True)

    en_start = len(rows)
    try:
        ds_en = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        ds_en = ds_en.shuffle(seed=seed + 1, buffer_size=2000)
        acc = 0
        for item in ds_en:
            txt = str(item.get("text") or "").strip()
            if len(txt) < 200:
                continue
            words = txt.split()
            if len(words) > 600:
                txt = " ".join(words[:600])
                wc = 600
            else:
                wc = len(words)
            rows.append({"text": txt, "bucket": "replay_en", "variant": "en", "words": wc})
            acc += wc
            if acc >= en_target:
                break
        print(f"[replay] Loaded {len(rows) - en_start:,} EN docs ({acc:,} words)", flush=True)
    except Exception as exc:
        print(f"[replay] WARNING: EN FineWeb-Edu failed ({exc})", flush=True)

    return rows


def _pack_docs_to_array(
    docs_with_group: list[tuple[str, str]],
    tokenizer: Any,
    *,
    seq_len: int = 2048,
    variant_coherent_ratio: float = 0.75,
    seed: int = 3407,
) -> NDArray[np.uint32]:
    """Pack (text, group_key) docs into [N, seq_len] uint32 with variant-coherent grouping."""
    rng = random.Random(seed)
    sep_id = _resolve_doc_sep_id(tokenizer)

    coherent_groups: dict[str, list[str]] = {}
    mixed_texts: list[str] = []
    for txt, grp in docs_with_group:
        if rng.random() < variant_coherent_ratio:
            coherent_groups.setdefault(grp, []).append(txt)
        else:
            mixed_texts.append(txt)

    ordered_texts: list[str] = []
    group_keys = list(coherent_groups.keys())
    rng.shuffle(group_keys)
    for k in group_keys:
        g_list = coherent_groups[k]
        rng.shuffle(g_list)
        ordered_texts.extend(g_list)
    rng.shuffle(mixed_texts)
    ordered_texts.extend(mixed_texts)

    chunks: list[NDArray[np.uint32]] = []
    batch_sz = 4096
    for i in range(0, len(ordered_texts), batch_sz):
        batch = ordered_texts[i : i + batch_sz]
        enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        flat: list[int] = []
        for seq in enc:
            if seq:
                flat.extend(seq)
                if sep_id is not None and seq[-1] != sep_id:
                    flat.append(sep_id)
        if flat:
            chunks.append(np.asarray(flat, dtype=np.uint32))

    if not chunks:
        raise ValueError("Cannot pack an empty document stream into token sequences.")
    all_ids = np.concatenate(chunks)
    n_seqs = len(all_ids) // seq_len
    if n_seqs == 0:
        raise ValueError(f"Token stream too short ({len(all_ids)} tokens) for seq_len={seq_len}.")
    return all_ids[: n_seqs * seq_len].reshape(n_seqs, seq_len)


def prepare_packed_tokens(
    train_parquet: Path,
    tokenizer: Any,
    *,
    seq_len: int = 2048,
    replay_ratio: float = 0.15,
    variant_coherent_ratio: float = 0.75,
    cache_dir: Path | None = None,
    seed: int = 3407,
) -> tuple[NDArray[np.uint32], list[dict[str, Any]]]:
    """Build or load cached Phase-1A WSD Stable packed tokens + ES/EN replay rows."""
    vc_tag = round(variant_coherent_ratio * 100)
    r_tag = round(replay_ratio * 100)
    fp = _source_fingerprint(
        [train_parquet], extra=f"v2|s={seq_len}|r={r_tag}|vc={vc_tag}|sd={seed}"
    )
    cache_file = (
        cache_dir / f"stage1_packed_v2_s{seq_len}_r{r_tag}_vc{vc_tag}_{fp}.npy"
        if cache_dir is not None
        else None
    )
    replay_cache = cache_dir / f"replay_es_en_r{r_tag}.parquet" if cache_dir is not None else None

    replay_rows: list[dict[str, Any]] = []
    if replay_cache is not None and replay_cache.exists():
        replay_rows = pl.read_parquet(str(replay_cache)).to_dicts()
    elif replay_ratio > 0:
        df_tmp = pl.read_parquet(str(train_parquet), columns=["words"])
        tlahtolli_words = int(df_tmp["words"].sum())
        replay_words = int(tlahtolli_words * (replay_ratio / (1.0 - replay_ratio)))
        replay_rows = load_es_en_replay_standalone(replay_words, seed=seed)
        if replay_cache is not None and replay_rows:
            replay_cache.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(replay_rows).write_parquet(str(replay_cache))

    if cache_file is not None and cache_file.exists():
        print(f"[data] Loading cached Phase-1A packed tokens from {cache_file}...", flush=True)
        arr: NDArray[np.uint32] = np.load(str(cache_file), mmap_mode="r")
        print(f"[data] Phase-1A: {arr.shape[0]:,} seqs ({arr.size:,} tokens)", flush=True)
        return arr, replay_rows

    t0 = time.time()
    df = pl.read_parquet(str(train_parquet))
    docs: list[tuple[str, str]] = [
        (str(r["text"]), f"{r['variant']}::{r['bucket']}") for r in df.iter_rows(named=True)
    ]
    print(f"[data] Loaded {len(docs):,} Tlahtolli docs for Phase-1A (vc={vc_tag}%)", flush=True)
    docs.extend((str(r["text"]), f"{r['variant']}::{r['bucket']}") for r in replay_rows)

    packed = _pack_docs_to_array(
        docs,
        tokenizer,
        seq_len=seq_len,
        variant_coherent_ratio=variant_coherent_ratio,
        seed=seed,
    )
    print(
        f"[data] Packed Phase-1A: {packed.shape[0]:,} seqs ({packed.size:,} tokens) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_file), packed)
        print(f"[data] Saved Phase-1A cache -> {cache_file}", flush=True)
    return packed, replay_rows


def prepare_annealing_tokens(
    train_parquet: Path,
    sft_parquet: Path | None,
    extra_sft_parquet: Path | None,
    replay_rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    seq_len: int = 2048,
    cache_dir: Path | None = None,
    seed: int = 3407,
) -> NDArray[np.uint32]:
    """Build Phase-1B Frontier Mid-Training Annealing pack (100% ultra-clean secular + pivots)."""
    fp = _source_fingerprint(
        [train_parquet, sft_parquet, extra_sft_parquet],
        extra=f"anneal_v2|s={seq_len}|sd={seed}|rep={len(replay_rows)}",
    )
    cache_file = (
        cache_dir / f"stage1_anneal_v2_s{seq_len}_{fp}.npy" if cache_dir is not None else None
    )
    if cache_file is not None and cache_file.exists():
        print(f"[anneal] Loading cached Phase-1B annealing tokens from {cache_file}...", flush=True)
        arr: NDArray[np.uint32] = np.load(str(cache_file), mmap_mode="r")
        print(f"[anneal] Phase-1B: {arr.shape[0]:,} seqs ({arr.size:,} tokens)", flush=True)
        return arr

    t0 = time.time()
    docs: list[tuple[str, str]] = []

    # 1. Pure secular CPT buckets ONLY (ZERO rel_* religious buckets!)
    df = pl.read_parquet(str(train_parquet))
    secular_df = df.filter(~pl.col("bucket").str.starts_with("rel_"))
    n_gold = 0
    n_bridges = 0
    n_skipped_dirty = 0
    rng = random.Random(seed + 17)
    for r in secular_df.iter_rows(named=True):
        txt = str(r["text"])
        bkt = str(r["bucket"])
        var = str(r["variant"])
        grp = f"{var}::{bkt}"
        if bkt == "secular_parallel_gold" and not _is_clean_secular_parallel_doc(txt):
            n_skipped_dirty += 1
            continue
        docs.append((txt, grp))
        # Upsample clean gold parallel & lexical_morph 2x in annealing
        if bkt in ("secular_parallel_gold", "lexical_morph"):
            docs.append((txt, grp))
            n_gold += 1
            # NAH-only deterministic INALI multi-view bridge (never touches ES/EN lines!)
            if bkt == "secular_parallel_gold" and rng.random() < 0.25:
                norm_txt = convert_parallel_doc_to_inali(txt)
                if norm_txt != txt:
                    docs.append((norm_txt, f"{var}::inali_bridge"))
                    n_bridges += 1

    # 2. Rendered clean secular SFT/MT chat turns (exclude mono_continuation, religious, silver)
    n_sft = 0
    _clean_anneal_tasks = {
        "mt_gold_to_nah",
        "mt_gold_from_nah",
        "lexical_qa",
        "orthography_conv",
        "mt_pivot_en_to_nah",
        "mt_pivot_en_from_nah",
    }
    if sft_parquet is not None and sft_parquet.exists():
        sdf = pl.read_parquet(str(sft_parquet))
        if "task" in sdf.columns:
            sdf = sdf.filter(pl.col("task").is_in(list(_clean_anneal_tasks)))
        for msgs in sdf["messages"].to_list():
            hdr = str(msgs[0]["content"]).split("\n", 1)[0].lower() if msgs else ""
            if any(tok in hdr for tok in ("francés", "frances", "french", "latín", "latin")):
                continue
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            docs.append((str(rendered), "sft::secular"))
            n_sft += 1

    # 3. Lossless ES->EN pivoted human-NAH turns (upsampled 2x to eliminate EN<->NAH starvation!)
    n_piv = 0
    if extra_sft_parquet is not None and extra_sft_parquet.exists():
        edf = pl.read_parquet(str(extra_sft_parquet))
        for msgs in edf["messages"].to_list():
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            docs.append((str(rendered), "sft::pivot_en_nah"))
            docs.append((str(rendered), "sft::pivot_en_nah"))
            n_piv += 1

    # 4. Balanced 67% ES / 33% EN replay (~20% token share) for zero forgetting during cooldown
    n_rep = min(len(replay_rows), max(4000, len(docs) // 12))
    rep_sample = sample_balanced_replay(replay_rows, n_rep, seed=seed + 31)
    n_rep_es = sum(1 for r in rep_sample if str(r.get("variant")) == "es")
    n_rep_en = sum(1 for r in rep_sample if str(r.get("variant")) == "en")
    docs.extend((str(r["text"]), f"{r['variant']}::{r['bucket']}") for r in rep_sample)

    print(
        f"[anneal] Built Phase-1B mid-training mix: {len(docs):,} docs "
        f"(secular_cpt={len(secular_df) - n_skipped_dirty:,}, dirty_skip={n_skipped_dirty:,}, "
        f"gold_up={n_gold:,}, inali_bridges={n_bridges:,}, sft={n_sft:,}, "
        f"pivot_en_nah={n_piv:,}x2, replay={n_rep_es:,} ES + {n_rep_en:,} EN)",
        flush=True,
    )
    packed = _pack_docs_to_array(
        docs, tokenizer, seq_len=seq_len, variant_coherent_ratio=0.75, seed=seed + 99
    )
    print(
        f"[anneal] Packed Phase-1B: {packed.shape[0]:,} seqs ({packed.size:,} tokens) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_file), packed)
        print(f"[anneal] Saved Phase-1B cache -> {cache_file}", flush=True)
    return packed


def eval_nll_buckets(
    model: Any,
    tokenizer: Any,
    val_parquet: Path,
    benchmarks_json: Path | None = None,
    *,
    max_seq_length: int = 2048,
    max_per_bucket: int = 250,
    eval_batch_size: int = 16,
) -> dict[str, float]:
    """Compute per-bucket Nahuatl NLL/PPL + ES/EN retention probes via Liger FLCE."""
    import torch

    with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
        return _eval_nll_buckets_impl(
            model,
            tokenizer,
            val_parquet,
            benchmarks_json,
            max_seq_length=max_seq_length,
            max_per_bucket=max_per_bucket,
            eval_batch_size=eval_batch_size,
        )


def _eval_nll_buckets_impl(
    model: Any,
    tokenizer: Any,
    val_parquet: Path,
    benchmarks_json: Path | None = None,
    *,
    max_seq_length: int = 2048,
    max_per_bucket: int = 250,
    eval_batch_size: int = 16,
) -> dict[str, float]:
    """Right-padded, attention-masked per-bucket NLL/PPL evaluation."""
    import torch
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    model.eval()
    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
    eos = (
        "<|endoftext|>"
        if _resolve_doc_sep_id(tokenizer) is not None
        else (tokenizer.eos_token or "<|endoftext|>")
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    vdf = pl.read_parquet(str(val_parquet))
    buckets: dict[str, list[str]] = {}
    for row in vdf.iter_rows(named=True):
        bkt = str(row.get("bucket", "all"))
        lst = buckets.setdefault(bkt, [])
        if len(lst) < max_per_bucket:
            lst.append(str(row["text"]) + eos)

    if benchmarks_json is not None and benchmarks_json.exists():
        bm = json.loads(benchmarks_json.read_text(encoding="utf-8"))
        es_list = bm.get("bouquet_dev_nhe_to_es") or bm.get("bouquet_nhe_es_dev") or []
        en_list = bm.get("bouquet_dev_nhe_to_en") or bm.get("bouquet_nhe_en_dev") or []
        es_refs = [str(ex.get("tgt") or ex.get("target") or "") + eos for ex in es_list[:150]]
        en_refs = [str(ex.get("tgt") or ex.get("target") or "") + eos for ex in en_list[:150]]
        es_refs = [t for t in es_refs if len(t) > len(eos) + 5]
        en_refs = [t for t in en_refs if len(t) > len(eos) + 5]
        if es_refs:
            buckets["probe_es"] = es_refs
        if en_refs:
            buckets["probe_en"] = en_refs

    metrics: dict[str, float] = {}
    nah_loss = 0.0
    nah_toks = 0

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        for bkt, texts in sorted(buckets.items()):
            bl, bn = 0.0, 0
            for i in range(0, len(texts), eval_batch_size):
                batch = texts[i : i + eval_batch_size]
                enc = tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    pad_to_multiple_of=32,
                    truncation=True,
                    max_length=max_seq_length,
                ).to("cuda")
                attn = enc["attention_mask"]
                labels = enc["input_ids"].clone()
                labels[attn == 0] = -100
                out = model.model(
                    input_ids=enc["input_ids"],
                    attention_mask=attn,
                    use_cache=False,
                )
                hidden = out[0]
                shift_lbl = labels[:, 1:].clone()
                # Mask transitions whose source position was padding (defensive vs left-pad)
                shift_lbl[attn[:, :-1] == 0] = -100
                h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
                lbl = shift_lbl.contiguous().view(-1)
                valid = int((lbl != -100).sum().item())
                if valid > 0:
                    loss_val = float(flce(model.lm_head.weight, h, lbl).item())
                    bl += loss_val * valid
                    bn += valid
            avg_nll = bl / max(1, bn)
            metrics[f"{bkt}_nll"] = round(avg_nll, 4)
            metrics[f"{bkt}_ppl"] = round(math.exp(min(avg_nll, 20.0)), 2)
            if not bkt.startswith("probe_"):
                nah_loss += bl
                nah_toks += bn
    finally:
        tokenizer.padding_side = orig_padding_side
        model.train()
        torch.cuda.empty_cache()

    nah_nll = nah_loss / max(1, nah_toks)
    metrics["nah_all_nll"] = round(nah_nll, 4)
    metrics["nah_all_ppl"] = round(math.exp(min(nah_nll, 20.0)), 2)
    return metrics


def main() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    parser = argparse.ArgumentParser(
        description="Frontier Blackwell Stage-1 CPT + 2-Phase WSD Mid-Training Annealing"
    )
    parser.add_argument("--base-model", type=str, default="unsloth/Qwen3.5-4B")
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--anneal-sft-parquet", type=Path, default=None)
    parser.add_argument("--anneal-extra-parquet", type=Path, default=None)
    parser.add_argument("--val-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stable-trunk-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("/root/work/cache"))
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=3)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--variant-coherent-ratio", type=float, default=0.75)
    parser.add_argument("--precision", choices=["mxfp8", "fp8", "bf16"], default="mxfp8")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false", default=True)
    parser.add_argument(
        "--no-fp32-master", dest="fp32_master_weights", action="store_false", default=True
    )
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--adam-lr", type=float, default=4.0e-5)
    parser.add_argument("--embed-lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--warmup-frac", type=float, default=0.04)
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--log-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--skip-pre-val", action="store_true", default=False)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    t0 = time.time()
    print(
        f"[frontier_cpt] Loading {args.base_model} | precision={args.precision} "
        f"| compile={args.use_compile} | fp32_master={args.fp32_master_weights} "
        f"| opt={args.optimizer} | sched={args.schedule}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    packed_main, replay_rows = prepare_packed_tokens(
        args.train_parquet,
        tokenizer,
        seq_len=args.max_seq_length,
        replay_ratio=args.replay_ratio,
        variant_coherent_ratio=args.variant_coherent_ratio,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )

    packed_anneal: NDArray[np.uint32] | None = None
    if args.schedule == "wsd" and (args.anneal_sft_parquet or args.anneal_extra_parquet):
        packed_anneal = prepare_annealing_tokens(
            args.train_parquet,
            args.anneal_sft_parquet,
            args.anneal_extra_parquet,
            replay_rows,
            tokenizer,
            seq_len=args.max_seq_length,
            cache_dir=args.cache_dir,
            seed=args.seed,
        )

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="cuda",
    )
    model.train()
    model.config.use_cache = False

    kernel_info = patch_qwen35_frontier_kernels(
        model,
        precision=args.precision,
        use_compile=args.use_compile,
        use_fla_conv=True,
        use_fla_norm=True,
        use_liger_ce=True,
    )
    print(f"[frontier_cpt] Kernels wired: {json.dumps(kernel_info)}", flush=True)

    opt_wrap, opt_counts = build_frontier_optimizers(
        model,
        optimizer=args.optimizer,
        lr=args.lr,
        adam_lr=args.adam_lr,
        embed_lr=args.embed_lr,
        weight_decay=args.weight_decay,
        fp32_master_weights=args.fp32_master_weights,
    )
    active_params = float(
        opt_counts["muon_params"] + opt_counts["adam_body_params"] + opt_counts["adam_embed_params"]
    )
    print(
        f"[frontier_cpt] Optimizers: {json.dumps(opt_counts)} (active={active_params / 1e9:.2f}B)",
        flush=True,
    )

    n_seqs = packed_main.shape[0]
    seqs_per_step = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    total_steps = args.max_steps if args.max_steps > 0 else round(steps_per_epoch * args.epochs)
    toks_per_step = seqs_per_step * args.max_seq_length
    decay_start_step = (
        compute_wsd_decay_start(
            total_steps, warmup_frac=args.warmup_frac, decay_frac=args.decay_frac
        )
        if args.schedule == "wsd"
        else -1
    )

    print(
        f"[frontier_cpt] Plan: {total_steps:,} steps ({total_steps / steps_per_epoch:.2f} ep) | "
        f"B={args.batch_size} x ga={args.grad_accum} = {toks_per_step:,} tok/step "
        f"({total_steps * toks_per_step / 1e6:.1f}M tokens) | "
        f"WSD decay_start={decay_start_step} (anneal_swap={packed_anneal is not None})",
        flush=True,
    )

    if args.skip_pre_val:
        pre_val: dict[str, float] = {}
    else:
        print("[frontier_cpt] Running Step-0 per-bucket + ES/EN validation...", flush=True)
        pre_val = eval_nll_buckets(
            model,
            tokenizer,
            args.val_parquet,
            args.benchmarks_json,
            max_seq_length=args.max_seq_length,
        )
        print(f"[frontier_cpt] Step-0 val: {json.dumps(pre_val)}", flush=True)

    rng = np.random.default_rng(args.seed)
    n_main_reps = max(2, math.ceil((total_steps * seqs_per_step) / max(1, n_seqs)) + 1)
    order_main = np.concatenate([rng.permutation(n_seqs) for _ in range(n_main_reps)])
    order_anneal: NDArray[np.int64] | None = None
    if packed_anneal is not None:
        n_an = packed_anneal.shape[0]
        reps = max(2, math.ceil((total_steps * seqs_per_step) / max(1, n_an)) + 1)
        order_anneal = np.concatenate([rng.permutation(n_an) for _ in range(reps)])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    t_train = time.perf_counter()
    t_window = t_train
    toks_window = 0
    loss_window = 0.0
    steps_window = 0
    anneal_cursor = 0

    for step in range(1, total_steps + 1):
        mult = lr_schedule_multiplier(
            step - 1,
            total_steps,
            schedule=args.schedule,
            warmup_frac=args.warmup_frac,
            decay_frac=args.decay_frac,
            min_ratio=0.05,
        )
        opt_wrap.set_lr_multiplier(mult)

        in_anneal = packed_anneal is not None and decay_start_step > 0 and step > decay_start_step
        if in_anneal and step == decay_start_step + 1:
            print(
                f"[frontier_cpt] >>> PHASE 1B START (step {step}/{total_steps}): "
                "Swapping to 100% Ultra-Clean Secular Mid-Training Annealing Pack! <<<",
                flush=True,
            )

        opt_wrap.zero_grad()

        step_loss = 0.0
        if in_anneal and packed_anneal is not None and order_anneal is not None:
            for _g in range(args.grad_accum):
                idx_slice = order_anneal[anneal_cursor : anneal_cursor + args.batch_size]
                anneal_cursor += args.batch_size
                batch_np = np.asarray(packed_anneal[idx_slice], dtype=np.int64)
                x = torch.from_numpy(batch_np).to("cuda", non_blocking=True)
                loss = model(input_ids=x, labels=x).loss / args.grad_accum
                loss.backward()
                step_loss += float(loss.item())
        else:
            base_idx = (step - 1) * seqs_per_step
            for g in range(args.grad_accum):
                idx_slice = order_main[
                    base_idx + g * args.batch_size : base_idx + (g + 1) * args.batch_size
                ]
                batch_np = np.asarray(packed_main[idx_slice], dtype=np.int64)
                x = torch.from_numpy(batch_np).to("cuda", non_blocking=True)
                loss = model(input_ids=x, labels=x).loss / args.grad_accum
                loss.backward()
                step_loss += float(loss.item())

        gn = opt_wrap.step(max_grad_norm=1.0)

        loss_window += step_loss
        steps_window += 1
        toks_window += toks_per_step

        if step == 3:
            torch.cuda.synchronize()
            t_window = time.perf_counter()
            toks_window = 0

        if step % args.log_steps == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            tok_s = toks_window / dt if toks_window > 0 else 0.0
            est_tf = (6.0 * active_params * tok_s) / 1e12
            avg_loss = loss_window / max(1, steps_window)
            eta_min = (
                ((total_steps - step) * toks_per_step / max(1.0, tok_s)) / 60.0
                if tok_s > 0
                else 0.0
            )
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            phase = "ANNEAL" if in_anneal else "STABLE"
            print(
                f"step {step:4d}/{total_steps} [{phase}] ({step / steps_per_epoch:.2f} ep) | "
                f"loss={avg_loss:.4f} | gn={gn:.2f} | lr={args.lr * mult:.2e} | "
                f"{tok_s:7,.0f} tok/s ({est_tf:6.1f} TF) | "
                f"vram={peak_gb:.1f} GiB | ETA={eta_min:.1f}m",
                flush=True,
            )
            t_window = now
            toks_window = 0
            loss_window = 0.0
            steps_window = 0

        did_pause = False
        if args.stable_trunk_dir is not None and step == decay_start_step:
            print(
                f"[frontier_cpt] Saving WSD Stable Trunk at step {step} -> {args.stable_trunk_dir}",
                flush=True,
            )
            save_clean_bf16_checkpoint(model, tokenizer, args.stable_trunk_dir)
            did_pause = True

        if step % args.eval_steps == 0 or step == total_steps:
            val_m = eval_nll_buckets(
                model,
                tokenizer,
                args.val_parquet,
                args.benchmarks_json,
                max_seq_length=args.max_seq_length,
            )
            val_entry: dict[str, Any] = {
                **val_m,
                "step": step,
                "phase": "anneal" if in_anneal else "stable",
                "epoch": round(step / steps_per_epoch, 3),
            }
            history.append(val_entry)
            print(f"[frontier_cpt] VAL step {step}: {json.dumps(val_entry)}", flush=True)
            did_pause = True

        if args.save_steps > 0 and step % args.save_steps == 0 and step < total_steps:
            ckpt_dir = args.output_dir / f"ckpt_step{step}"
            print(f"[frontier_cpt] Saving intermediate clean bf16 ckpt -> {ckpt_dir}", flush=True)
            save_clean_bf16_checkpoint(model, tokenizer, ckpt_dir)
            for old in sorted(args.output_dir.glob("ckpt_step*")):
                if old != ckpt_dir and old.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
            did_pause = True

        if did_pause:
            torch.cuda.synchronize()
            t_window = time.perf_counter()
            toks_window = 0

    print(f"[frontier_cpt] Saving final clean bf16 checkpoint -> {args.output_dir}", flush=True)
    save_clean_bf16_checkpoint(model, tokenizer, args.output_dir)

    for old in sorted(args.output_dir.glob("ckpt_step*")):
        if old.is_dir():
            shutil.rmtree(old, ignore_errors=True)

    summary = {
        "stage": "frontier_wsd_2phase_cpt",
        "base_model": args.base_model,
        "precision": args.precision,
        "fp32_master_weights": args.fp32_master_weights,
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "variant_coherent_ratio": args.variant_coherent_ratio,
        "anneal_swap": packed_anneal is not None,
        "lr": args.lr,
        "adam_lr": args.adam_lr,
        "embed_lr": args.embed_lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "total_steps": total_steps,
        "decay_start_step": decay_start_step,
        "total_tokens": total_steps * toks_per_step,
        "kernel_info": kernel_info,
        "opt_counts": opt_counts,
        "pre_val": pre_val,
        "val_history": history,
        "final_val": history[-1] if history else {},
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "train_only_min": round((time.perf_counter() - t_train) / 60.0, 2),
    }
    (args.output_dir / "stage1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[frontier_cpt] DONE in {summary['elapsed_min']} min!", flush=True)


if __name__ == "__main__":
    main()
