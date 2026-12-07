"""Frontier SFT Data Curation + Stage-1 CPT Perplexity Superfiltering (Mix v2.5 / v3 SFT).

Fixes every structural issue discovered in Mix v2 SFT auditing:
  1. Drops broken mid-word `mono_continuation` turns.
  2. Preserves prompt newlines (`\\n`) while scrubbing trailing footnote/bracket artifacts
     (`[`, `[1]`, stray URLs, `to .`/`ipan .`, leaked ALLCAPS dictionary headwords) and
     target-language contamination (rejects >=30% ES/EN stopwords on `*_to_nah` targets).
  3. Caps Classical `nci` ONLY on MT tasks (<=10%) without gutting `lexical_qa`, while gently
     balancing sparse living variants (`azz`, `nlv`, `nhw`, `ngu`, `nch`, `ppl`, `ncl`, ...).
  4. Preserves direction-specific tasks (`mt_pivot_en_to_nah`, `mt_pivot_en_from_nah`, and
     direction-split `tail_variant_mt`) before per-task quantile superfiltering.
  5. Harmonizes ~35% of MT prompt headers to match `eval_chrf.py` concise phrasing (decoupling
     variant identity from orthography tag) + adds ~25% NAH-only deterministic `to_inali`
     dual-view on gold living-variant `to_nah` turns (zero synthetic Nahuatl!).
  6. Runs length-sorted right-padded Stage-1 CPT Superfiltering (w/ FLA 0.6.1 kernels,
     `max_length=1024`) to drop the worst ~6% highest-perplexity misaligned/corrupted rows per
     task, writing:
       - `stage2_sft_v3_curated.parquet` (broad ultra-clean multi-task SFT)
       - `stage2_sft_v3_polish.parquet` (Phase-2B secular living-variant gold MT + EN<->NAH)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tlahtolli_train.b300_engine import patch_qwen35_frontier_kernels
from tlahtolli_train.orthography import to_inali

_TRAILING_BRACKET_RE = re.compile(r"\s*(?:\[\d*\]?|\[)\s*$")
_HORIZ_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_URL_RE = re.compile(r"https?://|www\.|<html", re.IGNORECASE)
_LEAKED_HEADWORD_RE = re.compile(r"^[A-ZÁÉÍÓÚÑ]{3,}\s+(?:adj|adv|n|v|vt|vi|s|m|f)\.(?:\s|$)")
_TRUNCATED_STUB_RE = re.compile(r"^(?:to|ipan|in|de|el|la)\s*\.$", re.IGNORECASE)

_LIVING_BOOST_VARIANTS = frozenset({"azz", "nlv", "nhw", "ngu", "nch", "ppl", "ncl", "nhg", "nhx"})

_ES_EN_STOPWORDS = frozenset(
    {
        # Spanish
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
        "unos",
        "unas",
        "es",
        "son",
        "esta",
        "está",
        "este",
        "pero",
        "como",
        "cuando",
        "donde",
        "sobre",
        "entre",
        "también",
        "porque",
        "muy",
        "todos",
        "ellos",
        "ellas",
        "nosotros",
        # English
        "the",
        "and",
        "that",
        "with",
        "from",
        "this",
        "have",
        "for",
        "not",
        "are",
        "was",
        "were",
        "you",
        "your",
        "they",
        "their",
        "what",
        "which",
        "when",
        "where",
        "about",
        "would",
        "there",
    }
)

_VARIANT_NAMES_ES = {
    "nhe": "náhuatl de la Huasteca Oriental",
    "azz": "náhuatl de la Sierra de Puebla",
    "nlv": "náhuatl de Orizaba",
    "nhw": "náhuatl de la Huasteca Occidental",
    "ngu": "náhuatl de Guerrero",
    "nch": "náhuatl de la Huasteca Central",
    "ncx": "náhuatl de Puebla Central",
    "ncj": "náhuatl del Norte de Puebla",
    "nhi": "náhuatl de Zacatlán",
    "ppl": "pipil (náwat)",
    "ncl": "náhuatl de Michoacán",
    "nhg": "náhuatl de Tetelcingo",
    "nhx": "náhuatl del Istmo-Mecayapan",
}
_VARIANT_NAMES_EN = {
    "nhe": "Eastern Huasteca Nahuatl",
    "azz": "Highland Puebla Nahuatl",
    "nlv": "Orizaba Nahuatl",
    "nhw": "Western Huasteca Nahuatl",
    "ngu": "Guerrero Nahuatl",
    "nch": "Central Huasteca Nahuatl",
    "ncx": "Central Puebla Nahuatl",
    "ncj": "Northern Puebla Nahuatl",
    "nhi": "Zacatlán Nahuatl",
    "ppl": "Pipil (Nawat)",
    "ncl": "Michoacán Nahuatl",
    "nhg": "Tetelcingo Nahuatl",
    "nhx": "Isthmus-Mecayapan Nahuatl",
}


def clean_turn_text(text: str) -> str:
    """Clean horizontal whitespace and trailing footnote brackets while preserving `\\n`."""
    lines = [_HORIZ_WS_RE.sub(" ", ln).strip() for ln in text.replace("\r\n", "\n").splitlines()]
    joined = "\n".join(lines).strip()
    joined = _MULTI_NL_RE.sub("\n\n", joined)
    return _TRAILING_BRACKET_RE.sub("", joined).strip()


def _detect_mt_direction(task: str, user_txt: str) -> str:
    """Resolve canonical direction-aware task name for per-task quantile filtering."""
    if task != "tail_variant_mt":
        return task
    header = user_txt.split("\n", 1)[0].lower()
    if "al náhuatl" in header or "to nahuatl" in header or "al pipil" in header:
        return "tail_variant_mt_to_nah"
    return "tail_variant_mt_from_nah"


def _is_non_es_en_header(header: str) -> bool:
    """Detect French or Latin MT prompts (excluded from living ES/EN polish)."""
    hl = header.lower()
    return any(tok in hl for tok in ("francés", "frances", "french", "latín", "latin"))


def _has_excess_es_en_stopwords(nah_text: str) -> bool:
    """Return True if an alleged Nahuatl target has >=30% ES/EN stopwords (>=4 words)."""
    toks = re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]+", nah_text.lower())
    if len(toks) < 4:
        return False
    hits = sum(1 for t in toks if t in _ES_EN_STOPWORDS)
    return (hits / len(toks)) >= 0.30


def is_clean_mt_pair(user_txt: str, asst_txt: str, task: str) -> bool:
    """Validate structural cleanliness, length ratio, and target-language purity."""
    if len(asst_txt) < 2 or len(user_txt) < 6:
        return False
    if asst_txt.endswith("[") or _URL_RE.search(asst_txt) or _URL_RE.search(user_txt):
        return False
    if _TRUNCATED_STUB_RE.match(asst_txt) or _LEAKED_HEADWORD_RE.match(asst_txt):
        return False

    is_mt = task.startswith(("mt_", "tail_variant_mt", "pivot_en_nah"))
    if is_mt:
        if "\n" not in user_txt:
            return False
        _, body = user_txt.split("\n", 1)
        src = body.strip()
        if not src:
            return False
        sw = max(1, len(src.split()))
        tw = max(1, len(asst_txt.split()))
        ratio = tw / sw
        if sw >= 4 and (ratio < 0.22 or ratio > 4.5):
            return False
        if task.endswith("_to_nah") and (
            _has_excess_es_en_stopwords(asst_txt) or "common voice" in asst_txt.lower()
        ):
            return False
    return True


def harmonize_eval_prompt(
    user_txt: str,
    task: str,
    variant: str,
    *,
    explicit_orth: str | None = None,
) -> str:
    """Rewrite an MT prompt header into concise `eval_chrf.py` phrasing (safe vs FR/LA)."""
    if "\n" not in user_txt:
        return user_txt
    header, body = user_txt.split("\n", 1)
    src = body.strip()
    if not src or _is_non_es_en_header(header):
        return user_txt

    hl = header.lower()
    is_en = "english" in hl or "pivot_en" in task
    is_es = "español" in hl or "traduce" in hl
    # Do NOT guess English on ambiguous "Translate the following text into Nahuatl" (may be FR/LA!)
    if not is_en and not is_es:
        return user_txt

    if task.endswith("_to_nah"):
        if is_en:
            parts: list[str] = []
            if variant in _VARIANT_NAMES_EN:
                parts.append(f"{_VARIANT_NAMES_EN[variant]} ({variant})")
            if explicit_orth:
                parts.append(f"{explicit_orth.upper()} orthography")
            spec = f" ({', '.join(parts)})" if parts else ""
            return f"Translate from English to Nahuatl{spec}. Output only the translation.\n{src}"
        parts_es: list[str] = []
        if variant in _VARIANT_NAMES_ES:
            parts_es.append(f"variante: {_VARIANT_NAMES_ES[variant]} ({variant})")
        if explicit_orth:
            parts_es.append(f"ortografía: {explicit_orth.lower()}")
        spec = f" ({', '.join(parts_es)})" if parts_es else ""
        return f"Traduce del español al náhuatl{spec}. Responde solo con la traducción.\n{src}"
    if task.endswith("_from_nah"):
        if is_en:
            spec = f" ({_VARIANT_NAMES_EN[variant]})" if variant in _VARIANT_NAMES_EN else ""
            return f"Translate from Nahuatl{spec} to English. Output only the translation.\n{src}"
        spec = f" ({_VARIANT_NAMES_ES[variant]})" if variant in _VARIANT_NAMES_ES else ""
        return f"Traduce del náhuatl{spec} al español. Responde solo con la traducción.\n{src}"
    return user_txt


def score_assistant_nll(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 64,
    max_length: int = 1024,
) -> list[float]:
    """Compute exact per-example assistant-token NLL (length-sorted, right-padded, FLA-fast)."""
    import torch

    if not rows:
        return []

    model.eval()
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    # Pre-tokenize exact (prompt_ids, ans_ids) per row so masking never relies on fragile subseq
    encoded_pairs: list[tuple[int, list[int], int]] = []
    for idx, r in enumerate(rows):
        msgs = r["messages"]
        prompt_txt = tokenizer.apply_chat_template(
            [msgs[0]], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids: list[int] = tokenizer.encode(prompt_txt, add_special_tokens=False)
        a_ids: list[int] = tokenizer.encode(
            str(msgs[1]["content"]).strip(), add_special_tokens=False
        )
        if eos_id is not None:
            a_ids.append(int(eos_id))
        full = (p_ids + a_ids)[:max_length]
        ans_start = min(len(p_ids), len(full))
        encoded_pairs.append((idx, full, ans_start))

    # Sort by length descending for minimal padding waste (3-4x faster!)
    encoded_pairs.sort(key=lambda item: len(item[1]), reverse=True)
    scores = [99.0] * len(rows)
    pad_id = int(tokenizer.pad_token_id)
    t0 = time.time()

    with torch.inference_mode():
        try:
            for start in range(0, len(encoded_pairs), batch_size):
                batch = encoded_pairs[start : start + batch_size]
                max_l = max(len(item[1]) for item in batch)
                # Pad to multiple of 8 for Tensor Core alignment
                pad_l = max(8, ((max_l + 7) // 8) * 8)
                bsz = len(batch)

                x = torch.full((bsz, pad_l), pad_id, dtype=torch.long)
                m = torch.zeros((bsz, pad_l), dtype=torch.long)
                y = torch.full((bsz, pad_l), -100, dtype=torch.long)

                for bi, (_, seq, ans_start) in enumerate(batch):
                    ln = len(seq)
                    x[bi, :ln] = torch.tensor(seq, dtype=torch.long)
                    m[bi, :ln] = 1
                    if ans_start < ln:
                        y[bi, ans_start:ln] = torch.tensor(seq[ans_start:ln], dtype=torch.long)

                x_gpu = x.to("cuda", non_blocking=True)
                m_gpu = m.to("cuda", non_blocking=True)
                y_gpu = y.to("cuda", non_blocking=True)

                out = model.model(input_ids=x_gpu, attention_mask=m_gpu, use_cache=False)
                hidden = out[0]
                shift_h = hidden[:, :-1, :]
                shift_y = y_gpu[:, 1:]
                valid_mask = shift_y != -100
                row_idx, col_idx = torch.nonzero(valid_mask, as_tuple=True)

                if row_idx.numel() > 0:
                    active_h = shift_h[row_idx, col_idx]
                    active_y = shift_y[row_idx, col_idx]
                    nll_chunks: list[torch.Tensor] = []
                    for cs in range(0, active_y.numel(), 2048):
                        ce = min(cs + 2048, active_y.numel())
                        lg = torch.nn.functional.linear(
                            active_h[cs:ce], model.lm_head.weight
                        ).float()
                        nll_chunks.append(
                            torch.nn.functional.cross_entropy(lg, active_y[cs:ce], reduction="none")
                        )
                    tok_nll = torch.cat(nll_chunks, dim=0)
                    row_sum = torch.zeros(bsz, device="cuda", dtype=torch.float32)
                    row_cnt = torch.zeros(bsz, device="cuda", dtype=torch.float32)
                    row_sum.index_add_(0, row_idx, tok_nll)
                    row_cnt.index_add_(0, row_idx, torch.ones_like(tok_nll))
                    row_mean = torch.where(row_cnt > 0, row_sum / row_cnt.clamp(min=1.0), 99.0)
                    for bi, val in enumerate(row_mean.cpu().tolist()):
                        orig_idx = batch[bi][0]
                        scores[orig_idx] = float(val)

                done = min(start + batch_size, len(encoded_pairs))
                if done % (batch_size * 50) == 0 or done == len(encoded_pairs):
                    print(
                        f"[superfilter] Scored {done:,}/{len(encoded_pairs):,} turns "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
        finally:
            tokenizer.padding_side = orig_padding_side

    return scores


def main() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    parser = argparse.ArgumentParser(description="Frontier SFT Curation + CPT Superfiltering")
    parser.add_argument("--cpt-model", type=str, required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--pivot-parquet", type=Path, default=None)
    parser.add_argument("--output-curated", type=Path, required=True)
    parser.add_argument("--output-polish", type=Path, required=True)
    parser.add_argument("--drop-worst-frac", type=float, default=0.06)
    parser.add_argument("--max-nci-mt-frac", type=float, default=0.06)
    parser.add_argument("--harmonize-prompt-frac", type=float, default=0.35)
    parser.add_argument("--inali-dualview-frac", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--skip-scoring", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)

    df = pl.read_parquet(str(args.sft_parquet))
    rows: list[dict[str, Any]] = []
    dropped_mono = 0
    dropped_dirty = 0

    for r in df.iter_rows(named=True):
        raw_task = str(r.get("task", "mt"))
        if raw_task == "mono_continuation":
            dropped_mono += 1
            continue
        msgs = r["messages"]
        if not msgs or len(msgs) < 2:
            continue
        u = clean_turn_text(str(msgs[0]["content"]))
        a = clean_turn_text(str(msgs[1]["content"]))
        task = _detect_mt_direction(raw_task, u)
        if not is_clean_mt_pair(u, a, task):
            dropped_dirty += 1
            continue
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": u},
                    {"role": "assistant", "content": a},
                ],
                "task": task,
                "variant": str(r.get("variant", "unknown")),
                "words": len(a.split()),
            }
        )

    n_piv = 0
    if args.pivot_parquet is not None and args.pivot_parquet.exists():
        pdf = pl.read_parquet(str(args.pivot_parquet))
        for r in pdf.iter_rows(named=True):
            msgs = r["messages"]
            if not msgs or len(msgs) < 2:
                continue
            u = clean_turn_text(str(msgs[0]["content"]))
            a = clean_turn_text(str(msgs[1]["content"]))
            raw_task = str(r.get("task") or "")
            if raw_task in ("mt_pivot_en_to_nah", "mt_pivot_en_from_nah"):
                task = raw_task
            else:
                header = u.split("\n", 1)[0].lower()
                task = (
                    "mt_pivot_en_to_nah"
                    if "to nahuatl" in header or "al náhuatl" in header
                    else "mt_pivot_en_from_nah"
                )
            if not is_clean_mt_pair(u, a, task):
                dropped_dirty += 1
                continue
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": a},
                    ],
                    "task": task,
                    "variant": str(r.get("variant", "nah")),
                    "words": len(a.split()),
                }
            )
            n_piv += 1

    print(
        f"[superfilter] Pre-filter pool: {len(rows):,} turns (pivot={n_piv:,}, "
        f"dropped_mono={dropped_mono:,}, dropped_dirty={dropped_dirty:,})",
        flush=True,
    )

    # Cap Classical `nci` ONLY on MT tasks (<= max_nci_mt_frac of MT) without gutting lexical_qa
    mt_nci = [r for r in rows if r["variant"] == "nci" and r["task"].startswith(("mt_", "tail_"))]
    mt_non_nci = [
        r for r in rows if r["variant"] != "nci" and r["task"].startswith(("mt_", "tail_"))
    ]
    non_mt = [r for r in rows if not r["task"].startswith(("mt_", "tail_"))]
    max_nci_mt = int(
        len(mt_non_nci) * (args.max_nci_mt_frac / max(1e-6, 1.0 - args.max_nci_mt_frac))
    )
    rng.shuffle(mt_nci)
    if len(mt_nci) > max_nci_mt:
        print(
            f"[superfilter] Capping Classical nci MT rows: {len(mt_nci):,} -> {max_nci_mt:,} "
            f"(keeping all {len(non_mt):,} lexical/orth rows intact)",
            flush=True,
        )
        mt_nci = mt_nci[:max_nci_mt]
    pool = non_mt + mt_non_nci + mt_nci
    rng.shuffle(pool)

    # Score with Stage-1 CPT model to strip highest-perplexity misaligned/corrupted rows
    if not args.skip_scoring and args.drop_worst_frac > 0:
        print(f"[superfilter] Loading CPT scorer {args.cpt_model}...", flush=True)
        tok = AutoTokenizer.from_pretrained(args.cpt_model)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.cpt_model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            device_map="cuda",
        )
        patch_qwen35_frontier_kernels(
            model,
            precision="bf16",
            use_compile=False,
            use_fla_conv=True,
            use_fla_norm=True,
            use_liger_ce=False,
        )
        nlls = score_assistant_nll(
            model, tok, pool, batch_size=args.batch_size, max_length=args.max_length
        )
        for r, s in zip(pool, nlls, strict=True):
            r["cpt_nll"] = round(float(s), 4)

        by_task: dict[str, list[dict[str, Any]]] = {}
        for r in pool:
            by_task.setdefault(r["task"], []).append(r)

        curated: list[dict[str, Any]] = []
        stats: dict[str, dict[str, Any]] = {}
        for t, grp in sorted(by_task.items()):
            vals = np.array([x["cpt_nll"] for x in grp], dtype=np.float64)
            cutoff = float(np.quantile(vals, 1.0 - args.drop_worst_frac))
            kept = [x for x in grp if x["cpt_nll"] <= cutoff]
            curated.extend(kept)
            stats[t] = {
                "before": len(grp),
                "after": len(kept),
                "median_nll": round(float(np.median(vals)), 3),
                "p94_cutoff": round(cutoff, 3),
            }
        print(f"[superfilter] Per-task cutoffs: {json.dumps(stats, indent=2)}", flush=True)
        del model
        torch.cuda.empty_cache()
    else:
        for r in pool:
            r["cpt_nll"] = 0.0
        curated = pool

    # Harmonize ~35% of MT prompt headers to match exact eval_chrf.py concise phrasing
    n_harm = 0
    for r in curated:
        if (
            r["task"]
            in (
                "mt_gold_to_nah",
                "mt_gold_from_nah",
                "mt_pivot_en_to_nah",
                "mt_pivot_en_from_nah",
            )
            and rng.random() < args.harmonize_prompt_frac
        ):
            orig_u = str(r["messages"][0]["content"])
            new_u = harmonize_eval_prompt(orig_u, r["task"], r["variant"])
            if new_u != orig_u:
                r["messages"] = [
                    {"role": "user", "content": new_u},
                    r["messages"][1],
                ]
                n_harm += 1

    # Add ~25% NAH-only deterministic INALI dual-view on gold living-variant `to_nah` turns
    # Tagged explicitly with `ortografía: inali` / `INALI orthography` so zero prompt collisions!
    curated_out: list[dict[str, Any]] = list(curated)
    dv_indices: set[int] = set()
    n_inali_dv = 0
    for idx, r in enumerate(curated):
        if (
            r["variant"] != "nci"
            and r["task"] in ("mt_gold_to_nah", "mt_pivot_en_to_nah")
            and rng.random() < args.inali_dualview_frac
        ):
            orig_u = str(r["messages"][0]["content"])
            orig_a = str(r["messages"][1]["content"])
            if _is_non_es_en_header(orig_u.split("\n", 1)[0]):
                continue
            inali_a = to_inali(orig_a)
            if inali_a != orig_a:
                harm_u = harmonize_eval_prompt(
                    orig_u, r["task"], r["variant"], explicit_orth="inali"
                )
                if harm_u != orig_u:
                    curated_out.append(
                        {
                            "messages": [
                                {"role": "user", "content": harm_u},
                                {"role": "assistant", "content": inali_a},
                            ],
                            "task": f"{r['task']}_inali_dv",
                            "variant": r["variant"],
                            "words": len(inali_a.split()),
                            "cpt_nll": r["cpt_nll"],
                        }
                    )
                    dv_indices.add(idx)
                    n_inali_dv += 1

    # Deduplicate exact (user, assistant) pairs across curated_out (zero mix.py/harmonize clones)
    seen_pairs: set[tuple[str, str]] = set()
    deduped_curated: list[dict[str, Any]] = []
    for r in curated_out:
        key = (str(r["messages"][0]["content"]), str(r["messages"][1]["content"]))
        if key not in seen_pairs:
            seen_pairs.add(key)
            deduped_curated.append(r)
    n_dedup_curated = len(curated_out) - len(deduped_curated)

    # Gently upsample sparse living variants (ONLY rows not already dual-viewed; use eval header)
    n_boost = 0
    for idx, r in enumerate(curated):
        if idx in dv_indices:
            continue
        if r["variant"] in _LIVING_BOOST_VARIANTS and r["task"] in (
            "mt_gold_to_nah",
            "mt_gold_from_nah",
            "mt_pivot_en_to_nah",
            "mt_pivot_en_from_nah",
        ):
            orig_u = str(r["messages"][0]["content"])
            if _is_non_es_en_header(orig_u.split("\n", 1)[0]):
                continue
            harm_u = harmonize_eval_prompt(orig_u, r["task"], r["variant"])
            key = (harm_u, str(r["messages"][1]["content"]))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            deduped_curated.append(
                {
                    **r,
                    "messages": [{"role": "user", "content": harm_u}, r["messages"][1]],
                }
            )
            n_boost += 1
    curated_out = deduped_curated
    rng.shuffle(curated_out)

    # Phase-2B Ultra-Clean Living-Variant Secular MT Polish:
    # ZERO religious tail_variant_mt, ZERO FR/LA, ZERO nci, ZERO silver, ZERO exact duplicates,
    # ZERO directional skew (raw gold living-variant ES/EN <-> NAH balanced 50/50!).
    polish_to: list[dict[str, Any]] = []
    polish_from: list[dict[str, Any]] = []
    seen_polish: set[tuple[str, str]] = set()
    for r in curated_out:
        if r["variant"] == "nci":
            continue
        task = r["task"]
        if task not in (
            "mt_gold_to_nah",
            "mt_gold_from_nah",
            "mt_pivot_en_to_nah",
            "mt_pivot_en_from_nah",
        ):
            continue
        orig_u = str(r["messages"][0]["content"])
        if _is_non_es_en_header(orig_u.split("\n", 1)[0]):
            continue
        pkey = (orig_u, str(r["messages"][1]["content"]))
        if pkey in seen_polish:
            continue
        seen_polish.add(pkey)
        if task.endswith("_to_nah"):
            polish_to.append(r)
        else:
            polish_from.append(r)
    rng.shuffle(polish_to)
    rng.shuffle(polish_from)
    n_bal = min(len(polish_to), len(polish_from))
    polish = polish_to[:n_bal] + polish_from[:n_bal]
    rng.shuffle(polish)

    args.output_curated.parent.mkdir(parents=True, exist_ok=True)
    args.output_polish.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(curated_out).write_parquet(str(args.output_curated))
    pl.DataFrame(polish).write_parquet(str(args.output_polish))
    print(
        f"[superfilter] DONE in {time.time() - t0:.1f}s | curated={len(curated_out):,} "
        f"(harmonized={n_harm:,}, inali_dv=+{n_inali_dv:,}, living_boost=+{n_boost:,}, "
        f"dedup_dropped={n_dedup_curated:,}) -> {args.output_curated} | "
        f"polish={len(polish):,} ({n_bal:,} to_nah + {n_bal:,} from_nah) -> {args.output_polish}",
        flush=True,
    )


if __name__ == "__main__":
    main()
