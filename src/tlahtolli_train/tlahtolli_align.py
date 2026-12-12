"""Tlahtolli-Align: Two-Stage SOTA Nahuatl Parallel Document & Book Aligner.

Combines:
  1. Stage 1 — **`Tlahtolli-Embed`** bi-encoder + Artetxe & Schwenk (2019) ratio-margin scoring +
     **banded Vecalign-style Dynamic Programming** supporting `1:1`, `1:2`, `2:1`, `1:0`, `0:1`
     sentence alignments across full books/documents!
  2. Stage 2 (Optional `--qe-adapter` + `--qe-head`) — **`Tlahtolli-QE-4B-v1.5`** bidirectional
     cross-encoder verification scoring every shortlisted link, classifying output into
     `accepted` / `review` / `rejected` with full provenance for high-precision corpus ingestion!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tlahtolli_train.tlahtolli_embed import encode_texts, ratio_margin_matrix


def align_documents_dp(
    src_sents: list[str],
    tgt_sents: list[str],
    model: Any,
    tokenizer: Any,
    *,
    prefix: str = "",
    pool: str = "mean",
    batch_size: int = 128,
    band: int = 40,
    merge_penalty: float = 0.15,
    skip_penalty: float = -0.25,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Stage-1 Vecalign-style banded DP supporting 1:1, 1:2, 2:1, 1:0, 0:1 transitions."""
    n, m = len(src_sents), len(tgt_sents)
    if n == 0 or m == 0:
        return []

    # Encode 1-grams and adjacent 2-gram concatenations on both sides
    src_2 = [f"{src_sents[i]} {src_sents[i + 1]}" for i in range(max(0, n - 1))]
    tgt_2 = [f"{tgt_sents[j]} {tgt_sents[j + 1]}" for j in range(max(0, m - 1))]

    e_s1 = encode_texts(
        model, tokenizer, src_sents, prefix=prefix, pool=pool, batch_size=batch_size, device=device
    )
    e_t1 = encode_texts(
        model, tokenizer, tgt_sents, prefix=prefix, pool=pool, batch_size=batch_size, device=device
    )
    m_11 = ratio_margin_matrix(e_s1, e_t1, k=4)

    m_21 = (
        ratio_margin_matrix(
            encode_texts(
                model,
                tokenizer,
                src_2,
                prefix=prefix,
                pool=pool,
                batch_size=batch_size,
                device=device,
            ),
            e_t1,
            k=4,
        )
        if src_2
        else np.zeros((0, m), dtype=np.float64)
    )
    m_12 = (
        ratio_margin_matrix(
            e_s1,
            encode_texts(
                model,
                tokenizer,
                tgt_2,
                prefix=prefix,
                pool=pool,
                batch_size=batch_size,
                device=device,
            ),
            k=4,
        )
        if tgt_2
        else np.zeros((n, 0), dtype=np.float64)
    )

    def _util(margin: float, len_a: int, len_b: int) -> float:
        lr = min(len_a, len_b) / float(max(1, len_a, len_b))
        len_pen = 0.0 if lr >= 0.35 else -1.5 * (0.35 - lr)
        return 10.0 * (margin - 1.05) + len_pen

    neg_inf = -1e12
    dp = np.full((n + 1, m + 1), neg_inf, dtype=np.float64)
    back: dict[tuple[int, int], tuple[int, int, str, float]] = {}
    dp[0, 0] = 0.0
    slope = float(m) / float(max(1, n))

    for i in range(n + 1):
        center_j = round(i * slope)
        j_lo = max(0, center_j - band)
        j_hi = min(m, center_j + band)
        for j in range(j_lo, j_hi + 1):
            cur = dp[i, j]
            if cur <= neg_inf * 0.5:
                continue
            # 1:1
            if i < n and j < m:
                sc = _util(float(m_11[i, j]), len(src_sents[i]), len(tgt_sents[j]))
                if cur + sc > dp[i + 1, j + 1]:
                    dp[i + 1, j + 1] = cur + sc
                    back[(i + 1, j + 1)] = (i, j, "1:1", float(m_11[i, j]))
            # 2:1
            if i + 1 < n and j < m:
                sc = _util(float(m_21[i, j]), len(src_2[i]), len(tgt_sents[j])) - merge_penalty
                if cur + sc > dp[i + 2, j + 1]:
                    dp[i + 2, j + 1] = cur + sc
                    back[(i + 2, j + 1)] = (i, j, "2:1", float(m_21[i, j]))
            # 1:2
            if i < n and j + 1 < m:
                sc = _util(float(m_12[i, j]), len(src_sents[i]), len(tgt_2[j])) - merge_penalty
                if cur + sc > dp[i + 1, j + 2]:
                    dp[i + 1, j + 2] = cur + sc
                    back[(i + 1, j + 2)] = (i, j, "1:2", float(m_12[i, j]))
            # 1:0 skip
            if i < n and cur + skip_penalty > dp[i + 1, j]:
                dp[i + 1, j] = cur + skip_penalty
                back[(i + 1, j)] = (i, j, "1:0", 0.0)
            # 0:1 skip
            if j < m and cur + skip_penalty > dp[i, j + 1]:
                dp[i, j + 1] = cur + skip_penalty
                back[(i, j + 1)] = (i, j, "0:1", 0.0)

    # Backtrack from (n, m)
    links: list[dict[str, Any]] = []
    ci, cj = n, m
    while (ci, cj) != (0, 0) and (ci, cj) in back:
        pi, pj, kind, margin = back[(ci, cj)]
        if kind in ("1:1", "2:1", "1:2"):
            s_txt = " ".join(src_sents[pi:ci]).strip()
            t_txt = " ".join(tgt_sents[pj:cj]).strip()
            links.append(
                {
                    "src_span": [pi, ci],
                    "tgt_span": [pj, cj],
                    "type": kind,
                    "src": s_txt,
                    "tgt": t_txt,
                    "margin": round(margin, 4),
                    "len_ratio": round(
                        min(len(s_txt), len(t_txt)) / float(max(1, len(s_txt), len(t_txt))),
                        3,
                    ),
                }
            )
        ci, cj = pi, pj
    links.reverse()
    return links


def verify_links_with_qe4b(
    links: list[dict[str, Any]],
    *,
    qe_backbone: str,
    qe_adapter: Path,
    qe_head: Path,
    src_lang: str,
    tgt_lang: str,
    variant: str,
    mixed_links: bool = False,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Stage-2 Bidirectional `Tlahtolli-QE-4B-v1.5` cross-encoder verification filter!"""
    from safetensors.torch import load_file

    from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, load_qwen35_4b
    from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all

    qm, qtok = load_qwen35_4b(qe_backbone, device="cuda:0", grad_ckpt=False)
    apply_4b_rslora(qm, r=32, alpha=64.0)
    sd = load_file(str(qe_adapter / "adapter_4b.safetensors"), device="cuda:0")
    if mixed_links and set(sd) != {k for k, p in qm.named_parameters() if p.requires_grad}:
        raise ValueError("QE adapter keys do not match the loaded rsLoRA backbone")
    qm.load_state_dict(sd, strict=False)
    lm = getattr(qm, "model", qm)
    if hasattr(lm, "language_model"):
        lm = lm.language_model
    dm = int(qm.get_input_embeddings().weight.shape[1])
    hd = torch.nn.Sequential(
        torch.nn.LayerNorm(dm),
        torch.nn.Linear(dm, 512),
        torch.nn.GELU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(512, 1),
    ).to("cuda:0")
    hd.load_state_dict(torch.load(qe_head, map_location="cuda:0"))

    # Mixed corpus shards share one model load across directions and varieties.
    fwd_txts: list[str] = []
    rev_txts: list[str] = []
    for lk in links:
        sl, tl, var = (
            (lk["src_lang"], lk["tgt_lang"], lk["variant"])
            if mixed_links
            else (src_lang, tgt_lang, variant)
        )
        fwd_txts.append(format_qe4b_text(lk["src"], lk["tgt"], sl, tl, var))
        rev_txts.append(format_qe4b_text(lk["tgt"], lk["src"], tl, sl, var))
    sf = score_qe4b_all(lm, hd, qtok, fwd_txts, batch_size=batch_size)
    sr = score_qe4b_all(lm, hd, qtok, rev_txts, batch_size=batch_size)

    out: list[dict[str, Any]] = []
    for lk, qf, qr in zip(links, sf, sr, strict=True):
        q_bi = 0.5 * (qf + qr)
        q_prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, q_bi))))
        status = (
            "accepted"
            if (lk["margin"] >= 1.08 and q_bi >= 0.35 and lk["len_ratio"] >= 0.35)
            else ("review" if (lk["margin"] >= 1.02 and q_bi >= -0.25) else "rejected")
        )
        out.append(
            {
                **lk,
                "qe_fwd": round(qf, 4),
                "qe_rev": round(qr, 4),
                "qe_bi": round(q_bi, 4),
                "qe_prob": round(q_prob, 4),
                "status": status,
            }
        )
    return out


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    p = argparse.ArgumentParser(description="Tlahtolli-Align: Two-Stage Nahuatl Document Aligner")
    p.add_argument("--embed-model", required=True)
    p.add_argument("--prefix", default="")
    p.add_argument("--src-file", type=Path, required=True)
    p.add_argument("--tgt-file", type=Path, required=True)
    p.add_argument("--src-lang", default="es")
    p.add_argument("--tgt-lang", default="nah")
    p.add_argument("--variant", default="nhe")
    p.add_argument("--band", type=int, default=40)
    p.add_argument("--qe-backbone", default="")
    p.add_argument("--qe-adapter", type=Path, default=None)
    p.add_argument("--qe-head", type=Path, default=None)
    p.add_argument("--output-jsonl", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    src_sents = [
        ln.strip() for ln in args.src_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    tgt_sents = [
        ln.strip() for ln in args.tgt_file.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    print(f"[align] Loaded {len(src_sents)} src x {len(tgt_sents)} tgt sentences", flush=True)

    tok = AutoTokenizer.from_pretrained(args.embed_model)
    emb_m = AutoModel.from_pretrained(args.embed_model, dtype=torch.bfloat16).to("cuda:0")
    links = align_documents_dp(
        src_sents, tgt_sents, emb_m, tok, prefix=args.prefix, band=args.band, device="cuda:0"
    )
    del emb_m
    torch.cuda.empty_cache()

    if args.qe_backbone and args.qe_adapter is not None and args.qe_head is not None:
        links = verify_links_with_qe4b(
            links,
            qe_backbone=args.qe_backbone,
            qe_adapter=args.qe_adapter,
            qe_head=args.qe_head,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            variant=args.variant,
        )
    else:
        for lk in links:
            lk["status"] = "accepted" if lk["margin"] >= 1.08 else "review"

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for lk in links:
            fout.write(json.dumps(lk, ensure_ascii=False) + "\n")

    acc = sum(1 for lk in links if lk["status"] == "accepted")
    rev = sum(1 for lk in links if lk["status"] == "review")
    print(
        f"[align] DONE in {time.time() - t0:.1f}s | {len(links)} links "
        f"(accepted={acc}, review={rev}, rejected={len(links) - acc - rev}) -> {args.output_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
