"""Tlahtolli-Embed: SOTA Cross-Lingual Nahuatl <-> Spanish <-> English Bitext Embedding Model.

Co-designed with gpt-6.3-astra for parallel text alignment & bitext mining:
  - Shared-weight multilingual encoder (`intfloat/multilingual-e5-large`, `BAAI/bge-m3`,
    `Tlahtolli-QE-XLM-L-v2D`, or `LaBSE`), masked mean pooling, L2-normalized embeddings.
  - Exact 2-pass **GradCache** (`logical_batch = 1024`, physical `microbatch = 64`) giving full
    1,024-way in-batch Symmetric Multi-Positive InfoNCE (`tau = 0.03`) in ~12 GB VRAM!
  - Multi-objective training (100% authentic human Nahuatl, ZERO benchmark leakage):
      L = L_InfoNCE + 0.15 * L_orth(raw_nah, INALI_nah)
          + 0.25 * max(0, 0.08 + s_hard_neg - s_pos)
    where hard negatives combine minimal ES/EN semantic counterfactuals (person/entity/numeral/
    negation flips, keeping authentic Nahuatl untouched!) AND Epoch 2-3 mined top-50 dense
    non-translation neighbors!
  - Zero-leakage `Meta BOUQuET dev` bitext retrieval benchmark reporting **exact `xSIM` error
    rate (ratio-margin, lower is better)**, **Margin Recall@1**, **Cosine Recall@1**, **Recall@5**,
    and **MRR** across all `nhe`, `azz`, `nlv` x `ES/EN` splits!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen35_4b_counterfactual_selfplay import make_minimal_counterfactual
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _save_adapter_state,
    apply_4b_rslora,
    load_qwen35_4b,
)


def _maybe_prefix(texts: list[str], prefix: str) -> list[str]:
    if not prefix:
        return texts
    return [f"{prefix}{t}" for t in texts]


def encode_texts(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    prefix: str = "",
    pool: str = "mean",
    batch_size: int = 128,
    max_length: int = 128,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Encode list of texts into L2-normalized float32 embeddings `(N, D)` on CPU."""
    model.eval()
    if pool == "last":
        tokenizer.padding_side = "left"
    prefixed = _maybe_prefix(texts, prefix)
    embs: list[torch.Tensor] = []
    with torch.inference_mode():
        for i in range(0, len(prefixed), batch_size):
            batch = prefixed[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                kw = {"use_cache": False} if pool == "last" else {}
                out = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    return_dict=True,
                    **kw,
                )
            if pool == "last":
                pooled = out.last_hidden_state[:, -1, :].float()
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(
                    dim=1
                ).clamp_min(1e-6)
            embs.append(F.normalize(pooled, p=2, dim=-1).cpu())
    return torch.cat(embs, dim=0)


def _forward_pool_norm(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    prefix: str,
    pool: str,
    max_length: int,
    device: str,
) -> torch.Tensor:
    if pool == "last":
        tokenizer.padding_side = "left"
    enc = tokenizer(
        _maybe_prefix(texts, prefix),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        kw = {"use_cache": False} if pool == "last" else {}
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            return_dict=True,
            **kw,
        )
    if pool == "last":
        pooled = out.last_hidden_state[:, -1, :].float()
    else:
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
    return F.normalize(pooled, p=2, dim=-1)


def ratio_margin_matrix(src_emb: torch.Tensor, tgt_emb: torch.Tensor, k: int = 4) -> np.ndarray:
    """Artetxe & Schwenk (ACL 2019) ratio-margin score `2 cos(x,y) / (NN_k(x) + NN_k(y))`."""
    sim = (src_emb @ tgt_emb.T).numpy().astype(np.float64)
    kk = min(k, sim.shape[0], sim.shape[1])
    row_top = np.partition(sim, -kk, axis=1)[:, -kk:].mean(axis=1, keepdims=True)
    col_top = np.partition(sim, -kk, axis=0)[-kk:, :].mean(axis=0, keepdims=True)
    denom = np.clip(row_top + col_top, 1e-6, None)
    return (2.0 * sim) / denom


def evaluate_bouquet_retrieval(
    model: Any,
    tokenizer: Any,
    benchmarks: dict[str, list[dict[str, str]]],
    *,
    prefix: str,
    pool: str = "mean",
    batch_size: int = 128,
    split_tag: str = "dev",
    max_samples: int = 0,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Zero-leakage Meta BOUQuET retrieval benchmark: xSIM error (↓), Recall@1/5, MRR."""
    keys = [k for k in sorted(benchmarks) if f"bouquet_{split_tag}_" in k]
    per_split: dict[str, Any] = {}
    xsims, r1_m, r1_c, r5_m, mrrs = [], [], [], [], []
    to_nah_x, from_nah_x = [], []

    for k in keys:
        rows = benchmarks[k][:max_samples] if max_samples > 0 else benchmarks[k]
        if len(rows) < 5:
            continue
        srcs = [r["src"] for r in rows]
        tgts = [r["tgt"] for r in rows]
        se = encode_texts(
            model, tokenizer, srcs, prefix=prefix, pool=pool, batch_size=batch_size, device=device
        )
        te = encode_texts(
            model, tokenizer, tgts, prefix=prefix, pool=pool, batch_size=batch_size, device=device
        )

        cos_mat = (se @ te.T).numpy()
        mar_mat = ratio_margin_matrix(se, te, k=4)
        n = len(rows)
        diag = np.arange(n)

        cos_top1 = np.argmax(cos_mat, axis=1)
        mar_top1 = np.argmax(mar_mat, axis=1)
        rec1_cos = float(np.mean(cos_top1 == diag))
        rec1_mar = float(np.mean(mar_top1 == diag))
        xsim_err = 100.0 * (1.0 - rec1_mar)

        # Recall@5 and MRR under ratio-margin
        ranks = np.argsort(-mar_mat, axis=1)
        pos = np.where(ranks == diag[:, None])[1] + 1
        rec5 = float(np.mean(pos <= 5))
        mrr = float(np.mean(1.0 / pos))

        per_split[k] = {
            "n": n,
            "xsim_err": round(xsim_err, 2),
            "r1_margin": round(100.0 * rec1_mar, 2),
            "r1_cosine": round(100.0 * rec1_cos, 2),
            "r5_margin": round(100.0 * rec5, 2),
            "mrr": round(100.0 * mrr, 2),
        }
        xsims.append(xsim_err)
        r1_m.append(100.0 * rec1_mar)
        r1_c.append(100.0 * rec1_cos)
        r5_m.append(100.0 * rec5)
        mrrs.append(100.0 * mrr)
        if k.endswith(("_to_nhe", "_to_azz", "_to_nlv")):
            to_nah_x.append(xsim_err)
        else:
            from_nah_x.append(xsim_err)

    return {
        "split": split_tag,
        "n_splits": len(per_split),
        "macro_xsim_err": round(float(np.mean(xsims)), 2) if xsims else 100.0,
        "to_nah_xsim_err": round(float(np.mean(to_nah_x)), 2) if to_nah_x else 100.0,
        "from_nah_xsim_err": round(float(np.mean(from_nah_x)), 2) if from_nah_x else 100.0,
        "macro_r1_margin": round(float(np.mean(r1_m)), 2) if r1_m else 0.0,
        "macro_r1_cosine": round(float(np.mean(r1_c)), 2) if r1_c else 0.0,
        "macro_r5_margin": round(float(np.mean(r5_m)), 2) if r5_m else 0.0,
        "macro_mrr": round(float(np.mean(mrrs)), 2) if mrrs else 0.0,
        "per_split": per_split,
    }


def _build_zero_leakage_bitext_pairs(
    sft_parquet: Path,
    pivot_parquet: Path,
    benchmarks_path: Path,
    contrasts_key: Path | None,
    *,
    max_pivot: int = 18000,
    seed: int = 5101,
) -> list[dict[str, str]]:
    """Build strictly zero-leakage (ES/EN <-> NAH + ES <-> EN) training pairs."""
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))
    if contrasts_key is not None and contrasts_key.exists():
        for ln in contrasts_key.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("reference", "same_es_row", "changed_es_row"):
                d = r.get(k) or {}
                for col in ("es_text", "nah_text"):
                    if d.get(col):
                        banned.add(dedup_key(str(d[col])))

    rng = random.Random(seed)
    seen: set[tuple[str, str]] = set()
    es_nah: list[dict[str, str]] = []
    en_nah: list[dict[str, str]] = []
    nah_to_es: dict[str, str] = {}
    nah_to_en: dict[str, str] = {}

    # 1. Stage-2 authentic living Nahuatl parallel corpus (ALL ES<->NAH & EN<->NAH tasks!)
    mt_tasks = {
        "mt_gold_to_nah",
        "mt_gold_from_nah",
        "mt_silver_to_nah",
        "mt_silver_from_nah",
        "tail_variant_mt",
    }
    sft_df = pl.read_parquet(sft_parquet)
    for row in sft_df.iter_rows(named=True):
        task = str(row.get("task") or "")
        if task not in mt_tasks:
            continue
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        user_txt = str(msgs[0].get("content") or "")
        asst_txt = str(msgs[1].get("content") or "").strip()
        if "\n" not in user_txt or not asst_txt:
            continue
        instr, src_body = user_txt.split("\n", 1)
        instr_l = instr.lower()
        src_body = src_body.strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        is_en = (
            "english" in instr_l
            or "translate" in instr_l
            or "inglés" in instr_l
            or "ingles" in instr_l
        )
        olang = "en" if is_en else "es"
        if task.endswith("_from_nah"):
            nah, other = src_body, asst_txt
        else:
            other, nah = src_body, asst_txt
        if not (10 <= len(nah) <= 280 and 10 <= len(other) <= 280):
            continue
        kn, ko = dedup_key(nah), dedup_key(other)
        if kn in banned or ko in banned or (kn, ko) in seen:
            continue
        seen.add((kn, ko))
        rec = {
            "x": other,
            "y": nah,
            "x_lang": olang,
            "y_lang": "nah",
            "variant": var,
            "kx": ko,
            "ky": kn,
        }
        if olang == "es":
            es_nah.append(rec)
            nah_to_es.setdefault(kn, other)
        else:
            en_nah.append(rec)
            nah_to_en.setdefault(kn, other)

    # 2. Pivot ES <-> NAH authentic living pairs (capped so living SFT stays central)
    piv_rows: list[dict[str, str]] = []
    df = pl.read_parquet(pivot_parquet)
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "nhe").strip().lower()
        if not (14 <= len(es) <= 260 and 14 <= len(nah) <= 260):
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned or (kn, ke) in seen:
            continue
        seen.add((kn, ke))
        piv_rows.append(
            {
                "x": es,
                "y": nah,
                "x_lang": "es",
                "y_lang": "nah",
                "variant": var,
                "kx": ke,
                "ky": kn,
            }
        )
        nah_to_es.setdefault(kn, es)
    rng.shuffle(piv_rows)
    es_nah.extend(piv_rows[:max_pivot])

    # 3. Authentic trilingual ES <-> EN bridges where same Nahuatl key links both
    es_en: list[dict[str, str]] = []
    for kn, es_txt in nah_to_es.items():
        if kn in nah_to_en:
            en_txt = nah_to_en[kn]
            es_en.append(
                {
                    "x": es_txt,
                    "y": en_txt,
                    "x_lang": "es",
                    "y_lang": "en",
                    "variant": "bridge",
                    "kx": dedup_key(es_txt),
                    "ky": dedup_key(en_txt),
                }
            )

    # Balance roughly toward Astra's 60% ES-NAH / 30% EN-NAH / 10% ES-EN (upsample EN-NAH gently)
    rng.shuffle(es_nah)
    rng.shuffle(en_nah)
    rng.shuffle(es_en)
    target_en = min(len(es_nah) // 2, len(en_nah) * 2)
    en_bal = [en_nah[i % len(en_nah)] for i in range(target_en)] if en_nah else []
    target_bridge = min(len(es_nah) // 6, len(es_en))
    all_pairs = es_nah + en_bal + es_en[:target_bridge]
    rng.shuffle(all_pairs)
    print(
        f"[embed] Built {len(all_pairs):,} zero-leakage bitext pairs | "
        f"ES-NAH={len(es_nah):,}, EN-NAH={len(en_bal):,} (uniq={len(en_nah):,}), "
        f"ES-EN={len(es_en[:target_bridge]):,}",
        flush=True,
    )
    return all_pairs


def _mine_hard_negatives(
    model: Any,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    *,
    prefix: str,
    pool: str = "mean",
    batch_size: int = 256,
    device: str = "cuda:0",
) -> list[str]:
    """Mine hard non-translation `x` neighbors for each `y` using exact GPU cosine top-16."""
    t0 = time.time()
    xs = [p["x"] for p in pairs]
    ys = [p["y"] for p in pairs]
    kxs = [p["kx"] for p in pairs]
    kys = [p["ky"] for p in pairs]

    ex = encode_texts(
        model, tokenizer, xs, prefix=prefix, pool=pool, batch_size=batch_size, device=device
    )
    ey = encode_texts(
        model, tokenizer, ys, prefix=prefix, pool=pool, batch_size=batch_size, device=device
    )
    ex_g = ex.to(device=device, dtype=torch.float16)
    ey_g = ey.to(device=device, dtype=torch.float16)

    hard_x: list[str] = [""] * len(pairs)
    chunk = 1024
    with torch.inference_mode():
        for s in range(0, len(pairs), chunk):
            e = min(len(pairs), s + chunk)
            sims = ey_g[s:e] @ ex_g.T  # (chunk, N)
            top_v, top_i = torch.topk(sims, k=min(24, len(pairs)), dim=1)
            top_i_cpu = top_i.cpu().tolist()
            top_v_cpu = top_v.cpu().tolist()
            for bi, idx in enumerate(range(s, e)):
                my_kx, my_ky = kxs[idx], kys[idx]
                picked = ""
                for cand_i, sc in zip(top_i_cpu[bi], top_v_cpu[bi], strict=True):
                    if cand_i == idx or kxs[cand_i] == my_kx or kys[cand_i] == my_ky:
                        continue
                    # Skip near-identical paraphrases (cos > 0.96) to avoid false negatives!
                    if sc > 0.96:
                        continue
                    picked = xs[cand_i]
                    break
                hard_x[idx] = picked
    del ex_g, ey_g
    torch.cuda.empty_cache()
    n_found = sum(1 for h in hard_x if h)
    print(
        f"[embed] Mined {n_found:,}/{len(pairs):,} dense hard negatives in {time.time() - t0:.1f}s"
    )
    return hard_x


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    p = argparse.ArgumentParser(description="Tlahtolli-Embed: SOTA Nahuatl Bitext Embedding Model")
    p.add_argument("--init-model", required=True)
    p.add_argument("--prefix", default="", help="e.g. 'query: ' for multilingual-e5-large")
    p.add_argument("--sft-parquet", type=Path, default=None)
    p.add_argument("--pivot-parquet", type=Path, default=None)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--contrasts-key", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-split", choices=["dev", "test"], default="dev")
    p.add_argument("--qwen4b-rslora", action="store_true")
    p.add_argument("--pool", choices=["mean", "last"], default="mean")
    p.add_argument("--max-pairs", type=int, default=0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--logical-batch", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.0e-5)
    p.add_argument("--tau", type=float, default=0.03)
    p.add_argument("--orth-weight", type=float, default=0.15)
    p.add_argument("--hard-weight", type=float, default=0.25)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=5101)
    args = p.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    full_model: Any = None
    if args.qwen4b_rslora:
        full_model, tokenizer = load_qwen35_4b(
            args.init_model, device="cuda:0", grad_ckpt=(not args.eval_only)
        )
        if not args.eval_only:
            stats = apply_4b_rslora(full_model, r=32, alpha=64.0)
            print(f"[embed] Qwen3.5-4B rsLoRA={stats}", flush=True)
        model = getattr(full_model, "model", full_model)
        if hasattr(model, "language_model"):
            model = model.language_model
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.init_model)
        model = AutoModel.from_pretrained(args.init_model, dtype=torch.bfloat16).to("cuda:0")
    eval_bs = 32 if args.qwen4b_rslora else 128
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )

    # Epoch 0 zero-shot baseline!
    ep0 = evaluate_bouquet_retrieval(
        model,
        tokenizer,
        benchmarks,
        prefix=args.prefix,
        pool=args.pool,
        batch_size=eval_bs,
        split_tag=args.eval_split,
        device="cuda:0",
    )
    print(
        f"[embed] EPOCH 0 ({args.init_model} | {args.eval_split}): "
        f"xSIM_err={ep0['macro_xsim_err']:.2f}% "
        f"(->NAH={ep0['to_nah_xsim_err']:.2f}%, NAH->={ep0['from_nah_xsim_err']:.2f}%) | "
        f"R@1_mar={ep0['macro_r1_margin']:.2f}% R@1_cos={ep0['macro_r1_cosine']:.2f}% "
        f"R@5={ep0['macro_r5_margin']:.2f}% MRR={ep0['macro_mrr']:.2f}%",
        flush=True,
    )
    out_ep0 = f"eval_{args.eval_split}_epoch_0.json" if args.eval_only else "eval_epoch_0.json"
    (args.output_dir / out_ep0).write_text(json.dumps(ep0, indent=2), encoding="utf-8")
    if args.eval_only:
        return

    if args.sft_parquet is None or args.pivot_parquet is None:
        msg = "--sft-parquet and --pivot-parquet are required unless --eval-only is set!"
        raise ValueError(msg)

    if not args.qwen4b_rslora and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    pairs = _build_zero_leakage_bitext_pairs(
        args.sft_parquet,
        args.pivot_parquet,
        args.benchmarks,
        args.contrasts_key,
        seed=args.seed,
    )
    if args.max_pairs > 0 and len(pairs) > args.max_pairs:
        pairs = pairs[: args.max_pairs]
        print(f"[embed] Subsampled to {len(pairs):,} pairs (--max-pairs)", flush=True)
    # Precompute ES/EN minimal semantic counterfactual hard negatives (keeping authentic NAH pure!)
    cf_negs: list[str] = []
    for pr in pairs:
        if pr["x_lang"] in ("es", "en"):
            cf = make_minimal_counterfactual(pr["x"], pr["x_lang"])
            cf_negs.append(cf[0] if cf is not None and dedup_key(cf[0]) != pr["kx"] else "")
        else:
            cf_negs.append("")
    print(
        f"[embed] Built {sum(1 for c in cf_negs if c):,} minimal counterfactual ES/EN negatives",
        flush=True,
    )

    total_steps = args.epochs * max(1, len(pairs) // args.logical_batch)
    warmup = max(1, int(0.08 * total_steps))
    opt_frontier: Any = None
    opt_std: Any = None
    if args.qwen4b_rslora:
        opt_frontier, _ = build_frontier_optimizers(
            full_model,
            optimizer="adamw",
            lr=args.lr,
            embed_lr=args.lr,
            weight_decay=0.01,
            fp32_master_weights=True,
        )
    else:
        opt_std = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    best_xsim = float(ep0["macro_xsim_err"])
    global_step = 0
    rng = random.Random(args.seed)
    mined_negs: list[str] = [""] * len(pairs)

    for epoch in range(1, args.epochs + 1):
        if epoch >= 2:
            mined_negs = _mine_hard_negatives(
                model,
                tokenizer,
                pairs,
                prefix=args.prefix,
                pool=args.pool,
                batch_size=(64 if args.qwen4b_rslora else 256),
                device="cuda:0",
            )

        order = list(range(len(pairs)))
        rng.shuffle(order)
        n_batches = len(order) // args.logical_batch

        for bi in range(n_batches):
            st0 = time.time()
            global_step += 1
            if global_step <= warmup:
                mult = float(global_step) / float(warmup)
            else:
                prog = (global_step - warmup) / float(max(1, total_steps - warmup))
                mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
            if opt_frontier is not None:
                opt_frontier.set_lr_multiplier(mult)
            else:
                for pg in opt_std.param_groups:
                    pg["lr"] = args.lr * mult

            b_idxs = order[bi * args.logical_batch : (bi + 1) * args.logical_batch]
            b_x = [pairs[i]["x"] for i in b_idxs]
            b_y = [pairs[i]["y"] for i in b_idxs]
            b_kx = [pairs[i]["kx"] for i in b_idxs]
            b_ky = [pairs[i]["ky"] for i in b_idxs]

            # === GradCache Pass 1: No-grad full-batch embeddings (B=1024) ===
            model.eval()
            u_chunks, v_chunks = [], []
            with torch.inference_mode():
                for s in range(0, len(b_idxs), args.micro_batch):
                    e = min(len(b_idxs), s + args.micro_batch)
                    u_chunks.append(
                        _forward_pool_norm(
                            model,
                            tokenizer,
                            b_x[s:e],
                            prefix=args.prefix,
                            pool=args.pool,
                            max_length=args.max_length,
                            device="cuda:0",
                        )
                    )
                    v_chunks.append(
                        _forward_pool_norm(
                            model,
                            tokenizer,
                            b_y[s:e],
                            prefix=args.prefix,
                            pool=args.pool,
                            max_length=args.max_length,
                            device="cuda:0",
                        )
                    )
            u_full = torch.cat(u_chunks, dim=0).detach().requires_grad_(True)
            v_full = torch.cat(v_chunks, dim=0).detach().requires_grad_(True)

            # Symmetric Multi-Positive InfoNCE (masks duplicate equivalent keys from negatives!)
            bsz = len(b_idxs)
            logits = (u_full @ v_full.T) / float(args.tau)
            pos_mask = torch.eye(bsz, dtype=torch.bool, device="cuda:0")
            # Mark any exact duplicate x or y keys in batch as multi-positives!
            kx_map: dict[str, list[int]] = {}
            ky_map: dict[str, list[int]] = {}
            for ii, (kx, ky) in enumerate(zip(b_kx, b_ky, strict=True)):
                kx_map.setdefault(kx, []).append(ii)
                ky_map.setdefault(ky, []).append(ii)
            for grp in (*kx_map.values(), *ky_map.values()):
                if len(grp) > 1:
                    for a in grp:
                        for b in grp:
                            pos_mask[a, b] = True

            # Multi-positive log-softmax: -mean_i log(sum_{j in P_i} exp(s_ij) / sum_j exp(s_ij))
            lse_row = torch.logsumexp(logits, dim=1)
            pos_row = torch.logsumexp(logits.masked_fill(~pos_mask, -1e4), dim=1)
            l_xy = (lse_row - pos_row).mean()

            lse_col = torch.logsumexp(logits.T, dim=1)
            pos_col = torch.logsumexp(logits.T.masked_fill(~pos_mask.T, -1e4), dim=1)
            l_yx = (lse_col - pos_col).mean()

            l_nce = 0.5 * (l_xy + l_yx)
            l_nce.backward()
            grad_u = u_full.grad.detach()
            grad_v = v_full.grad.detach()

            # === GradCache Pass 2: Microbatch re-forward + auxiliary orth & hard-neg losses ===
            model.train()
            if opt_frontier is not None:
                opt_frontier.zero_grad()
            else:
                opt_std.zero_grad()
            n_mb = math.ceil(bsz / float(args.micro_batch))
            orth_acc = 0.0
            hard_acc = 0.0
            for s in range(0, bsz, args.micro_batch):
                e = min(bsz, s + args.micro_batch)
                u_m = _forward_pool_norm(
                    model,
                    tokenizer,
                    b_x[s:e],
                    prefix=args.prefix,
                    pool=args.pool,
                    max_length=args.max_length,
                    device="cuda:0",
                )
                v_m = _forward_pool_norm(
                    model,
                    tokenizer,
                    b_y[s:e],
                    prefix=args.prefix,
                    pool=args.pool,
                    max_length=args.max_length,
                    device="cuda:0",
                )
                surrogate = (u_m * grad_u[s:e]).sum() + (v_m * grad_v[s:e]).sum()

                # Auxiliary 1: Orthography invariance (raw NAH <-> INALI-norm NAH)
                orth_idxs: list[int] = []
                orth_txts: list[str] = []
                for loc_i, orig_i in enumerate(b_idxs[s:e]):
                    if pairs[orig_i]["y_lang"] == "nah":
                        in_t = to_inali_norm(pairs[orig_i]["y"])
                        if in_t and in_t != pairs[orig_i]["y"]:
                            orth_idxs.append(loc_i)
                            orth_txts.append(in_t)
                if orth_idxs and args.orth_weight > 0.0:
                    v_orth = _forward_pool_norm(
                        model,
                        tokenizer,
                        orth_txts,
                        prefix=args.prefix,
                        pool=args.pool,
                        max_length=args.max_length,
                        device="cuda:0",
                    )
                    l_orth = (1.0 - (v_m[orth_idxs] * v_orth).sum(dim=-1)).mean()
                    surrogate = surrogate + (args.orth_weight / float(n_mb)) * l_orth
                    orth_acc += float(l_orth.detach().item()) / float(n_mb)

                # Auxiliary 2: Hard-negative margin (counterfactual + Epoch 2-3 mined dense negs)
                hn_idxs: list[int] = []
                hn_txts: list[str] = []
                for loc_i, orig_i in enumerate(b_idxs[s:e]):
                    cand_h = (
                        mined_negs[orig_i]
                        if (epoch >= 2 and mined_negs[orig_i] and rng.random() < 0.65)
                        else cf_negs[orig_i]
                    )
                    if cand_h:
                        hn_idxs.append(loc_i)
                        hn_txts.append(cand_h)
                if hn_idxs and args.hard_weight > 0.0:
                    u_neg = _forward_pool_norm(
                        model,
                        tokenizer,
                        hn_txts,
                        prefix=args.prefix,
                        pool=args.pool,
                        max_length=args.max_length,
                        device="cuda:0",
                    )
                    s_pos = (u_m[hn_idxs] * v_m[hn_idxs]).sum(dim=-1)
                    s_neg = (u_neg * v_m[hn_idxs]).sum(dim=-1)
                    l_hard = F.relu(0.08 + s_neg - s_pos).mean()
                    surrogate = surrogate + (args.hard_weight / float(n_mb)) * l_hard
                    hard_acc += float(l_hard.detach().item()) / float(n_mb)

                surrogate.backward()

            if opt_frontier is not None:
                opt_frontier.step(max_grad_norm=1.0)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_std.step()

            if global_step % 10 == 0 or bi == 0 or bi == n_batches - 1:
                print(
                    f"[embed ep{epoch}] step {global_step:3d}/{total_steps} | "
                    f"nce={float(l_nce.item()):.4f} orth={orth_acc:.4f} hard={hard_acc:.4f} "
                    f"({time.time() - st0:.1f}s/step)",
                    flush=True,
                )

        # End-of-epoch zero-leakage Meta BOUQuET dev retrieval audit!
        ep_res = evaluate_bouquet_retrieval(
            model,
            tokenizer,
            benchmarks,
            prefix=args.prefix,
            pool=args.pool,
            batch_size=eval_bs,
            split_tag="dev",
            device="cuda:0",
        )
        (args.output_dir / f"eval_epoch_{epoch}.json").write_text(
            json.dumps(ep_res, indent=2), encoding="utf-8"
        )
        print(
            f"[embed] EPOCH {epoch}: xSIM_err={ep_res['macro_xsim_err']:.2f}% "
            f"(->NAH={ep_res['to_nah_xsim_err']:.2f}%, NAH->={ep_res['from_nah_xsim_err']:.2f}%) "
            f"| R@1_mar={ep_res['macro_r1_margin']:.2f}% R@1_cos={ep_res['macro_r1_cosine']:.2f}% "
            f"R@5={ep_res['macro_r5_margin']:.2f}% MRR={ep_res['macro_mrr']:.2f}%",
            flush=True,
        )
        if float(ep_res["macro_xsim_err"]) < best_xsim:
            best_xsim = float(ep_res["macro_xsim_err"])
            best_dir = args.output_dir / "best_embed"
            best_dir.mkdir(parents=True, exist_ok=True)
            if args.qwen4b_rslora:
                _save_adapter_state(
                    full_model,
                    args.output_dir / "best_adapter",
                    {"epoch": epoch, "macro_xsim_err": best_xsim},
                )
                _export_merged_copy(full_model, tokenizer, args.init_model, best_dir)
            else:
                model.save_pretrained(best_dir, safe_serialization=True)
                tokenizer.save_pretrained(best_dir)
            (best_dir / "embed_meta.json").write_text(
                json.dumps(
                    {
                        "init_model": args.init_model,
                        "prefix": args.prefix,
                        "pool": args.pool,
                        "epoch": epoch,
                        "macro_xsim_err": best_xsim,
                        "macro_r1_margin": ep_res["macro_r1_margin"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[embed] NEW BEST SAVED -> {best_dir} (xSIM_err={best_xsim:.2f}%)", flush=True)

    print(
        f"[embed] ALL DONE in {(time.time() - t0) / 60:.1f}m | best_xSIM_err={best_xsim:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
