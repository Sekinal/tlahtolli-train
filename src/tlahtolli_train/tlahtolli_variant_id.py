"""Tlahtolli-VariantID: Orthography-Invariant Nahuatl Variety & Orthography Classifier.

5th Pillar of the Tlahtolli Ecosystem (Translator + QE + Judge + Aligner/Embed + VariantID!):
  - Supports BOTH 560M bidirectional encoders (`tlahtolli-embed-e5-large-preview`, mean-pooled)
    AND our **`Qwen3.5-4B` rsLoRA backbone** (`--qwen4b-rslora`, causal last-token pooling,
    initialized from `RL11-4B` or `Tlahtolli-Embed-4B`!).
  - Multi-task heads over masked mean-pooled representations:
      1. `variant_head`: Predicts exact ISO-639-3 Nahuan variety (`nhe`, `azz`, `nlv`, `ncx`,
         `nci`, `nhw`, `nch`, `ncj`, `nhi`, `ngu`, `nhn`, `ncl`, `ppl`, `nhg`, `nhk`, `nsu`,
         `nhx`, `nhy`, `npl`, ...).
      2. `ortho_head`: Predicts orthographic convention (`inali`, `ack`, `sep`, `traditional`,
         `mixed`).
  - **Orthography-Invariant Dialect Augmentation (`40%` `to_inali_norm` during training!):**
    Forces `variant_head` to rely on true morphological & lexical dialect markers (`-t/-tl/-l`,
    `tlen/katli/tlein`, `amo/ax/ahmo`, `huan/wan`, verbal prefixes) rather than spelling shortcuts!
  - Evaluates with ZERO benchmark leakage on BOTH:
      - Document-disjoint `v2.1 dev` (raw spelling AND INALI-normalized Macro-F1 / Top-1 Acc)
      - Zero-exposure `Meta BOUQuET dev` (`nhe`, `azz`, `nlv` — full-class & 3-way accuracy!)
  - Includes fast batched `--mode tag` CLI to auto-tag `unknown` v4 corpus & newly aligned books!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tlahtolli_train.leakguard_v4 import LeakGuardV4
from tlahtolli_train.orthography import to_inali_norm

ORTHO_LABELS = ("inali", "ack", "sep", "traditional", "mixed")


def _extract_nah_text(row: dict[str, Any]) -> str:
    sl = str(row.get("src_lang") or "").lower()
    tl = str(row.get("tgt_lang") or "").lower()
    if sl in ("nah", "ppl", "nci", "nhe", "azz", "nlv") or sl.startswith(("nh", "nc", "az")):
        return str(row.get("src_text") or "").strip()
    if tl in ("nah", "ppl", "nci", "nhe", "azz", "nlv") or tl.startswith(("nh", "nc", "az")):
        return str(row.get("tgt_text") or "").strip()
    return str(row.get("src_text") or row.get("nah_text") or "").strip()


def run_prepare(args: argparse.Namespace) -> None:
    """Build compact zero-leakage train/dev parquets from v2.1 train & dev releases."""
    t0 = time.time()
    guard = LeakGuardV4.from_paths(args.benchmarks, args.contrasts_key)
    rng = random.Random(args.seed)

    def _collect(pq_path: Path, *, max_per_var: int, exclude_leaks: bool) -> list[dict[str, str]]:
        df = pl.read_parquet(pq_path)
        by_var: dict[str, list[dict[str, str]]] = {}
        seen: set[str] = set()
        for row in df.iter_rows(named=True):
            var = str(row.get("variant") or "").strip().lower()
            if not var or var == "unknown":
                continue
            nah = _extract_nah_text(row)
            if not (16 <= len(nah) <= 280):
                continue
            if nah in seen:
                continue
            seen.add(nah)
            ortho = str(row.get("orthography") or "unknown").strip().lower()
            if ortho not in ORTHO_LABELS:
                ortho = "unknown"
            by_var.setdefault(var, []).append({"nah_text": nah, "variant": var, "ortho": ortho})

        out: list[dict[str, str]] = []
        for _var, rows in sorted(by_var.items()):
            if len(rows) < args.min_per_var:
                continue
            rng.shuffle(rows)
            kept: list[dict[str, str]] = []
            for r in rows:
                if exclude_leaks and guard.is_leaked(r["nah_text"])[0]:
                    continue
                kept.append(r)
                if len(kept) >= max_per_var:
                    break
            out.extend(kept)
        rng.shuffle(out)
        return out

    train_rows = _collect(args.v21_train, max_per_var=args.max_per_var, exclude_leaks=True)
    valid_vars = {r["variant"] for r in train_rows}
    dev_all = _collect(args.v21_dev, max_per_var=600, exclude_leaks=True)
    dev_rows = [r for r in dev_all if r["variant"] in valid_vars]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(train_rows).write_parquet(args.output_dir / "variant_train.parquet")
    pl.DataFrame(dev_rows).write_parquet(args.output_dir / "variant_dev.parquet")
    vc_tr = Counter(r["variant"] for r in train_rows)
    vc_dv = Counter(r["variant"] for r in dev_rows)
    meta = {
        "n_variants": len(valid_vars),
        "variants": sorted(valid_vars),
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "train_counts": dict(vc_tr.most_common()),
        "dev_counts": dict(vc_dv.most_common()),
    }
    (args.output_dir / "variant_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[variant-id] Prepared {len(train_rows):,} train + {len(dev_rows):,} dev across "
        f"{len(valid_vars)} varieties in {time.time() - t0:.1f}s -> {args.output_dir}",
        flush=True,
    )


def _build_heads(hidden_dim: int, n_variants: int, n_orthos: int = len(ORTHO_LABELS)) -> Any:
    import torch.nn as nn

    return nn.ModuleDict(
        {
            "norm": nn.LayerNorm(hidden_dim),
            "drop": nn.Dropout(0.15),
            "var_head": nn.Linear(hidden_dim, n_variants),
            "orth_head": nn.Linear(hidden_dim, n_orthos),
        }
    )


def _forward_heads(heads: Any, pooled: Any) -> tuple[Any, Any]:
    h = heads["drop"](heads["norm"](pooled))
    return heads["var_head"](h), heads["orth_head"](h)


def _encode_pool(
    encoder: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    prefix: str,
    pool: str = "mean",
    max_length: int,
    device: str,
) -> Any:
    import torch

    if pool == "last":
        tokenizer.padding_side = "left"
    inp = [f"{prefix}{t}" for t in texts] if prefix else texts
    enc = tokenizer(
        inp,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        kw = {"use_cache": False} if pool == "last" else {}
        out = encoder(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            return_dict=True,
            **kw,
        )
    if pool == "last":
        return out.last_hidden_state[:, -1, :].float()
    mask = enc["attention_mask"].unsqueeze(-1).float()
    return (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)


def _macro_f1_and_acc(y_true: list[int], y_pred: list[int], n_classes: int) -> dict[str, float]:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t, p] += 1
    acc = float(np.trace(cm)) / float(max(1, cm.sum()))
    f1s: list[float] = []
    for c in range(n_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        if tp + fn == 0:
            continue
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1s.append((2.0 * prec * rec) / max(1e-9, prec + rec))
    return {
        "acc": round(100.0 * acc, 2),
        "macro_f1": round(100.0 * (sum(f1s) / max(1, len(f1s))), 2),
    }


def _eval_split(
    encoder: Any,
    heads: Any,
    tokenizer: Any,
    texts: list[str],
    labels: list[int],
    *,
    n_classes: int,
    prefix: str,
    pool: str = "mean",
    max_length: int,
    batch_size: int = 128,
    device: str = "cuda:0",
    restrict_ids: list[int] | None = None,
) -> dict[str, float]:
    import torch

    encoder.eval()
    heads.eval()
    preds: list[int] = []
    preds_3way: list[int] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            pooled = _encode_pool(
                encoder,
                tokenizer,
                texts[i : i + batch_size],
                prefix=prefix,
                pool=pool,
                max_length=max_length,
                device=device,
            )
            v_logits, _ = _forward_heads(heads, pooled)
            preds.extend(v_logits.argmax(dim=-1).cpu().tolist())
            if restrict_ids is not None:
                sub = v_logits[:, restrict_ids]
                best_loc = sub.argmax(dim=-1).cpu().tolist()
                preds_3way.extend(restrict_ids[j] for j in best_loc)
    res = _macro_f1_and_acc(labels, preds, n_classes)
    if restrict_ids is not None:
        r3 = _macro_f1_and_acc(labels, preds_3way, n_classes)
        res["acc_restricted"] = r3["acc"]
        res["macro_f1_restricted"] = r3["macro_f1"]
    return res


def run_train(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pl.read_parquet(args.train_parquet)
    dv_df = pl.read_parquet(args.dev_parquet)
    variants = sorted(tr_df["variant"].unique().to_list())
    v2i = {v: i for i, v in enumerate(variants)}
    o2i = {o: i for i, o in enumerate(ORTHO_LABELS)}

    tr_rows = tr_df.to_dicts()
    dv_rows = [r for r in dv_df.to_dicts() if r["variant"] in v2i]

    # Inverse-sqrt class weights so rare living varieties get fair gradient signal!
    v_counts = Counter(r["variant"] for r in tr_rows)
    w_arr = np.array(
        [1.0 / math.sqrt(float(max(1, v_counts[v]))) for v in variants], dtype=np.float32
    )
    w_arr = w_arr / float(w_arr.mean())
    class_weights = torch.tensor(w_arr, dtype=torch.float32, device="cuda:0")

    # Zero-exposure Meta BOUQuET dev (nhe, azz, nlv)
    bouquet_texts: list[str] = []
    bouquet_labels: list[int] = []
    if args.benchmarks is not None and args.benchmarks.exists():
        bdata: dict[str, list[dict[str, str]]] = json.loads(
            args.benchmarks.read_text(encoding="utf-8")
        )
        seen_b: set[str] = set()
        for k, rows in sorted(bdata.items()):
            if "bouquet_dev_" not in k:
                continue
            for r in rows:
                var = str(r.get("variant") or "").lower()
                if var not in v2i:
                    continue
                nah = r["src"] if r["src_lang"] == "nah" else r["tgt"]
                if nah not in seen_b:
                    seen_b.add(nah)
                    bouquet_texts.append(nah)
                    bouquet_labels.append(v2i[var])

    full_model: Any = None
    opt_frontier: Any = None
    opt_heads: Any = None
    opt: Any = None
    pool = "last" if args.qwen4b_rslora else str(args.pool)
    eval_bs = 48 if args.qwen4b_rslora else 128

    if args.qwen4b_rslora:
        from tlahtolli_train.b300_engine import build_frontier_optimizers
        from tlahtolli_train.qwen35_4b_gspo import (
            _export_merged_copy,
            _save_adapter_state,
            apply_4b_rslora,
            load_qwen35_4b,
        )

        full_model, tok = load_qwen35_4b(
            args.init_model, device="cuda:0", grad_ckpt=not args.no_grad_ckpt
        )
        stats = apply_4b_rslora(full_model, r=args.lora_r, alpha=float(args.lora_r * 2))
        print(f"[variant-id] Qwen3.5-4B rsLoRA={stats}", flush=True)
        enc = getattr(full_model, "model", full_model)
        if hasattr(enc, "language_model"):
            enc = enc.language_model
        hdim = int(enc.config.hidden_size)
        heads = _build_heads(hdim, len(variants)).to("cuda:0")
        opt_frontier, _ = build_frontier_optimizers(
            full_model,
            optimizer="adamw",
            lr=args.lr,
            embed_lr=args.lr,
            weight_decay=0.01,
            fp32_master_weights=True,
        )
        opt_heads = torch.optim.AdamW(heads.parameters(), lr=args.head_lr, weight_decay=0.01)
    else:
        _export_merged_copy = None
        _save_adapter_state = None
        tok = AutoTokenizer.from_pretrained(args.init_model)
        enc = AutoModel.from_pretrained(args.init_model, dtype=torch.bfloat16).to("cuda:0")
        hdim = int(enc.config.hidden_size)
        heads = _build_heads(hdim, len(variants)).to("cuda:0")
        opt = torch.optim.AdamW(
            [
                {"params": enc.parameters(), "lr": args.lr},
                {"params": heads.parameters(), "lr": args.head_lr},
            ],
            weight_decay=0.01,
        )
    total_steps = args.epochs * max(1, len(tr_rows) // args.batch_size)
    warmup = max(1, int(0.08 * total_steps))
    rng = random.Random(args.seed)
    gstep = 0
    best_score = -1.0
    bouquet_ids = [v2i[v] for v in ("nhe", "azz", "nlv") if v in v2i]

    print(
        f"[variant-id] Training {len(variants)} varieties on {len(tr_rows):,} train | "
        f"{len(dv_rows):,} v2.1 dev | {len(bouquet_texts):,} zero-exposure BOUQuET dev",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(tr_rows)
        enc.train()
        heads.train()
        n_b = len(tr_rows) // args.batch_size
        loss_ema = 0.0
        for bi in range(n_b):
            gstep += 1
            if gstep <= warmup:
                mult = float(gstep) / float(warmup)
            else:
                prog = (gstep - warmup) / float(max(1, total_steps - warmup))
                mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
            if opt_frontier is not None:
                opt_frontier.set_lr_multiplier(mult)
                opt_heads.param_groups[0]["lr"] = args.head_lr * mult
            else:
                opt.param_groups[0]["lr"] = args.lr * mult
                opt.param_groups[1]["lr"] = args.head_lr * mult

            batch = tr_rows[bi * args.batch_size : (bi + 1) * args.batch_size]
            txts: list[str] = []
            v_lbls: list[int] = []
            o_lbls: list[int] = []
            for r in batch:
                raw_t = str(r["nah_text"])
                if rng.random() < args.inali_aug_prob:
                    txts.append(to_inali_norm(raw_t))
                    o_lbls.append(-100)
                else:
                    txts.append(raw_t)
                    o_lbls.append(o2i.get(str(r.get("ortho") or ""), -100))
                v_lbls.append(v2i[str(r["variant"])])

            if opt_frontier is not None:
                opt_frontier.zero_grad()
                opt_heads.zero_grad()
            else:
                opt.zero_grad()
            pooled = _encode_pool(
                enc,
                tok,
                txts,
                prefix=args.prefix,
                pool=pool,
                max_length=args.max_length,
                device="cuda:0",
            )
            v_log, o_log = _forward_heads(heads, pooled)
            vt = torch.tensor(v_lbls, dtype=torch.long, device="cuda:0")
            ot = torch.tensor(o_lbls, dtype=torch.long, device="cuda:0")
            l_var = F.cross_entropy(v_log, vt, weight=class_weights, label_smoothing=0.05)
            l_ort = (
                F.cross_entropy(o_log, ot, ignore_index=-100)
                if (ot >= 0).any()
                else torch.zeros((), device="cuda:0")
            )
            loss = l_var + 0.20 * l_ort
            loss.backward()
            if opt_frontier is not None:
                torch.nn.utils.clip_grad_norm_(heads.parameters(), max_norm=1.0)
                opt_frontier.step(max_grad_norm=1.0)
                opt_heads.step()
            else:
                torch.nn.utils.clip_grad_norm_(
                    [*enc.parameters(), *heads.parameters()], max_norm=1.0
                )
                opt.step()
            lv = float(loss.detach().item())
            loss_ema = lv if bi == 0 else 0.95 * loss_ema + 0.05 * lv
            if gstep % 100 == 0 or bi == n_b - 1:
                print(
                    f"[variant-id ep{epoch}] step {gstep:4d}/{total_steps} | loss={loss_ema:.4f}",
                    flush=True,
                )

        # Evaluate raw dev, INALI-normalized dev, and zero-exposure BOUQuET dev
        dv_txts = [str(r["nah_text"]) for r in dv_rows]
        dv_lbls = [v2i[str(r["variant"])] for r in dv_rows]
        dv_raw = _eval_split(
            enc,
            heads,
            tok,
            dv_txts,
            dv_lbls,
            n_classes=len(variants),
            prefix=args.prefix,
            pool=pool,
            max_length=args.max_length,
            batch_size=eval_bs,
        )
        dv_inali = _eval_split(
            enc,
            heads,
            tok,
            [to_inali_norm(t) for t in dv_txts],
            dv_lbls,
            n_classes=len(variants),
            prefix=args.prefix,
            pool=pool,
            max_length=args.max_length,
            batch_size=eval_bs,
        )
        bq_res = (
            _eval_split(
                enc,
                heads,
                tok,
                bouquet_texts,
                bouquet_labels,
                n_classes=len(variants),
                prefix=args.prefix,
                pool=pool,
                max_length=args.max_length,
                batch_size=eval_bs,
                restrict_ids=bouquet_ids,
            )
            if bouquet_texts
            else {}
        )
        rep = {
            "epoch": epoch,
            "v21_dev_raw": dv_raw,
            "v21_dev_inali": dv_inali,
            "bouquet_dev_zero_exposure": bq_res,
        }
        (args.output_dir / f"eval_epoch_{epoch}.json").write_text(
            json.dumps(rep, indent=2), encoding="utf-8"
        )
        print(
            f"[variant-id] EPOCH {epoch}: dev_raw F1={dv_raw['macro_f1']:.2f}% "
            f"(acc={dv_raw['acc']:.2f}%) | dev_INALI F1={dv_inali['macro_f1']:.2f}% | "
            f"BOUQuET_zero_exp={bq_res}",
            flush=True,
        )
        score = 0.5 * dv_raw["macro_f1"] + 0.5 * dv_inali["macro_f1"]
        if score > best_score:
            best_score = score
            bdir = args.output_dir / "best_variant_id"
            bdir.mkdir(parents=True, exist_ok=True)
            if (
                args.qwen4b_rslora
                and _save_adapter_state is not None
                and _export_merged_copy is not None
            ):
                _save_adapter_state(
                    full_model,
                    args.output_dir / "best_adapter",
                    {"epoch": epoch, "score": best_score},
                )
                _export_merged_copy(full_model, tok, args.init_model, bdir)
            else:
                enc.save_pretrained(bdir, safe_serialization=True)
                tok.save_pretrained(bdir)
            torch.save(heads.state_dict(), bdir / "classifier_heads.pt")
            (bdir / "label_map.json").write_text(
                json.dumps(
                    {
                        "init_model": args.init_model,
                        "qwen4b_rslora": bool(args.qwen4b_rslora),
                        "pool": pool,
                        "variants": variants,
                        "orthos": list(ORTHO_LABELS),
                        "prefix": args.prefix,
                        "max_length": args.max_length,
                        "best_epoch": epoch,
                        "eval": rep,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(f"[variant-id] NEW BEST SAVED -> {bdir} (score={best_score:.2f})", flush=True)

    print(
        f"[variant-id] ALL DONE in {(time.time() - t0) / 60:.1f}m | best={best_score:.2f}",
        flush=True,
    )


def run_tag(args: argparse.Namespace) -> None:
    """Fast batched auto-tagging of Nahuatl sentences in a JSONL or Parquet file."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    meta = json.loads((args.model_dir / "label_map.json").read_text(encoding="utf-8"))
    variants: list[str] = meta["variants"]
    orthos: list[str] = meta["orthos"]
    prefix = str(meta.get("prefix") or "")
    pool = str(meta.get("pool") or "mean")
    is_qwen4b = bool(meta.get("qwen4b_rslora"))
    max_len = int(meta.get("max_length") or 128)
    tag_bs = 48 if is_qwen4b else 128

    if is_qwen4b:
        from tlahtolli_train.qwen35_4b_gspo import load_qwen35_4b

        full_model, tok = load_qwen35_4b(str(args.model_dir), device="cuda:0", grad_ckpt=False)
        enc = getattr(full_model, "model", full_model)
        if hasattr(enc, "language_model"):
            enc = enc.language_model
    else:
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        enc = AutoModel.from_pretrained(args.model_dir, dtype=torch.bfloat16).to("cuda:0")
    heads = _build_heads(int(enc.config.hidden_size), len(variants), len(orthos)).to("cuda:0")
    heads.load_state_dict(torch.load(args.model_dir / "classifier_heads.pt", map_location="cuda:0"))
    enc.eval()
    heads.eval()

    is_pq = args.input.suffix == ".parquet"
    rows: list[dict[str, Any]] = (
        pl.read_parquet(args.input).to_dicts()
        if is_pq
        else [
            json.loads(ln)
            for ln in args.input.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    )
    texts = [str(r.get(args.text_col) or _extract_nah_text(r)) for r in rows]
    pred_v: list[str] = []
    pred_c: list[float] = []
    pred_o: list[str] = []

    with torch.inference_mode():
        for i in range(0, len(texts), tag_bs):
            pooled = _encode_pool(
                enc,
                tok,
                texts[i : i + tag_bs],
                prefix=prefix,
                pool=pool,
                max_length=max_len,
                device="cuda:0",
            )
            vl, ol = _forward_heads(heads, pooled)
            vp = F.softmax(vl, dim=-1)
            conf, vid = vp.max(dim=-1)
            oid = ol.argmax(dim=-1)
            for c_val, vi, oi in zip(
                conf.cpu().tolist(), vid.cpu().tolist(), oid.cpu().tolist(), strict=True
            ):
                pred_v.append(variants[vi])
                pred_c.append(round(float(c_val), 4))
                pred_o.append(orthos[oi])

    for r, pv, pc, po in zip(rows, pred_v, pred_c, pred_o, strict=True):
        r["pred_variant"] = pv
        r["pred_variant_conf"] = pc
        r["pred_ortho"] = po

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".parquet":
        pl.DataFrame(rows).write_parquet(args.output)
    else:
        args.output.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
    print(f"[variant-id] Tagged {len(rows):,} rows -> {args.output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Tlahtolli-VariantID: Nahuatl Dialect Classifier")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare")
    sp.add_argument("--v21-train", type=Path, required=True)
    sp.add_argument("--v21-dev", type=Path, required=True)
    sp.add_argument("--benchmarks", type=Path, required=True)
    sp.add_argument("--contrasts-key", type=Path, default=None)
    sp.add_argument("--output-dir", type=Path, required=True)
    sp.add_argument("--min-per-var", type=int, default=200)
    sp.add_argument("--max-per-var", type=int, default=5000)
    sp.add_argument("--seed", type=int, default=6101)

    st = sub.add_parser("train")
    st.add_argument(
        "--init-model", default="Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-rl11-preview"
    )
    st.add_argument("--qwen4b-rslora", action="store_true")
    st.add_argument("--lora-r", type=int, default=32)
    st.add_argument("--no-grad-ckpt", action="store_true")
    st.add_argument("--pool", choices=["mean", "last"], default="mean")
    st.add_argument("--prefix", default="")
    st.add_argument("--train-parquet", type=Path, required=True)
    st.add_argument("--dev-parquet", type=Path, required=True)
    st.add_argument("--benchmarks", type=Path, default=None)
    st.add_argument("--output-dir", type=Path, required=True)
    st.add_argument("--epochs", type=int, default=4)
    st.add_argument("--batch-size", type=int, default=64)
    st.add_argument("--lr", type=float, default=1.5e-5)
    st.add_argument("--head-lr", type=float, default=2.0e-4)
    st.add_argument("--inali-aug-prob", type=float, default=0.40)
    st.add_argument("--max-length", type=int, default=128)
    st.add_argument("--seed", type=int, default=6101)

    sg = sub.add_parser("tag")
    sg.add_argument("--model-dir", type=Path, required=True)
    sg.add_argument("--input", type=Path, required=True)
    sg.add_argument("--text-col", default="nah_text")
    sg.add_argument("--output", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "prepare":
        run_prepare(args)
    elif args.cmd == "train":
        run_train(args)
    else:
        run_tag(args)


if __name__ == "__main__":
    main()
