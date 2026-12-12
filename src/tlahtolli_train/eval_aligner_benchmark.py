"""Zero-Leakage Realistic Document Alignment Benchmark for Tlahtolli-Align vs LaBSE & BGE-M3.

Constructs realistic messy parallel documents from 100% unseen `Meta BOUQuET dev` splits
(`nhe`, `azz`, `nlv` x `ES`/`EN`) with:
  - 1:1 aligned sentences (~70%)
  - 1:2 target merges (~10%) & 2:1 source merges (~10%)
  - 1:0 & 0:1 random sentence omissions/insertions (~10% unmatched noise!)

Benchmarks end-to-end `Vecalign`-style DP document alignment across:
  1. Frozen `sentence-transformers/LaBSE`
  2. Frozen `BAAI/bge-m3`
  3. Frozen `intfloat/multilingual-e5-large`
  4. **`Tlahtolli-Embed`** (Stage 1 DP)
  5. **`Tlahtolli-Embed + Tlahtolli-QE-4B-v1.5`** (Full Two-Stage Verified Aligner!)

Reports exact span-level **Precision**, **Recall**, and **Link F1** (plus accepted-tier Precision
for automated corpus ingestion!).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from tlahtolli_train.qwen35_4b_gspo import load_qwen35_4b
from tlahtolli_train.tlahtolli_align import align_documents_dp, verify_links_with_qe4b


def _build_messy_document(
    rows: list[dict[str, str]], *, seed: int
) -> tuple[list[str], list[str], set[tuple[int, int, int, int]]]:
    """Turn ordered parallel pairs into a messy document with 1:1, 1:2, 2:1, and 1:0/0:1 drops."""
    rng = random.Random(seed)
    src_sents: list[str] = []
    tgt_sents: list[str] = []
    gold_links: set[tuple[int, int, int, int]] = set()

    i = 0
    n = len(rows)
    while i < n:
        u = rng.random()
        if u < 0.06:
            # 1:0 source-only extra sentence (omission on target side)
            src_sents.append(rows[i]["src"])
            i += 1
        elif u < 0.12:
            # 0:1 target-only extra sentence (omission on source side)
            tgt_sents.append(rows[i]["tgt"])
            i += 1
        elif u < 0.22 and i + 1 < n:
            # 2:1 merge: two source sentences correspond to one combined target sentence
            si, tj = len(src_sents), len(tgt_sents)
            src_sents.extend([rows[i]["src"], rows[i + 1]["src"]])
            tgt_sents.append(f"{rows[i]['tgt']} {rows[i + 1]['tgt']}")
            gold_links.add((si, si + 2, tj, tj + 1))
            i += 2
        elif u < 0.32 and i + 1 < n:
            # 1:2 merge: one combined source sentence corresponds to two target sentences
            si, tj = len(src_sents), len(tgt_sents)
            src_sents.append(f"{rows[i]['src']} {rows[i + 1]['src']}")
            tgt_sents.extend([rows[i]["tgt"], rows[i + 1]["tgt"]])
            gold_links.add((si, si + 1, tj, tj + 2))
            i += 2
        else:
            # 1:1 clean sentence pair
            si, tj = len(src_sents), len(tgt_sents)
            src_sents.append(rows[i]["src"])
            tgt_sents.append(rows[i]["tgt"])
            gold_links.add((si, si + 1, tj, tj + 1))
            i += 1
    return src_sents, tgt_sents, gold_links


def _score_links(
    links: list[dict[str, Any]], gold: set[tuple[int, int, int, int]], *, status_filter: str = ""
) -> dict[str, float]:
    pred = {
        (lk["src_span"][0], lk["src_span"][1], lk["tgt_span"][0], lk["tgt_span"][1])
        for lk in links
        if (not status_filter or lk.get("status") == status_filter)
    }
    tp = len(pred & gold)
    prec = tp / float(max(1, len(pred)))
    rec = tp / float(max(1, len(gold)))
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    return {
        "precision": round(100.0 * prec, 2),
        "recall": round(100.0 * rec, 2),
        "f1": round(100.0 * f1, 2),
        "n_pred": len(pred),
        "n_gold": len(gold),
    }


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    p = argparse.ArgumentParser(description="Realistic Messy Document Alignment F1 Benchmark")
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Format: name::model_path::prefix",
    )
    p.add_argument("--qe-backbone", default="")
    p.add_argument("--qe-adapter", type=Path, default=None)
    p.add_argument("--qe-head", type=Path, default=None)
    p.add_argument("--qe-target-name", default="")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    # Use the 6 forward BOUQuET splits (nhe, azz, nlv x ES, EN) as 6 distinct messy documents!
    doc_keys = [
        k
        for k in sorted(benchmarks)
        if f"bouquet_{args.split}_" in k and k.endswith(("_to_nhe", "_to_azz", "_to_nlv"))
    ]
    docs = [
        (
            k,
            benchmarks[k][0]["src_lang"],
            benchmarks[k][0]["variant"],
            *_build_messy_document(benchmarks[k], seed=6100 + idx),
        )
        for idx, k in enumerate(doc_keys)
    ]

    report: dict[str, Any] = {"split": args.split, "n_docs": len(docs), "models": {}}

    for spec in args.model_spec:
        parts = spec.split("::")
        name, mpath, prefix = parts[0], parts[1], parts[2]
        mode = parts[3] if len(parts) > 3 else "enc"
        mt0 = time.time()
        full_m: Any = None
        if mode == "qwen4b":
            full_m, tok = load_qwen35_4b(mpath, device="cuda:0", grad_ckpt=False)
            mod = getattr(full_m, "model", full_m)
            if hasattr(mod, "language_model"):
                mod = mod.language_model
            pool, bs = "last", 32
        else:
            tok = AutoTokenizer.from_pretrained(mpath)
            mod = AutoModel.from_pretrained(mpath, dtype=torch.bfloat16).to("cuda:0")
            pool, bs = "mean", 128

        per_doc: dict[str, Any] = {}
        all_links_by_doc: list[
            tuple[str, str, str, list[dict[str, Any]], set[tuple[int, int, int, int]]]
        ] = []
        p_l, r_l, f1_l = [], [], []
        for k, sl, var, s_s, t_s, gold in docs:
            links = align_documents_dp(
                s_s,
                t_s,
                mod,
                tok,
                prefix=prefix,
                pool=pool,
                batch_size=bs,
                band=32,
                device="cuda:0",
            )
            sc = _score_links(links, gold)
            per_doc[k] = sc
            p_l.append(sc["precision"])
            r_l.append(sc["recall"])
            f1_l.append(sc["f1"])
            all_links_by_doc.append((k, sl, var, links, gold))

        del mod, full_m
        gc.collect()
        torch.cuda.empty_cache()

        res: dict[str, Any] = {
            "macro_precision": round(sum(p_l) / len(p_l), 2),
            "macro_recall": round(sum(r_l) / len(r_l), 2),
            "macro_f1": round(sum(f1_l) / len(f1_l), 2),
            "elapsed_sec": round(time.time() - mt0, 1),
            "per_doc": per_doc,
        }
        print(
            f"[align-bench] {name:24s} | P={res['macro_precision']:5.2f}% "
            f"R={res['macro_recall']:5.2f}% F1={res['macro_f1']:5.2f}% ({res['elapsed_sec']}s)",
            flush=True,
        )

        # Optional Stage-2 Tlahtolli-QE-4B-v1.5 verification pass!
        if (
            args.qe_backbone
            and args.qe_adapter is not None
            and args.qe_head is not None
            and (not args.qe_target_name or name == args.qe_target_name)
        ):
            vp, vr, vf = [], [], []
            ap, ar, af = [], [], []
            for _k, sl, var, links, gold in all_links_by_doc:
                ver = verify_links_with_qe4b(
                    links,
                    qe_backbone=args.qe_backbone,
                    qe_adapter=args.qe_adapter,
                    qe_head=args.qe_head,
                    src_lang=sl,
                    tgt_lang="nah",
                    variant=var,
                )
                sc_acc = _score_links(ver, gold, status_filter="accepted")
                sc_keep = _score_links([lk for lk in ver if lk["status"] != "rejected"], gold)
                ap.append(sc_acc["precision"])
                ar.append(sc_acc["recall"])
                af.append(sc_acc["f1"])
                vp.append(sc_keep["precision"])
                vr.append(sc_keep["recall"])
                vf.append(sc_keep["f1"])
            res["stage2_qe4b_non_rejected"] = {
                "macro_precision": round(sum(vp) / len(vp), 2),
                "macro_recall": round(sum(vr) / len(vr), 2),
                "macro_f1": round(sum(vf) / len(vf), 2),
            }
            res["stage2_qe4b_accepted_only"] = {
                "macro_precision": round(sum(ap) / len(ap), 2),
                "macro_recall": round(sum(ar) / len(ar), 2),
                "macro_f1": round(sum(af) / len(af), 2),
            }
            s_keep = res["stage2_qe4b_non_rejected"]
            s_acc = res["stage2_qe4b_accepted_only"]
            print(
                f"[align-bench] {name}+QE4B (keep)     | P={s_keep['macro_precision']:5.2f}% "
                f"R={s_keep['macro_recall']:5.2f}% F1={s_keep['macro_f1']:5.2f}%",
                flush=True,
            )
            print(
                f"[align-bench] {name}+QE4B (accepted) | P={s_acc['macro_precision']:5.2f}% "
                f"R={s_acc['macro_recall']:5.2f}% F1={s_acc['macro_f1']:5.2f}%",
                flush=True,
            )
        report["models"][name] = res

    report["total_sec"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[align-bench] SAVED -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
