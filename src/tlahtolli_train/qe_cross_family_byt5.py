"""Cross-Family Generalization Proof for Tlahtolli-QE-4B on ByT5-Large (Zero Qwen Ancestry!).

Evaluates whether `Tlahtolli-QE-4B` (Qwen3.5-4B backbone) generalizes zero-shot to reranking
a completely independent encoder-decoder (`neuraltranslate-nahuatl-byt5-large-preview`,
1.23B byte-level T5 — zero shared weights, zero shared tokenizer, zero Qwen ancestry!) across
the full 14-split zero-leakage `dev` suite (2,100 sents), comparing:
  - ByT5-Large Greedy / Beam=1
  - ByT5-Large Beam=8 Top-1 (model likelihood)
  - ByT5-Large Beam=8 reranked by `Tlahtolli-QE-4B` ALONE (zero heuristics, zero MBR!)
  - ByT5-Large Beam=8 Oracle@8
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from tlahtolli_train.eval_chrf import score_predictions
from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, load_qwen35_4b
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all


def _byt5_prompt(r: dict[str, str]) -> str:
    sl = r["src_lang"]
    tl = r["tgt_lang"]
    var = r.get("variant", "unknown")
    return f"translate {sl} to {tl} ({var}): {r['src'].strip()}"


def main() -> None:
    import sacrebleu
    from safetensors.torch import load_file
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    p = argparse.ArgumentParser(
        description="Cross-Family Tlahtolli-QE-4B Rerank Proof on ByT5-Large"
    )
    p.add_argument(
        "--byt5-model", default="Thermostatic/neuraltranslate-nahuatl-byt5-large-preview"
    )
    p.add_argument("--qe-backbone", required=True)
    p.add_argument("--qe-adapter", type=Path, required=True)
    p.add_argument("--qe-head", type=Path, required=True)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=150)
    p.add_argument("--num-beams", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    dev_keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    items: list[dict[str, Any]] = []
    for k in dev_keys:
        items.extend(
            {
                "split": k,
                "src": r["src"],
                "tgt": r["tgt"],
                "src_lang": r["src_lang"],
                "tgt_lang": r["tgt_lang"],
                "variant": r.get("variant", "unknown"),
                "byt5_in": _byt5_prompt(r),
                "cands": [],
            }
            for r in benchmarks[k][: args.max_samples]
        )

    # 1. Generate K=8 beam candidates from ByT5-Large (alien encoder-decoder family!)
    print(
        f"[xfam-byt5] Generating beam={args.num_beams} on {len(items)} dev sents "
        f"with {args.byt5_model}...",
        flush=True,
    )
    btok = AutoTokenizer.from_pretrained(args.byt5_model)
    bmod = AutoModelForSeq2SeqLM.from_pretrained(args.byt5_model, dtype=torch.bfloat16).to("cuda:0")
    bmod.eval()
    with torch.inference_mode():
        for s in range(0, len(items), args.batch_size):
            ch = items[s : s + args.batch_size]
            enc = btok(
                [x["byt5_in"] for x in ch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to("cuda:0")
            gen = bmod.generate(
                **enc,
                num_beams=args.num_beams,
                num_return_sequences=args.num_beams,
                max_new_tokens=220,
                early_stopping=True,
            )
            decs = btok.batch_decode(gen, skip_special_tokens=True)
            for i, it in enumerate(ch):
                it["cands"] = [
                    d.strip() for d in decs[i * args.num_beams : (i + 1) * args.num_beams]
                ]
    del bmod
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[xfam-byt5] ByT5-Large beam={args.num_beams} done in {time.time() - t0:.1f}s", flush=True
    )

    # 2. Score ALL ByT5 candidates with Frozen Tlahtolli-QE-4B!
    qm, qtok = load_qwen35_4b(args.qe_backbone, device="cuda:0", grad_ckpt=False)
    apply_4b_rslora(qm, r=32, alpha=64.0)
    sd = load_file(str(args.qe_adapter / "adapter_4b.safetensors"), device="cuda:0")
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
    hd.load_state_dict(torch.load(args.qe_head, map_location="cuda:0"))

    uniq_idx: dict[str, int] = {}
    uniq_texts: list[str] = []
    for it in items:
        for c in set(it["cands"]):
            t = format_qe4b_text(it["src"], c, it["src_lang"], it["tgt_lang"], it["variant"])
            if t not in uniq_idx:
                uniq_idx[t] = len(uniq_texts)
                uniq_texts.append(t)
    q_scores = score_qe4b_all(lm, hd, qtok, uniq_texts, batch_size=48)

    preds: dict[str, dict[str, list[str]]] = {}
    refs: dict[str, list[str]] = {}
    nah_sp: dict[str, bool] = {}
    for it in items:
        sp = it["split"]
        if sp not in preds:
            preds[sp] = {"byt5_beam8_top1": [], "byt5_qe4b_rerank": [], "byt5_oracle8": []}
            refs[sp] = []
            nah_sp[sp] = it["tgt_lang"] == "nah"
        refs[sp].append(it["tgt"])
        cs: list[str] = it["cands"]
        qs = [
            q_scores[
                uniq_idx[
                    format_qe4b_text(it["src"], c, it["src_lang"], it["tgt_lang"], it["variant"])
                ]
            ]
            for c in cs
        ]
        ors = [sacrebleu.sentence_chrf(c, [it["tgt"]], word_order=2).score for c in cs]
        preds[sp]["byt5_beam8_top1"].append(cs[0])
        preds[sp]["byt5_qe4b_rerank"].append(cs[max(range(len(cs)), key=lambda i: qs[i])])
        preds[sp]["byt5_oracle8"].append(cs[max(range(len(cs)), key=lambda i: ors[i])])

    report: dict[str, Any] = {"results": {}}
    for mode in ("byt5_beam8_top1", "byt5_qe4b_rerank", "byt5_oracle8"):
        to_r, to_i, fr_r = [], [], []
        am = 0.0
        for sp in sorted(preds):
            sc = score_predictions(preds[sp][mode], refs[sp], is_nah_target=nah_sp[sp])
            if nah_sp[sp]:
                to_r.append(float(sc["chrfpp"]))
                to_i.append(float(sc["chrfpp_inali"]))
                if sp == "americasnlp2021_dev_es_to_nah":
                    am = float(sc["chrf_wo0"])
            else:
                fr_r.append(float(sc["chrfpp"]))
        mt, mi, mf = (
            sum(to_r) / max(1, len(to_r)),
            sum(to_i) / max(1, len(to_i)),
            sum(fr_r) / max(1, len(fr_r)),
        )
        ma = (mt + mf) / 2.0
        report["results"][mode] = {
            "all": round(ma, 2),
            "to_nah": round(mt, 2),
            "to_nah_inali": round(mi, 2),
            "from_nah": round(mf, 2),
            "amnlp_chrf": round(am, 2),
        }
        print(
            f"[XFAM:{mode:18s}] ALL={ma:.2f} | ->NAH={mt:.2f} (INALI={mi:.2f}) "
            f"| NAH->={mf:.2f} | AMNLP={am:.2f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[xfam-byt5] ALL DONE in {(time.time() - t0) / 60:.1f}m -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
