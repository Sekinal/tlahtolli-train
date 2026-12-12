"""100% Zero-Exposure Mirrored Source-Switch Accuracy (SSA) Audit on Meta BOUQuET dev.

Astra flagged that the 83 alignments in `reports/natural_contrasts/key.jsonl` appeared in
`stage2_sft.parquet`, meaning `Qwen3.5-4B Preview` had prior Stage-2 exposure.

This audit tests **STRICTLY ZERO-EXPOSURE** sentences from `eval_benchmarks.json` (`bouquet_dev`
living Nahuatl splits: `nhe`, `azz`, `nlv` — 100% excluded from ALL pretraining, SFT, BT, and RL!):
  For each unseen `(es, nah, var)` pair where `make_minimal_counterfactual(es, "es")` flips
  pronoun/number/negation/polarity cleanly to `es_flip`:
    - Test 1 (`Source-Sensitivity`): `Q(es, nah) > Q(es_flip, nah)` on unseen living Nahuatl!
    - Test 2 (`Hyp-Sensitivity`):    `Q(nah, es) > Q(nah, es_flip)` on unseen living Nahuatl!
    - Test 3 (`Unseen 2x2 Swap`):    For pairs of unseen same-variety BOUQuET dev sentences
      `(x1, y1)` and `(x2, y2)`, test `Q(x1, y1) > Q(x1, y2) AND Q(x2, y2) > Q(x2, y1)`!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from tlahtolli_train.qwen35_4b_counterfactual_selfplay import make_minimal_counterfactual
from tlahtolli_train.qwen35_4b_gspo import apply_4b_rslora, load_qwen35_4b
from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text, score_qe4b_all
from tlahtolli_train.tlahtolli_qe_comet import build_qe_model, format_qe_input, score_qe_all


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-Exposure BOUQuET-dev Semantic & SSA Audit")
    p.add_argument("--arch", choices=["xlmr", "qwen4b"], required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--init-adapter", type=Path, default=None)
    p.add_argument("--init-head", type=Path, required=True)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    unseen_rows: list[tuple[str, str, str, str]] = []
    for k in sorted(benchmarks):
        if not k.startswith("bouquet_dev_es_to_"):
            continue
        unseen_rows.extend(
            (r["src"], r["tgt"], r.get("variant", "unknown"), k) for r in benchmarks[k]
        )

    cf_items: list[tuple[str, str, str, str, str]] = []
    for es, nah, var, k in unseen_rows:
        cf = make_minimal_counterfactual(es, "es")
        if cf is not None and cf[0] != es:
            cf_items.append((es, cf[0], nah, var, f"{k}:{cf[1]}"))

    # Build 2x2 same-variety unseen mirrored pairs (adjacent sentences in same BOUQuET split)
    mirror_2x2: list[tuple[str, str, str, str, str]] = []
    by_sp: dict[str, list[tuple[str, str, str]]] = {}
    for es, nah, var, k in unseen_rows:
        by_sp.setdefault(k, []).append((es, nah, var))
    for rows in by_sp.values():
        for i in range(0, len(rows) - 1, 2):
            (x1, y1, v1), (x2, y2, _v2) = rows[i], rows[i + 1]
            mirror_2x2.append((x1, y1, x2, y2, v1))

    if args.arch == "xlmr":
        enc, head, tok = build_qe_model(args.backbone, device="cuda:0")
        head.load_state_dict(torch.load(args.init_head, map_location="cuda:0"))

        def _score(tups: list[tuple[str, str, str, str, str]]) -> list[float]:
            return score_qe_all(
                enc, head, tok, [format_qe_input(*t) for t in tups], batch_size=128, device="cuda:0"
            )
    else:
        from safetensors.torch import load_file

        model, tok = load_qwen35_4b(args.backbone, device="cuda:0", grad_ckpt=False)
        apply_4b_rslora(model, r=32, alpha=64.0)
        assert args.init_adapter is not None
        sd = load_file(str(args.init_adapter / "adapter_4b.safetensors"), device="cuda:0")
        model.load_state_dict(sd, strict=False)
        lm = getattr(model, "model", model)
        if hasattr(lm, "language_model"):
            lm = lm.language_model
        d_m = int(model.get_input_embeddings().weight.shape[1])
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(d_m),
            torch.nn.Linear(d_m, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 1),
        ).to("cuda:0")
        head.load_state_dict(torch.load(args.init_head, map_location="cuda:0"))

        def _score(tups: list[tuple[str, str, str, str, str]]) -> list[float]:
            return score_qe4b_all(
                lm, head, tok, [format_qe4b_text(*t) for t in tups], batch_size=48
            )

    # Test 1: Unseen ES->NAH source-flip sensitivity Q(es, nah) > Q(es_flip, nah)
    s_pos = _score([(x[0], x[2], "es", "nah", x[3]) for x in cf_items])
    s_neg = _score([(x[1], x[2], "es", "nah", x[3]) for x in cf_items])
    src_acc = sum(a > b for a, b in zip(s_pos, s_neg, strict=True)) / float(max(1, len(cf_items)))

    # Test 2: Unseen NAH->ES hyp-flip sensitivity Q(nah, es) > Q(nah, es_flip)
    h_pos = _score([(x[2], x[0], "nah", "es", x[3]) for x in cf_items])
    h_neg = _score([(x[2], x[1], "nah", "es", x[3]) for x in cf_items])
    hyp_acc = sum(a > b for a, b in zip(h_pos, h_neg, strict=True)) / float(max(1, len(cf_items)))

    # Test 3: Unseen 2x2 mirrored source-switch Q(x1,y1)>Q(x1,y2) & Q(x2,y2)>Q(x2,y1)
    m11 = _score([(x1, y1, "es", "nah", v) for x1, y1, _x2, _y2, v in mirror_2x2])
    m12 = _score([(x1, y2, "es", "nah", v) for x1, _y1, _x2, y2, v in mirror_2x2])
    m22 = _score([(x2, y2, "es", "nah", v) for _x1, _y1, x2, y2, v in mirror_2x2])
    m21 = _score([(x2, y1, "es", "nah", v) for _x1, y1, x2, _y2, v in mirror_2x2])
    both_ok = sum(
        (a > b) and (c > d)
        for a, b, c, d in zip(m11, m12, m22, m21, strict=True)
    )
    ssa_unseen = both_ok / float(max(1, len(mirror_2x2)))

    out: dict[str, Any] = {
        "arch": args.arch,
        "n_unseen_cf": len(cf_items),
        "unseen_es_to_nah_src_flip_acc": round(src_acc, 4),
        "unseen_nah_to_es_hyp_flip_acc": round(hyp_acc, 4),
        "n_unseen_2x2_groups": len(mirror_2x2),
        "unseen_2x2_ssa_both_right": round(ssa_unseen, 4),
        "unseen_2x2_counts": f"{both_ok}/{len(mirror_2x2)}",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ZERO-EXPOSURE BOUQuET-DEV AUDIT] {json.dumps(out)}", flush=True)


if __name__ == "__main__":
    main()
