"""Wave-4 Sharded 8-GPU Frozen SEL32_OOF Scorer for the Shared Expert Bank.

Scores any candidate pool (`.jsonl` or `.json`, e.g. `sup_drafts/shard_{g}.jsonl`,
`mixed_pool_32_dev.json`, or `calib_pool_16_internal.json`) using our exact frozen Wave-3
`SEL32_DIRECTIONAL_OOF` pipeline (`f_prev`, `b_prev`, `Tlahtolli-QE-4B` v1 S500,
`Tlahtolli-QE-4B-v1.5` S125, `Tlahtolli-QE-XLM-Large-v2D`, `C_plain`, `C_bal`, `C_elite`,
`Q_cons`, and integrity guard) + attaches authentic human reference `utilities` (when `tgt` is
present).

Outputs clean `.jsonl` consumed uniformly by ALL THREE Wave-4 Moonshots:
  - Moonshot A: `Tlahtolli-Synth-4B` (Human-Target MMR Multi-Draft Fusion)
  - Moonshot B: `Gen-2 ExIt` (Soft Listwise KL + Student-Greedy Margin Distillation)
  - Moonshot C: `Tlahtolli-Judge-4B` (Antisymmetric Top-6 Pairwise Tournament)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.sel32_directional_oof import _score_pool_features


def _load_records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix == ".jsonl" or raw.startswith("{"):
        return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    data = json.loads(raw)
    if not isinstance(data, list):
        msg = f"Expected JSON list in {path}, got {type(data).__name__}"
        raise TypeError(msg)
    return list(data)


def _compute_ref_utilities(cands: list[str], ref: str, *, is_to_nah: bool) -> list[float]:
    import sacrebleu

    r = ref.strip()
    if not r:
        return []
    r_in = to_inali_norm(r) if is_to_nah else r
    out: list[float] = []
    for c in cands:
        cc = c.strip()
        if not cc:
            out.append(0.0)
            continue
        raw_s = float(sacrebleu.sentence_chrf(cc, [r], word_order=2).score) / 100.0
        if not is_to_nah:
            out.append(raw_s)
        else:
            in_s = (
                float(sacrebleu.sentence_chrf(to_inali_norm(cc), [r_in], word_order=2).score)
                / 100.0
            )
            out.append(0.80 * raw_s + 0.20 * in_s)
    return out


def _apply_frozen_sel_scores(
    f_arr: np.ndarray, valid: list[bool], fitted: dict[str, Any]
) -> list[float]:
    w = np.array(fitted["weights"], dtype=np.float64)
    sc = np.array(fitted["scale"], dtype=np.float64)
    xc = (f_arr - f_arr.mean(axis=0, keepdims=True)) / sc
    scores = xc @ w
    v_arr = np.array(valid, dtype=bool)
    if v_arr.any():
        scores = np.where(v_arr, scores, -1e4)
    return [float(x) for x in scores.tolist()]


def main() -> None:
    p = argparse.ArgumentParser(description="Wave-4 Frozen SEL32_OOF Expert Bank Scorer")
    p.add_argument("--input", type=Path, required=True, help="Input .json or .jsonl candidate pool")
    p.add_argument("--output", type=Path, required=True, help="Output .jsonl scored bank")
    p.add_argument(
        "--selector-json",
        type=Path,
        required=True,
        help="Frozen sel32_directional_oof_dev.json containing `fitted_selectors`",
    )
    p.add_argument("--preview-model", required=True)
    p.add_argument("--qe4b-v1-adapter", type=Path, required=True)
    p.add_argument("--qe4b-v1-head", type=Path, required=True)
    p.add_argument("--qe4b-v15-adapter", type=Path, required=True)
    p.add_argument("--qe4b-v15-head", type=Path, required=True)
    p.add_argument("--qe-xlm-dir", type=Path, required=True)
    p.add_argument(
        "--elite-tags",
        default="rl11_mono,fork_fwd,fork_rev,rl7_s90,rl7_tri,rl6a_fwd,rl6b_rev,bt_s300",
    )
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--microbatch-seqs", type=int, default=32)
    args = p.parse_args()

    t0 = time.time()
    sel_cfg = json.loads(args.selector_json.read_text(encoding="utf-8"))
    fitted = sel_cfg["fitted_selectors"]
    fitted_to_nah: dict[str, Any] = fitted["to_nah"]
    fitted_from_nah: dict[str, Any] = fitted["from_nah"]

    all_items = _load_records(args.input)
    if args.num_shards > 1:
        items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_id]
    else:
        items = all_items
    print(
        f"[w4-score s{args.shard_id}/{args.num_shards}] Scoring {len(items):,}/{len(all_items):,} "
        f"items from {args.input}",
        flush=True,
    )

    # Normalize required fields for `_score_pool_features`
    norm_items: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        cands = [str(c) for c in it.get("candidates", [])]
        if not cands:
            continue
        rec = dict(it)
        rec["split"] = str(it.get("split") or it.get("pool") or "train")
        rec["greedy"] = str(it.get("greedy") or cands[0])
        rec["tgt"] = str(it.get("tgt") or "")
        rec["candidates"] = cands
        rec["sources"] = list(it.get("sources") or ["unk:0"] * len(cands))
        rec["global_id"] = int(it.get("global_id", idx))
        norm_items.append(rec)

    elite = {t.strip() for t in args.elite_tags.split(",") if t.strip()}
    feat_data = _score_pool_features(
        norm_items,
        preview_model=args.preview_model,
        qe4b_v1_adapter=args.qe4b_v1_adapter,
        qe4b_v1_head=args.qe4b_v1_head,
        qe4b_v2_adapter=args.qe4b_v15_adapter,
        qe4b_v2_head=args.qe4b_v15_head,
        qe_xlm_dir=args.qe_xlm_dir,
        elite_tags=elite,
        microbatch_seqs=args.microbatch_seqs,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for it, frow in zip(norm_items, feat_data["rows"], strict=True):
            is_nah = bool(frow["is_to_nah"])
            f_arr = np.array(frow["features"], dtype=np.float64)
            valid = [bool(v) for v in frow["valid"]]
            sel_scores = _apply_frozen_sel_scores(
                f_arr, valid, fitted_to_nah if is_nah else fitted_from_nah
            )
            utils = _compute_ref_utilities(it["candidates"], it["tgt"], is_to_nah=is_nah)
            out_rec = {
                "global_id": it["global_id"],
                "split": it["split"],
                "pool": it.get("pool", it["split"]),
                "src": it["src"],
                "tgt": it["tgt"],
                "src_lang": it["src_lang"],
                "tgt_lang": it["tgt_lang"],
                "variant": it["variant"],
                "prompt": it["prompt"],
                "greedy": it["greedy"],
                "candidates": it["candidates"],
                "sources": it["sources"],
                "sel_scores": [round(x, 6) for x in sel_scores],
                "utilities": [round(x, 6) for x in utils],
                "valid": valid,
            }
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    print(
        f"[w4-score s{args.shard_id}/{args.num_shards}] WROTE {len(norm_items):,} scored rows -> "
        f"{args.output} in {(time.time() - t0) / 60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
