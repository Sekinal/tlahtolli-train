"""Wave-4 Shared 8-GPU Multi-Specialist Draft Factory (Powers Moonshots A, B, and C!).

Generates diverse specialist drafts via `vLLM 0.30.0` sharded across all 8 RTX 5090 GPUs (~4 min!)
for TWO strictly zero-leakage pools (excluding ALL `eval_benchmarks.json` dev & test keys AND
ALL `reports/natural_contrasts/key.jsonl` keys!):
  1. `supervised` pool (`16,000` authentic human pairs: 70% `stage2_sft` [all living varieties,
     both ES<->NAH & EN<->NAH to prevent orthography drift!] + 30% `pivot_es_source`) x `K=8`
     drafts from our Wave-3 champions (`rl11_mono`, `fork_fwd`, `fork_rev`, `rl7_s90`, `rl10_bt`,
     `preview`) -> feeds **Moonshot A (`Tlahtolli-Synth-4B`)** & **Moonshot C (`Judge-4B`)**!
  2. `unseen_exit` pool (`12,000` unseen living prompts from `mono` + `pivot_es_source`)
     x `K=12` drafts -> scored by our frozen **`35.66` `SEL32_OOF`** super-teacher -> feeds
     **Moonshot B (`Gen-2 ExIt` Listwise/Margin-DPO into Single-Shot Greedy `4B`)**!
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch

from tlahtolli_train.cross_stage_selector_vllm import _render_no_think
from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen4_gspo import build_zero_leakage_rl_pool


def _load_banned(benchmarks_path: Path, contrasts_key: Path | None) -> set[str]:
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
    return banned


def _build_supervised_items(
    sft_parquet: Path,
    pivot_parquet: Path,
    benchmarks_path: Path,
    contrasts_key: Path | None,
    *,
    n_total: int,
    seed: int,
) -> list[dict[str, Any]]:
    """70% stage2_sft (exact living variety & orthography match!) + 30% pivot_es_source."""
    banned = _load_banned(benchmarks_path, contrasts_key)
    rng = random.Random(seed)

    # 1. Stage-2 SFT authentic human pairs (both ES<->NAH and EN<->NAH!)
    raw_sft = build_zero_leakage_rl_pool(sft_parquet, None, benchmarks_path, seed=seed)
    sft_fwd: list[dict[str, Any]] = []
    sft_rev: list[dict[str, Any]] = []
    seen_k: set[tuple[str, str]] = set()
    for it in raw_sft:
        if not (14 <= len(it.src_text) <= 220 and 14 <= len(it.reference) <= 220):
            continue
        ks, kr = dedup_key(it.src_text), dedup_key(it.reference)
        if ks in banned or kr in banned or (ks, kr) in seen_k:
            continue
        seen_k.add((ks, kr))
        rec = {
            "pool": "sft",
            "src": it.src_text,
            "tgt": it.reference,
            "src_lang": it.src_lang,
            "tgt_lang": it.tgt_lang,
            "variant": it.variant,
            "prompt": it.prompt_text,
        }
        if it.tgt_lang == "nah":
            sft_fwd.append(rec)
        else:
            sft_rev.append(rec)
    rng.shuffle(sft_fwd)
    rng.shuffle(sft_rev)

    # 2. Pivot ES <-> NAH authentic living pairs (30% share for extra lexical richness)
    df = pl.read_parquet(pivot_parquet)
    piv_fwd: list[dict[str, Any]] = []
    piv_rev: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "nhe").strip().lower()
        if not (18 <= len(es) <= 220 and 18 <= len(nah) <= 220):
            continue
        ke, kn = dedup_key(es), dedup_key(nah)
        if ke in banned or kn in banned:
            continue
        if (ke, kn) not in seen_k:
            seen_k.add((ke, kn))
            piv_fwd.append(
                {
                    "pool": "pivot",
                    "src": es,
                    "tgt": nah,
                    "src_lang": "es",
                    "tgt_lang": "nah",
                    "variant": var,
                    "prompt": build_prompt(
                        {"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": var}
                    ),
                }
            )
            piv_rev.append(
                {
                    "pool": "pivot",
                    "src": nah,
                    "tgt": es,
                    "src_lang": "nah",
                    "tgt_lang": "es",
                    "variant": var,
                    "prompt": build_prompt(
                        {"src": nah, "src_lang": "nah", "tgt_lang": "es", "variant": var}
                    ),
                }
            )
    rng.shuffle(piv_fwd)
    rng.shuffle(piv_rev)

    n_half = n_total // 2
    n_sft_dir = int(n_half * 0.70)
    n_piv_dir = n_half - n_sft_dir
    out = sft_fwd[:n_sft_dir] + piv_fwd[:n_piv_dir] + sft_rev[:n_sft_dir] + piv_rev[:n_piv_dir]
    rng.shuffle(out)
    for i, rec in enumerate(out):
        rec["global_id"] = i
        rec["candidates"] = []
        rec["sources"] = []
    return out


def _build_unseen_exit_items(
    mono_parquet: Path,
    pivot_parquet: Path,
    benchmarks_path: Path,
    contrasts_key: Path | None,
    *,
    n_total: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Unseen living prompts for Gen-2 ExIt (SEL32_OOF listwise/margin-DPO distillation)."""
    banned = _load_banned(benchmarks_path, contrasts_key)
    rng = random.Random(seed)
    fwd: list[dict[str, Any]] = []
    rev: list[dict[str, Any]] = []

    mdf = pl.read_parquet(mono_parquet)
    seen: set[str] = set()
    for row in mdf.iter_rows(named=True):
        nah = str(row.get("nah_text") or row.get("text") or "").strip()
        var = str(row.get("variant") or "nhe").strip().lower()
        if not (20 <= len(nah) <= 220):
            continue
        k = dedup_key(nah)
        if k in banned or k in seen:
            continue
        seen.add(k)
        tl = "es" if rng.random() < 0.65 else "en"
        rev.append(
            {
                "pool": "mono_nah",
                "src": nah,
                "tgt": "",
                "src_lang": "nah",
                "tgt_lang": tl,
                "variant": var,
                "prompt": build_prompt(
                    {"src": nah, "src_lang": "nah", "tgt_lang": tl, "variant": var}
                ),
            }
        )

    pdf = pl.read_parquet(pivot_parquet)
    seen_es: set[str] = set()
    for row in pdf.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        var = str(row.get("variant") or "nhe").strip().lower()
        if not (20 <= len(es) <= 220):
            continue
        k = dedup_key(es)
        if k in banned or k in seen_es:
            continue
        seen_es.add(k)
        fwd.append(
            {
                "pool": "pivot_es",
                "src": es,
                "tgt": "",
                "src_lang": "es",
                "tgt_lang": "nah",
                "variant": var,
                "prompt": build_prompt(
                    {"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": var}
                ),
            }
        )

    rng.shuffle(fwd)
    rng.shuffle(rev)
    half = n_total // 2
    out = fwd[:half] + rev[: n_total - half]
    rng.shuffle(out)
    for i, rec in enumerate(out):
        rec["global_id"] = i
        rec["candidates"] = []
        rec["sources"] = []
    return out


def main() -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser(description="Wave-4 Shared 8-GPU Multi-Specialist Draft Factory")
    p.add_argument("--mode", choices=["supervised", "unseen_exit"], required=True)
    p.add_argument("--sft-parquet", type=Path, required=True)
    p.add_argument("--mono-parquet", type=Path, required=True)
    p.add_argument("--pivot-parquet", type=Path, required=True)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--contrasts-key", type=Path, default=None)
    p.add_argument("--n-total", type=int, default=16000)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--num-shards", type=int, default=8)
    p.add_argument("--model-spec", action="append", required=True)
    p.add_argument("--seed", type=int, default=4001)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    if args.mode == "supervised":
        all_items = _build_supervised_items(
            args.sft_parquet,
            args.pivot_parquet,
            args.benchmarks,
            args.contrasts_key,
            n_total=args.n_total,
            seed=args.seed,
        )
    else:
        all_items = _build_unseen_exit_items(
            args.mono_parquet,
            args.pivot_parquet,
            args.benchmarks,
            args.contrasts_key,
            n_total=args.n_total,
            seed=args.seed,
        )

    items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_id]
    print(
        f"[w4-drafts:{args.mode} s{args.shard_id}] Assigned {len(items)}/{len(all_items)} items",
        flush=True,
    )

    specs: list[tuple[str, str, int, int]] = []
    for raw in args.model_spec:
        parts = raw.split(":")
        specs.append((parts[0], parts[1], int(parts[2]), int(parts[3])))

    for m_idx, (name, mpath, n_fwd, n_rev) in enumerate(specs):
        mt0 = time.time()
        tok = AutoTokenizer.from_pretrained(mpath)
        llm = LLM(
            model=mpath,
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=0.86,
            enable_prefix_caching=True,
            language_model_only=True,
        )
        for is_fwd, n_req in ((True, n_fwd), (False, n_rev)):
            if n_req <= 0:
                continue
            idxs = [i for i, it in enumerate(items) if (it["tgt_lang"] == "nah") == is_fwd]
            if not idxs:
                continue
            rendered = [_render_no_think(tok, items[i]["prompt"]) for i in idxs]
            # 1 greedy + (n_req - 1) sampled per specialist for crisp diversity!
            go = llm.generate(
                rendered, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False
            )
            for ii, o in zip(idxs, go, strict=True):
                items[ii]["candidates"].append(
                    clean_generation(o.outputs[0].text if o.outputs else "")
                )
                items[ii]["sources"].append(f"{name}:greedy")
            if n_req > 1:
                so = llm.generate(
                    rendered,
                    SamplingParams(
                        n=n_req - 1,
                        temperature=0.80,
                        top_p=0.94,
                        max_tokens=160,
                        seed=args.seed + m_idx * 41 + args.shard_id,
                    ),
                    use_tqdm=False,
                )
                for ii, o in zip(idxs, so, strict=True):
                    for cand in o.outputs:
                        items[ii]["candidates"].append(clean_generation(cand.text))
                        items[ii]["sources"].append(f"{name}:samp")
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[w4-drafts:{args.mode} s{args.shard_id}] {name} done ({time.time() - mt0:.1f}s)",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(
        f"[w4-drafts:{args.mode} s{args.shard_id}] SAVED {len(items)} -> {args.output} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
