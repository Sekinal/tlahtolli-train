"""Wave-2 Priority #6: Fast Linear Interpolation & Task-Vector Model Souping for Qwen3.5-4B.

Evaluates two zero-training weight-space merges across our Wave-1 specialists:
  1. `linear`:  theta_lambda = (1 - lambda) * theta_A + lambda * theta_B
  2. `taskvec`: theta_merge  = theta_0 + alpha * (theta_F - theta_0) + gamma * (theta_R - theta_0)

Directly merges BF16 safetensors on CPU RAM (~5s per merge!) and evaluates full 14-split
zero-leakage `dev` via vLLM 0.30.0 (~8 seconds for all 2,100 sentences!!).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions


def _load_model_state(model_dir: Path) -> dict[str, torch.Tensor]:
    single = model_dir / "model.safetensors"
    if single.exists():
        return load_file(str(single), device="cpu")
    shards = sorted(model_dir.glob("model-*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors found in {model_dir}")
    merged: dict[str, torch.Tensor] = {}
    for sh in shards:
        merged.update(load_file(str(sh), device="cpu"))
    return merged


def _write_merged_dir(state: dict[str, torch.Tensor], template_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        src = template_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    save_file(state, str(out_dir / "model.safetensors"))


def eval_dir_vllm(
    model_dir: Path,
    benchmarks: dict[str, list[dict[str, str]]],
    *,
    max_samples: int = 150,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=640,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        language_model_only=True,
    )
    dev_keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    prompts: list[str] = []
    meta: list[tuple[str, str, bool]] = []
    for k in dev_keys:
        for r in benchmarks[k][:max_samples]:
            p = build_prompt(r)
            rendered = str(
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            prompts.append(rendered)
            meta.append((k, r["tgt"], r["tgt_lang"] == "nah"))

    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)
    del llm
    torch.cuda.empty_cache()

    preds_by_sp: dict[str, list[str]] = {}
    refs_by_sp: dict[str, list[str]] = {}
    nah_by_sp: dict[str, bool] = {}
    for (sp, ref, is_nah), o in zip(meta, outs, strict=True):
        preds_by_sp.setdefault(sp, []).append(
            clean_generation(o.outputs[0].text if o.outputs else "")
        )
        refs_by_sp.setdefault(sp, []).append(ref)
        nah_by_sp[sp] = is_nah

    to_r: list[float] = []
    to_i: list[float] = []
    fr_r: list[float] = []
    amnlp = 0.0
    for sp in sorted(preds_by_sp):
        sc = score_predictions(preds_by_sp[sp], refs_by_sp[sp], is_nah_target=nah_by_sp[sp])
        if nah_by_sp[sp]:
            to_r.append(float(sc["chrfpp"]))
            to_i.append(float(sc["chrfpp_inali"]))
            if sp == "americasnlp2021_dev_es_to_nah":
                amnlp = float(sc["chrf_wo0"])
        else:
            fr_r.append(float(sc["chrfpp"]))
    m_to = sum(to_r) / max(1, len(to_r))
    m_in = sum(to_i) / max(1, len(to_i))
    m_fr = sum(fr_r) / max(1, len(fr_r))
    return {
        "all": round((m_to + m_fr) / 2.0, 2),
        "to_nah": round(m_to, 2),
        "to_nah_inali": round(m_in, 2),
        "from_nah": round(m_fr, 2),
        "amnlp_chrf": round(amnlp, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast vLLM Linear/Task-Vector Soup Screener")
    parser.add_argument("--mode", choices=["linear", "taskvec"], required=True)
    parser.add_argument(
        "--model-a", type=Path, required=True, help="Model A (or Forward specialist)"
    )
    parser.add_argument(
        "--model-b", type=Path, required=True, help="Model B (or Reverse specialist)"
    )
    parser.add_argument("--base-model", type=Path, default=None, help="Common ancestor for taskvec")
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=150)
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )

    sd_a = _load_model_state(args.model_a)
    sd_b = _load_model_state(args.model_b)
    sd_0 = _load_model_state(args.base_model) if args.base_model is not None else None

    results: list[dict[str, Any]] = []
    best_all = -1.0
    best_tag = ""

    if args.mode == "linear":
        grid: list[tuple[str, float, float]] = [
            (f"lam_{lam:.2f}", 1.0 - lam, lam) for lam in (0.25, 0.50, 0.75)
        ]
    else:
        if sd_0 is None:
            raise ValueError("--base-model is required for taskvec mode")
        grid = [(f"a{a:.2f}_g{g:.2f}", a, g) for a in (0.75, 1.00) for g in (0.35, 0.65, 1.00)]

    tmp_dir = args.output_dir / "_tmp_eval"
    best_dir = args.output_dir / "best_soup_merged"

    for tag, w1, w2 in grid:
        mt0 = time.time()
        merged: dict[str, torch.Tensor] = {}
        for k, ta in sd_a.items():
            if not ta.is_floating_point() or k not in sd_b:
                merged[k] = ta
                continue
            if args.mode == "linear":
                m = (w1 * ta.float() + w2 * sd_b[k].float()).to(ta.dtype)
            else:
                assert sd_0 is not None
                t0_w = sd_0[k].float()
                m = (t0_w + w1 * (ta.float() - t0_w) + w2 * (sd_b[k].float() - t0_w)).to(ta.dtype)
            merged[k] = m
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        _write_merged_dir(merged, args.model_a, tmp_dir)
        del merged
        sc = eval_dir_vllm(tmp_dir, benchmarks, max_samples=args.max_samples)
        row = {"tag": tag, "w1": w1, "w2": w2, **sc, "sec": round(time.time() - mt0, 1)}
        results.append(row)
        print(
            f"[soup:{tag:12s}] ALL={sc['all']} | ->NAH={sc['to_nah']} "
            f"(INALI={sc['to_nah_inali']}) | NAH->={sc['from_nah']} | AMNLP={sc['amnlp_chrf']} "
            f"({row['sec']}s)",
            flush=True,
        )
        if float(sc["all"]) > best_all:
            best_all = float(sc["all"])
            best_tag = tag
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.move(str(tmp_dir), str(best_dir))

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    out_json = args.output_dir / "soup_results.json"
    out_json.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "best_tag": best_tag,
                "best_all": best_all,
                "results": results,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[soup] DONE in {time.time() - t0:.1f}s | best={best_tag} ({best_all})", flush=True)


if __name__ == "__main__":
    main()
