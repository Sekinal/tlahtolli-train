"""Model Souping / Weighted Checkpoint Merging (Llama 3 / OLMo-2 / Liquid LFM2.5).

Averages two or more HuggingFace bf16 safetensors checkpoints trained from the same
WSD Stable Trunk into a single merged bf16 model for zero-cost quality & stability gains.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def main() -> None:
    parser = argparse.ArgumentParser(description="Weighted bf16 model souping for Qwen3.5")
    parser.add_argument("--models", nargs="+", required=True, help="Paths to >=2 HF checkpoints")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional weights")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    n = len(args.models)
    if n < 2:
        raise ValueError("Provide at least 2 model paths to soup")
    weights = args.weights if args.weights is not None else [1.0 / n] * n
    if len(weights) != n:
        raise ValueError("--weights length must match --models length")
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    print(f"[model_soup] Merging {n} checkpoints with weights={weights}...", flush=True)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.models[0], dtype=torch.bfloat16, device_map="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.models[0])

    acc_sd: dict[str, torch.Tensor] = {
        k: v.to(torch.float32) * weights[0] for k, v in base_model.state_dict().items()
    }

    for path, w in zip(args.models[1:], weights[1:], strict=True):
        print(f"[model_soup] Accumulating {path} (w={w:.4f})...", flush=True)
        m = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cpu"
        )
        sd = m.state_dict()
        for k, v in sd.items():
            if k in acc_sd:
                acc_sd[k].add_(v.to(torch.float32), alpha=w)
        del m, sd

    final_sd = {k: v.to(torch.bfloat16).contiguous() for k, v in acc_sd.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(str(args.output_dir), state_dict=final_sd, safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))
    (args.output_dir / "soup_manifest.json").write_text(
        json.dumps({"models": args.models, "weights": weights}, indent=2), encoding="utf-8"
    )
    print(f"[model_soup] Saved souped bf16 model -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
