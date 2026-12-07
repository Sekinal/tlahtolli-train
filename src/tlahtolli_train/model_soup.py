"""Model Souping / Weighted Checkpoint Merging (Llama 3 / OLMo-2 / Liquid LFM2.5).

Averages two or more HuggingFace bf16 safetensors checkpoints trained from the same
WSD Stable Trunk into a single merged checkpoint, preserving fp32 parameters (e.g. GDN A_log),
non-floating buffers, tied embed_tokens/lm_head aliasing, and use_cache=True.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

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
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError(f"Weights must be non-negative with positive sum, got {weights}")
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    print(f"[model_soup] Merging {n} checkpoints with weights={weights}...", flush=True)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.models[0], dtype="auto", device_map="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.models[0])
    is_tied = False
    if hasattr(base_model, "lm_head") and hasattr(base_model.model, "language_model"):
        lm_w = base_model.lm_head.weight
        emb_w = base_model.model.language_model.embed_tokens.weight
        is_tied = lm_w.untyped_storage().data_ptr() == emb_w.untyped_storage().data_ptr()

    base_sd = base_model.state_dict()
    orig_dtypes = {k: v.dtype for k, v in base_sd.items()}
    param_keys = {k for k, _ in base_model.named_parameters()}
    acc_sd: dict[str, torch.Tensor] = {
        k: (
            v.to(torch.float32) * weights[0]
            if (k in param_keys and v.is_floating_point())
            else v.clone()
        )
        for k, v in base_sd.items()
    }
    del base_sd

    for path, w in zip(args.models[1:], weights[1:], strict=True):
        print(f"[model_soup] Accumulating {path} (w={w:.4f})...", flush=True)
        m = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype="auto", device_map="cpu")
        sd = m.state_dict()
        if set(sd.keys()) != set(acc_sd.keys()):
            diff = set(acc_sd.keys()) ^ set(sd.keys())
            raise ValueError(f"State dict key mismatch in {path}: {sorted(diff)[:10]}")
        for k, v in sd.items():
            if v.shape != acc_sd[k].shape:
                raise ValueError(f"Shape mismatch on {k}: {v.shape} vs {acc_sd[k].shape}")
            if k in param_keys and v.is_floating_point():
                acc_sd[k].add_(v.to(torch.float32), alpha=w)
        del m, sd

    final_sd: dict[str, torch.Tensor] = {}
    for k in list(acc_sd.keys()):
        t = acc_sd.pop(k).to(orig_dtypes[k]).contiguous()
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values in souped tensor {k}")
        final_sd[k] = t

    text_cfg = (
        base_model.config.get_text_config()
        if hasattr(base_model.config, "get_text_config")
        else base_model.config
    )
    if (
        is_tied
        and "lm_head.weight" in final_sd
        and "model.language_model.embed_tokens.weight" in final_sd
    ):
        final_sd["lm_head.weight"] = final_sd["model.language_model.embed_tokens.weight"]

    base_model.config.use_cache = True
    if hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = True

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(str(args.output_dir), state_dict=final_sd, safe_serialization=True)
    tokenizer.save_pretrained(str(args.output_dir))
    (args.output_dir / "soup_manifest.json").write_text(
        json.dumps({"models": args.models, "weights": weights}, indent=2), encoding="utf-8"
    )
    print(f"[model_soup] Saved souped bf16 model -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
