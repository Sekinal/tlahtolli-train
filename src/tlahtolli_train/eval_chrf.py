"""Batched zero-leakage chrF++ evaluator for Qwen3.5-4B on AmericasNLP 2021 + Meta BOUQuET.

Reports both raw chrF++ and INALI orthography-normalized chrF++ across every benchmark split.
Runs natively on standard HuggingFace `Qwen3_5ForConditionalGeneration` + FLA 0.6.1 kernels
(zero Unsloth dependency).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import patch_qwen35_frontier_kernels
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    encode_qwen4_eval_prompt,
    load_qwen4_delta_checkpoint,
    load_qwen4_text_lm,
    merge_qwen4_moe_rslora,
)

VARIANT_NAMES_ES = {
    "nhe": "náhuatl de la Huasteca Oriental",
    "azz": "náhuatl de la Sierra de Puebla",
    "nlv": "náhuatl de Orizaba",
}
VARIANT_NAMES_EN = {
    "nhe": "Eastern Huasteca Nahuatl",
    "azz": "Highland Puebla Nahuatl",
    "nlv": "Orizaba Nahuatl",
}


def build_prompt(row: dict[str, str]) -> str:
    src = row["src"]
    src_lang = row["src_lang"]
    tgt_lang = row["tgt_lang"]
    v = row.get("variant", "unknown")

    if src_lang == "es" and tgt_lang == "nah":
        spec = f" (variante: {VARIANT_NAMES_ES[v]} ({v}))" if v in VARIANT_NAMES_ES else ""
        return f"Traduce del español al náhuatl{spec}. Responde solo con la traducción.\n{src}"
    if src_lang == "nah" and tgt_lang == "es":
        spec = f" ({VARIANT_NAMES_ES[v]})" if v in VARIANT_NAMES_ES else ""
        return f"Traduce del náhuatl{spec} al español. Responde solo con la traducción.\n{src}"
    if src_lang == "en" and tgt_lang == "nah":
        spec = f" ({VARIANT_NAMES_EN[v]} ({v}))" if v in VARIANT_NAMES_EN else ""
        return f"Translate from English to Nahuatl{spec}. Output only the translation.\n{src}"
    if src_lang == "nah" and tgt_lang == "en":
        spec = f" ({VARIANT_NAMES_EN[v]})" if v in VARIANT_NAMES_EN else ""
        return f"Translate from Nahuatl{spec} to English. Output only the translation.\n{src}"
    return f"Translate:\n{src}"


def clean_generation(text: str) -> str:
    """Strip any stray <think> tags or trailing newlines and keep the first clean translation."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def score_predictions(
    preds: list[str],
    refs: list[str],
    *,
    is_nah_target: bool = True,
) -> dict[str, float]:
    """Compute exact corpus chrF, chrF++, INALI-normalized chrF++, and BLEU."""
    import sacrebleu

    chrf_wo0 = sacrebleu.corpus_chrf(preds, [refs], word_order=0).score
    chrf_raw = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    bleu_raw = sacrebleu.corpus_bleu(preds, [refs]).score
    if is_nah_target:
        preds_norm = [to_inali_norm(p) for p in preds]
        refs_norm = [to_inali_norm(r) for r in refs]
        chrf_inali = sacrebleu.corpus_chrf(preds_norm, [refs_norm], word_order=2).score
        chrf_wo0_inali = sacrebleu.corpus_chrf(preds_norm, [refs_norm], word_order=0).score
    else:
        chrf_inali = chrf_raw
        chrf_wo0_inali = chrf_wo0
    return {
        "chrf_wo0": round(chrf_wo0, 2),
        "chrf_wo0_inali": round(chrf_wo0_inali, 2),
        "chrfpp": round(chrf_raw, 2),
        "chrfpp_inali": round(chrf_inali, 2),
        "bleu": round(bleu_raw, 2),
    }


def evaluate_suite(
    model: Any,
    tokenizer: Any,
    benchmarks: dict[str, list[dict[str, str]]],
    *,
    bench_keys: list[str],
    max_samples: int,
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    import sacrebleu
    import torch

    model.eval()
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    orig_padding_side = text_tok.padding_side
    text_tok.padding_side = "left"
    if text_tok.pad_token_id is None:
        text_tok.pad_token_id = text_tok.eos_token_id

    results: dict[str, Any] = {}
    t0 = time.time()

    try:
        for key in bench_keys:
            rows = benchmarks.get(key, [])
            if not rows:
                continue
            if max_samples > 0:
                rows = rows[:max_samples]

            use_qwen4_enc = "tokenization_qwen4" in tokenizer.__class__.__module__
            prompt_id_lists: list[list[int]] = []
            prompts: list[str] = []
            for r in rows:
                msgs = [{"role": "user", "content": build_prompt(r)}]
                if use_qwen4_enc:
                    prompt_id_lists.append(
                        encode_qwen4_eval_prompt(tokenizer, msgs, reasoning_effort="off")
                    )
                else:
                    txt = tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    prompts.append(str(txt))

            preds: list[str] = []
            refs = [r["tgt"] for r in rows]

            n_items = len(prompt_id_lists) if use_qwen4_enc else len(prompts)
            for i in range(0, n_items, batch_size):
                if use_qwen4_enc:
                    batch_ids = [seq[:1024] for seq in prompt_id_lists[i : i + batch_size]]
                    max_l = max(len(seq) for seq in batch_ids)
                    pad_id = int(text_tok.pad_token_id)
                    ids_t = torch.full((len(batch_ids), max_l), pad_id, dtype=torch.long)
                    mask_t = torch.zeros((len(batch_ids), max_l), dtype=torch.long)
                    for b_idx, seq in enumerate(batch_ids):
                        ln = len(seq)
                        ids_t[b_idx, max_l - ln :] = torch.tensor(seq, dtype=torch.long)
                        mask_t[b_idx, max_l - ln :] = 1
                    enc: dict[str, torch.Tensor] = {
                        "input_ids": ids_t.to("cuda"),
                        "attention_mask": mask_t.to("cuda"),
                    }
                else:
                    batch_prompts = prompts[i : i + batch_size]
                    enc = text_tok(
                        batch_prompts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1024,
                        add_special_tokens=False,
                    ).to("cuda")
                in_len = int(enc["input_ids"].shape[1])
                eos_arg: int | list[int] | None = text_tok.eos_token_id
                if use_qwen4_enc:
                    raw_eos = [
                        text_tok.eos_token_id,
                        text_tok.convert_tokens_to_ids("<|im_end|>"),
                        text_tok.convert_tokens_to_ids("<|endoftext|>"),
                    ]
                    valid_eos = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
                    if valid_eos:
                        eos_arg = valid_eos
                with torch.inference_mode():
                    out = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=text_tok.pad_token_id,
                        eos_token_id=eos_arg,
                    )
                gen_ids = out[:, in_len:]
                decoded = text_tok.batch_decode(gen_ids, skip_special_tokens=True)
                preds.extend(clean_generation(d) for d in decoded)

            chrf_wo0 = sacrebleu.corpus_chrf(preds, [refs], word_order=0).score
            chrf_raw = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
            bleu_raw = sacrebleu.corpus_bleu(preds, [refs]).score

            is_to_nah = rows[0]["tgt_lang"] == "nah"
            if is_to_nah:
                preds_norm = [to_inali_norm(p) for p in preds]
                refs_norm = [to_inali_norm(r) for r in refs]
                chrf_inali = sacrebleu.corpus_chrf(preds_norm, [refs_norm], word_order=2).score
                chrf_wo0_inali = sacrebleu.corpus_chrf(preds_norm, [refs_norm], word_order=0).score
            else:
                chrf_inali = chrf_raw
                chrf_wo0_inali = chrf_wo0

            results[key] = {
                "n": len(rows),
                "chrf_wo0": round(chrf_wo0, 2),
                "chrf_wo0_inali": round(chrf_wo0_inali, 2),
                "chrfpp": round(chrf_raw, 2),
                "chrfpp_inali": round(chrf_inali, 2),
                "bleu": round(bleu_raw, 2),
                "samples": [
                    {"src": rows[j]["src"], "ref": refs[j], "pred": preds[j]}
                    for j in range(min(5, len(rows)))
                ],
            }
            print(
                f"  {key:36s} | n={len(rows):4d} | "
                f"ChrF={chrf_wo0:5.2f} | chrF++={chrf_raw:5.2f} | "
                f"INALI={chrf_inali:5.2f} | BLEU={bleu_raw:5.2f}",
                flush=True,
            )
    finally:
        text_tok.padding_side = orig_padding_side

    elapsed = time.time() - t0
    to_nah_keys = [k for k in results if k.endswith(("_to_nah", "_to_nhe", "_to_azz", "_to_nlv"))]
    from_nah_keys = [k for k in results if k.endswith(("_to_es", "_to_en"))]
    return {
        "elapsed_sec": round(elapsed, 1),
        "mean_chrfpp_all": round(
            sum(results[k]["chrfpp"] for k in results) / max(1, len(results)), 2
        ),
        "mean_chrfpp_to_nah": round(
            sum(results[k]["chrfpp"] for k in to_nah_keys) / max(1, len(to_nah_keys)), 2
        ),
        "mean_chrfpp_to_nah_inali": round(
            sum(results[k]["chrfpp_inali"] for k in to_nah_keys) / max(1, len(to_nah_keys)), 2
        ),
        "mean_chrfpp_from_nah": round(
            sum(results[k]["chrfpp"] for k in from_nah_keys) / max(1, len(from_nah_keys)), 2
        ),
        "benchmarks": results,
    }


def main() -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3.5 / Qwen4 on Tlahtolli zero-leakage holdouts."
    )
    parser.add_argument("--model", type=str, required=True, help="HF repo or local checkpoint path")
    parser.add_argument(
        "--delta-dir",
        type=Path,
        default=None,
        help="Optional Qwen4 delta checkpoint dir (loads & merges in-memory for fast eval)",
    )
    parser.add_argument(
        "--qwen4",
        action="store_true",
        help="Use Qwen4MoeForCausalLM + CPU-PLE loader (auto-enabled if 'qwen4' in --model)",
    )
    parser.add_argument(
        "--ple-on-gpu",
        action="store_true",
        help="Place Qwen4 20B PLE table on GPU HBM3e (recommended on 288GB B300)",
    )
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--max-samples", type=int, default=150, help="0 = full benchmark")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    is_qwen4 = args.qwen4 or ("qwen4" in args.model.lower()) or (args.delta_dir is not None)
    print(f"[eval] Loading model: {args.model} (qwen4={is_qwen4})", flush=True)
    if is_qwen4:
        model, tokenizer, mem_info = load_qwen4_text_lm(
            args.model,
            device="cuda:0",
            gradient_checkpointing=False,
            ple_on_gpu=args.ple_on_gpu,
        )
        print(f"[eval] Qwen4 placement: {mem_info}", flush=True)
        if args.delta_dir is not None:
            man = json.loads((args.delta_dir / "delta_manifest.json").read_text(encoding="utf-8"))
            adapter_cfg = Qwen4AdapterConfig(**man["adapter_config"])
            apply_qwen4_moe_rslora(model, adapter_cfg)
            load_qwen4_delta_checkpoint(model, args.delta_dir)
            merged = merge_qwen4_moe_rslora(model)
            print(
                f"[eval] Loaded & merged {merged} Qwen4 rsLoRA modules from {args.delta_dir}",
                flush=True,
            )
        model.config.use_cache = True
        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = False
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            device_map="cuda",
        )
        model.config.use_cache = True
        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = False
        text_cfg = (
            model.config.get_text_config()
            if hasattr(model.config, "get_text_config")
            else model.config
        )
        if hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = True
        patch_qwen35_frontier_kernels(
            model,
            precision="bf16",
            use_compile=False,
            use_fla_conv=True,
            use_fla_norm=True,
            use_liger_ce=False,
        )

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    if args.split == "dev":
        keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    elif args.split == "test":
        keys = [k for k in sorted(benchmarks) if "_test_" in k]
    else:
        keys = sorted(benchmarks)

    print(
        f"[eval] Running {len(keys)} benchmarks (split={args.split}, "
        f"max_samples={args.max_samples}, max_new_tokens={args.max_new_tokens})...",
        flush=True,
    )
    summary = evaluate_suite(
        model,
        tokenizer,
        benchmarks,
        bench_keys=keys,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    summary["model"] = args.model
    summary["split"] = args.split
    summary["max_samples"] = args.max_samples

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[eval] DONE in {summary['elapsed_sec']}s | "
        f"ALL={summary['mean_chrfpp_all']} | "
        f"->NAH={summary['mean_chrfpp_to_nah']} (INALI={summary['mean_chrfpp_to_nah_inali']}) | "
        f"NAH->={summary['mean_chrfpp_from_nah']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
