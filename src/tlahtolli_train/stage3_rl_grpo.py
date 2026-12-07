"""Stage 3: Verifiable-Reward GRPO / GSPO RL for Nahuatl & Pipil MT on Qwen3.5-4B.

Optimizes directly for translation quality using 4 deterministic, zero-hallucination rewards:
  1. Exact sentence-level chrF++ vs. human reference (0.45)
  2. INALI-normalized sentence-level chrF++ for ->NAH (0.25)
  3. Anti-repetition / n-gram diversity reward to eliminate greedy loops (0.15)
  4. Format, length-ratio, and target-language purity reward (0.15)
"""

from __future__ import annotations

import unsloth  # noqa: F401
import argparse
import inspect
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import sacrebleu
import torch
import torch._dynamo
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel

torch._dynamo.config.suppress_errors = True

_SALTILLO_GLYPHS_RE = re.compile(r"[Ꞌꞌʼʔ]")
_MACRON_TRANS = str.maketrans("āēīōĀĒĪŌ", "aeioAEIO")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōꞋꞌʼʔ']+")
_WS_RE = re.compile(r"\s+")

# High-frequency Spanish function words that should NOT dominate a Nahuatl translation
_ES_FUNC_WORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "una",
        "unos",
        "unas",
        "del",
        "para",
        "porque",
        "pero",
        "muy",
        "también",
        "tambien",
        "cuando",
        "donde",
        "sobre",
        "entre",
        "hacia",
        "desde",
        "ellos",
        "ellas",
        "nosotros",
        "ustedes",
    }
)


def to_inali_norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_MACRON_TRANS)

    def _conv(m: re.Match[str]) -> str:
        w = m.group(0).lower()
        w = _SALTILLO_GLYPHS_RE.sub("h", w)
        w = re.sub(r"(?<=[aeio])'(?=[a-z]|$)", "h", w)
        w = re.sub(r"(?<=[aeio])j(?=[bcdfghklmnpqrstvwxyz]|$)", "h", w)
        w = w.replace("ch", "\x01")
        w = re.sub(r"cu(?=[aeio])", "kw", w)
        w = re.sub(r"hu(?=[aeio])", "w", w)
        w = re.sub(r"uh(?=[bcdfghklmnpqrstvwxyz\x01]|$)", "w", w)
        w = re.sub(r"uc(?=[bcdfghklmnpqrstvwxyz\x01]|$)", "kw", w)
        w = re.sub(r"qu(?=[ei])", "k", w)
        w = re.sub(r"c(?=[ei])", "s", w)
        w = w.replace("c", "k")
        w = w.replace("tz", "ts").replace("z", "s")
        return w.replace("\x01", "ch")

    return _WS_RE.sub(" ", _WORD_RE.sub(_conv, text)).strip()


def _extract_text(completion: Any) -> str:
    if isinstance(completion, list) and completion:
        txt = str(completion[0].get("content", ""))
    else:
        txt = str(completion)
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1]
    return txt.strip()


def chrf_reward_fn(
    completions: list[Any],
    reference: list[str],
    **kwargs: Any,
) -> list[float]:
    scores: list[float] = []
    for comp, ref in zip(completions, reference, strict=True):
        pred = _extract_text(comp)
        if not pred:
            scores.append(0.0)
            continue
        first_line = pred.splitlines()[0].strip()
        s = sacrebleu.sentence_chrf(first_line, [ref], word_order=2).score / 100.0
        scores.append(float(s))
    return scores


def inali_chrf_reward_fn(
    completions: list[Any],
    reference: list[str],
    tgt_lang: list[str],
    **kwargs: Any,
) -> list[float]:
    scores: list[float] = []
    for comp, ref, tl in zip(completions, reference, tgt_lang, strict=True):
        pred = _extract_text(comp)
        if not pred:
            scores.append(0.0)
            continue
        first_line = pred.splitlines()[0].strip()
        if tl == "nah":
            p_n = to_inali_norm(first_line)
            r_n = to_inali_norm(ref)
            s = sacrebleu.sentence_chrf(p_n, [r_n], word_order=2).score / 100.0
        else:
            s = sacrebleu.sentence_chrf(first_line, [ref], word_order=2).score / 100.0
        scores.append(float(s))
    return scores


def anti_repetition_reward_fn(completions: list[Any], **kwargs: Any) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        pred = _extract_text(comp)
        toks = pred.lower().split()
        if len(toks) < 3:
            scores.append(0.0 if not toks else 0.5)
            continue
        # Check max consecutive identical token run & trigram repetition ratio
        max_run = 1
        cur_run = 1
        for i in range(1, len(toks)):
            if toks[i] == toks[i - 1]:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        if max_run >= 3:
            scores.append(-1.0)
            continue
        bigrams = list(zip(toks, toks[1:]))
        uniq_bi = len(set(bigrams)) / max(1, len(bigrams))
        most_common = Counter(toks).most_common(1)[0][1]
        if most_common >= max(4, int(len(toks) * 0.45)):
            scores.append(-0.8)
        else:
            scores.append(float(uniq_bi))
    return scores


def format_and_purity_reward_fn(
    completions: list[Any],
    reference: list[str],
    tgt_lang: list[str],
    **kwargs: Any,
) -> list[float]:
    scores: list[float] = []
    for comp, ref, tl in zip(completions, reference, tgt_lang, strict=True):
        raw = str(comp[0].get("content", "")) if isinstance(comp, list) and comp else str(comp)
        pred = _extract_text(comp)
        if not pred:
            scores.append(-1.0)
            continue
        reward = 0.0
        # Penalize stray <think> or multi-line commentary
        if "<think>" in raw or "\n" in pred:
            reward -= 0.4
        else:
            reward += 0.3

        # Healthy length ratio relative to reference
        p_len = max(1, len(pred.split()))
        r_len = max(1, len(ref.split()))
        ratio = p_len / r_len
        if 0.5 <= ratio <= 1.7:
            reward += 0.4
        elif ratio < 0.3 or ratio > 2.6:
            reward -= 0.5

        # Penalize Spanish function word leakage when target is Nahuatl
        if tl == "nah":
            toks = [t.strip(".,;:!?\"'()") for t in pred.lower().split()]
            es_hits = sum(1 for t in toks if t in _ES_FUNC_WORDS)
            es_frac = es_hits / max(1, len(toks))
            if es_frac > 0.25:
                reward -= 0.7
            elif es_frac == 0.0:
                reward += 0.3
        else:
            reward += 0.3
        scores.append(float(reward))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Verifiable-Reward GRPO/GSPO RL for Nahuatl MT.")
    parser.add_argument("--sft-model", type=str, required=True)
    parser.add_argument("--rl-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--use-gspo", action="store_true", default=True)
    parser.add_argument("--skip-merge", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[stage3-rl] Loading Stage-2 model {args.sft_model} in bf16...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.sft_model,
        max_seq_length=1024,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing=False,
        random_state=3407,
        use_rslora=True,
    )
    for name, p in model.named_parameters():
        if "visual" in name and p.requires_grad:
            p.requires_grad = False

    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "left"
    if text_tok.pad_token_id is None:
        text_tok.pad_token_id = text_tok.eos_token_id

    ds = load_dataset("parquet", data_files=str(args.rl_parquet), split="train")
    print(f"[stage3-rl] Loaded {len(ds):,} verifiable RL prompts from {args.rl_parquet}", flush=True)

    # Pre-render exact Qwen3.5 non-thinking prompt string so generation matches eval 100%
    def _render(ex: dict[str, Any]) -> dict[str, Any]:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": ex["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return {"prompt": rendered}

    ds = ds.map(_render, num_proc=4)

    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "learning_rate": args.lr,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch_fused",
        "bf16": True,
        "logging_steps": 10,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": args.num_generations,
        "max_prompt_length": 384,
        "max_completion_length": args.max_completion_length,
        "max_steps": args.max_steps,
        "save_steps": 200,
        "save_total_limit": 2,
        "reward_weights": [0.45, 0.25, 0.15, 0.15],
        "beta": 0.02,
        "temperature": 0.8,
        "report_to": "none",
        "seed": 3407,
    }
    # Enable GSPO (sequence-level importance sampling) + Dr.GRPO if supported by installed TRL
    sig = inspect.signature(GRPOConfig.__init__).parameters
    if args.use_gspo and "importance_sampling_level" in sig:
        cfg_kwargs["importance_sampling_level"] = "sequence"
        print("[stage3-rl] GSPO sequence-level importance sampling ENABLED!", flush=True)
    if "loss_type" in sig:
        cfg_kwargs["loss_type"] = "dr_grpo"
        print("[stage3-rl] Dr.GRPO unbiased loss ENABLED!", flush=True)
    # Filter to valid kwargs for installed TRL version
    cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sig}

    training_args = GRPOConfig(**cfg_kwargs)
    trainer = GRPOTrainer(
        model=model,
        processing_class=text_tok,
        reward_funcs=[
            chrf_reward_fn,
            inali_chrf_reward_fn,
            anti_repetition_reward_fn,
            format_and_purity_reward_fn,
        ],
        args=training_args,
        train_dataset=ds,
    )

    print(f"[stage3-rl] Starting Stage-3 GRPO/GSPO RL ({args.max_steps} steps)...", flush=True)
    stats = trainer.train()
    print(f"[stage3-rl] Training complete: {stats}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    summary = {
        "stage": "stage3_rl_grpo_gspo",
        "sft_model": args.sft_model,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "lr": args.lr,
        "use_gspo": args.use_gspo,
        "global_step": int(stats.global_step),
        "train_loss": round(float(stats.training_loss), 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.output_dir / "stage3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not args.skip_merge:
        print(f"[stage3-rl] Merging Stage-3 RL adapter into bf16 at {args.merged_dir}...", flush=True)
        args.merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(args.merged_dir), tokenizer, save_method="merged_16bit")
        print(f"[stage3-rl] Final RL merged model saved to {args.merged_dir}", flush=True)


if __name__ == "__main__":
    main()
