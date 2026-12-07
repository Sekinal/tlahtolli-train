"""Apples-to-apples evaluator for Thermostatic/neuraltranslate-27b-mt-nah-es-v1.2 (Gemma 3 27B).

Uses the model's exact native training format (Gemma 3 chat template with raw Nahuatl text as
the user turn, no extra wrapper) on the identical zero-leakage AmericasNLP + Meta BOUQuET splits.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SALTILLO_GLYPHS_RE = re.compile(r"[Ꞌꞌʼʔ]")
_MACRON_TRANS = str.maketrans("āēīōĀĒĪŌ", "aeioAEIO")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōꞋꞌʼʔ']+")
_WS_RE = re.compile(r"\s+")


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


def clean_gen(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[0] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Thermostatic NeuralTranslate-27B.")
    parser.add_argument(
        "--model",
        type=str,
        default="Thermostatic/neuraltranslate-27b-mt-nah-es-v1.2",
    )
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[nt27b] Loading {args.model} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"[nt27b] Loaded in {time.time() - t0:.1f}s", flush=True)

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )

    # Evaluate exact matching splits:
    # - dev (n=150): all nah->es + es->nah splits
    # - test (n=300): all nah->es + es->nah splits
    plan: list[tuple[str, int]] = [
        ("americasnlp2021_dev_nah_to_es", 150),
        ("bouquet_dev_azz_to_es", 150),
        ("bouquet_dev_nhe_to_es", 150),
        ("bouquet_dev_nlv_to_es", 150),
        ("americasnlp2021_dev_es_to_nah", 150),
        ("bouquet_dev_es_to_azz", 150),
        ("bouquet_dev_es_to_nhe", 150),
        ("bouquet_dev_es_to_nlv", 150),
        ("bouquet_test_azz_to_es", 300),
        ("bouquet_test_nhe_to_es", 300),
        ("bouquet_test_nlv_to_es", 300),
    ]

    results: dict[str, Any] = {}
    for key, max_n in plan:
        rows = benchmarks.get(key, [])[:max_n]
        if not rows:
            continue
        is_to_nah = rows[0]["tgt_lang"] == "nah"
        prompts: list[str] = []
        for r in rows:
            # Native NeuralTranslate format: raw source text as user turn for nah->es;
            # simple Spanish prompt for es->nah
            user_txt = (
                f"Traduce del español al náhuatl:\n{r['src']}"
                if is_to_nah
                else r["src"]
            )
            msgs = [{"role": "user", "content": user_txt}]
            prompts.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            )

        preds: list[str] = []
        refs = [r["tgt"] for r in rows]
        for i in range(0, len(prompts), args.batch_size):
            enc = tokenizer(
                prompts[i : i + args.batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, 106]
                    if tokenizer.eos_token_id != 106
                    else tokenizer.eos_token_id,
                )
            dec = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
            preds.extend(clean_gen(d) for d in dec)

        chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        if is_to_nah:
            chrf_inali = sacrebleu.corpus_chrf(
                [to_inali_norm(p) for p in preds],
                [[to_inali_norm(r) for r in refs]],
                word_order=2,
            ).score
        else:
            chrf_inali = chrf

        results[key] = {
            "n": len(rows),
            "chrfpp": round(chrf, 2),
            "chrfpp_inali": round(chrf_inali, 2),
            "bleu": round(bleu, 2),
            "samples": [
                {"src": rows[j]["src"], "ref": refs[j], "pred": preds[j]}
                for j in range(min(5, len(rows)))
            ],
        }
        print(
            f"  {key:34s} | n={len(rows):3d} | chrF++={chrf:5.2f} | "
            f"INALI={chrf_inali:5.2f} | BLEU={bleu:5.2f}",
            flush=True,
        )

    dev_nah_es = [results[k]["chrfpp"] for k in results if "_dev_" in k and k.endswith("_to_es")]
    test_nah_es = [results[k]["chrfpp"] for k in results if "_test_" in k and k.endswith("_to_es")]
    summary = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 1),
        "mean_dev_nah_to_es": round(sum(dev_nah_es) / max(1, len(dev_nah_es)), 2),
        "mean_test_nah_to_es": round(sum(test_nah_es) / max(1, len(test_nah_es)), 2),
        "benchmarks": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[nt27b] DONE in {summary['elapsed_sec']}s | "
        f"dev NAH->ES={summary['mean_dev_nah_to_es']} | "
        f"test NAH->ES={summary['mean_test_nah_to_es']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
