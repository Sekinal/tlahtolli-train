"""Batched zero-leakage chrF++ evaluator for Qwen3.5-4B on AmericasNLP 2021 + Meta BOUQuET.

Reports both raw chrF++ and INALI orthography-normalized chrF++ across every benchmark split.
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
from unsloth import FastLanguageModel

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

_SALTILLO_GLYPHS_RE = re.compile(r"[Ꞌꞌʼʔ]")
_MACRON_TRANS = str.maketrans("āēīōĀĒĪŌ", "aeioAEIO")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀāĒēĪīŌōꞋꞌʼʔ']+")
_WS_RE = re.compile(r"\s+")


def to_inali_norm(text: str) -> str:
    """Lightweight standalone INALI normalizer matching tlahtolli.orthography.to_inali."""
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
    # Keep first non-empty line if the model appended extra commentary
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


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
    FastLanguageModel.for_inference(model)
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    orig_padding_side = text_tok.padding_side
    text_tok.padding_side = "left"
    if text_tok.pad_token_id is None:
        text_tok.pad_token_id = text_tok.eos_token_id

    results: dict[str, Any] = {}
    t0 = time.time()

    for key in bench_keys:
        rows = benchmarks.get(key, [])
        if not rows:
            continue
        if max_samples > 0:
            rows = rows[:max_samples]

        prompts: list[str] = []
        for r in rows:
            msgs = [{"role": "user", "content": build_prompt(r)}]
            txt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(txt)

        preds: list[str] = []
        refs = [r["tgt"] for r in rows]

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            enc = text_tok(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=text_tok.pad_token_id,
                    eos_token_id=text_tok.eos_token_id,
                )
            gen_ids = out[:, in_len:]
            decoded = text_tok.batch_decode(gen_ids, skip_special_tokens=True)
            preds.extend(clean_generation(d) for d in decoded)

        chrf_raw = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
        bleu_raw = sacrebleu.corpus_bleu(preds, [refs]).score

        # Also report orthography-normalized chrF++ when target is Nahuatl
        is_to_nah = rows[0]["tgt_lang"] == "nah"
        if is_to_nah:
            preds_norm = [to_inali_norm(p) for p in preds]
            refs_norm = [to_inali_norm(r) for r in refs]
            chrf_inali = sacrebleu.corpus_chrf(preds_norm, [refs_norm], word_order=2).score
        else:
            chrf_inali = chrf_raw

        results[key] = {
            "n": len(rows),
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
            f"chrF++={chrf_raw:5.2f} | INALI-chrF++={chrf_inali:5.2f} | BLEU={bleu_raw:5.2f}",
            flush=True,
        )

    text_tok.padding_side = orig_padding_side
    elapsed = time.time() - t0

    # Compute clean aggregate means
    to_nah_keys = [k for k in results if k.endswith(("_to_nah", "_to_nhe", "_to_azz", "_to_nlv"))]
    from_nah_keys = [k for k in results if k.endswith(("_to_es", "_to_en"))]
    summary = {
        "elapsed_sec": round(elapsed, 1),
        "mean_chrfpp_all": round(sum(results[k]["chrfpp"] for k in results) / max(1, len(results)), 2),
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
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-4B on Tlahtolli zero-leakage holdouts.")
    parser.add_argument("--model", type=str, required=True, help="HF repo or local checkpoint path")
    parser.add_argument("--benchmarks", type=Path, default=Path("/content/data/eval_benchmarks.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--max-samples", type=int, default=200, help="0 = full benchmark")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    print(f"[eval] Loading model: {args.model}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=2048,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    benchmarks = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    if args.split == "dev":
        keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    elif args.split == "test":
        keys = [k for k in sorted(benchmarks) if "_test_" in k]
    else:
        keys = sorted(benchmarks)

    print(f"[eval] Running {len(keys)} benchmarks (split={args.split}, max_samples={args.max_samples})...", flush=True)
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
