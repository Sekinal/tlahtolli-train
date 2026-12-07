"""Lossless ES -> EN pivot generator for human-Nahuatl parallel pairs.

NEVER synthesizes or modifies Nahuatl. Translates ONLY the Spanish side of clean living-variant
human `es <-> nah` pairs into English using base Qwen3.5-4B (`es -> en`), producing clean
bidirectional `en <-> nah` SFT turns to fix the `EN <-> NAH` data-starvation gap.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch
from unsloth import FastLanguageModel

from tlahtolli_train.mix import VARIANT_NAMES_EN, word_count


def clean_en(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[0] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate ES side -> EN for human-NAH pairs.")
    parser.add_argument("--model", type=str, default="unsloth/Qwen3.5-4B")
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=20_000)
    parser.add_argument("--tag-dropout", type=float, default=0.30)
    args = parser.parse_args()

    t0 = time.time()
    df = pl.read_parquet(args.input_parquet)
    if args.max_rows > 0:
        df = df.head(args.max_rows)
    rows = df.to_dicts()
    print(
        f"[pivot] Loaded {len(rows):,} clean human-NAH es<->nah pairs from {args.input_parquet}",
        flush=True,
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=1024,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "left"
    if text_tok.pad_token_id is None:
        text_tok.pad_token_id = text_tok.eos_token_id

    prompts: list[str] = []
    for r in rows:
        msgs = [
            {
                "role": "user",
                "content": (
                    "Translate the following Spanish sentence into natural English. "
                    f"Output only the translation.\n{r['es_text']}"
                ),
            }
        ]
        prompts.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )

    en_texts: list[str] = []
    for i in range(0, len(prompts), args.batch_size):
        batch = prompts[i : i + args.batch_size]
        enc = text_tok(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=text_tok.pad_token_id,
                eos_token_id=text_tok.eos_token_id,
            )
        dec = text_tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        en_texts.extend(clean_en(d) for d in dec)
        if (i // args.batch_size) % 25 == 0:
            done = min(len(prompts), i + args.batch_size)
            print(
                f"[pivot] {done:,}/{len(prompts):,} translated ({time.time() - t0:.1f}s)",
                flush=True,
            )

    rng = random.Random(3407)
    sft_rows: list[dict[str, Any]] = []
    kept = 0
    for r, en in zip(rows, en_texts, strict=True):
        es_w = word_count(str(r["es_text"]))
        en_w = word_count(en)
        if en_w < 3 or es_w == 0:
            continue
        ratio = en_w / es_w
        if ratio < 0.4 or ratio > 2.2:
            continue
        kept += 1
        nah = str(r["nah_text"])
        v = str(r["variant"])
        orth = str(r["orthography"])

        # Bidirectional en -> nah and nah -> en turns
        for direction in ("to_nah", "from_nah"):
            use_tags = rng.random() >= args.tag_dropout
            if direction == "to_nah":
                spec = ""
                if use_tags:
                    parts: list[str] = []
                    if v in VARIANT_NAMES_EN:
                        parts.append(f"{VARIANT_NAMES_EN[v]} ({v})")
                    if orth not in ("unknown", "mixed", ""):
                        parts.append(f"{orth} orthography")
                    if parts:
                        spec = f" ({', '.join(parts)})"
                user = rng.choice(
                    [
                        f"Translate from English to Nahuatl{spec}:\n{en}",
                        (
                            f"Translate the following English text into Nahuatl{spec}. "
                            f"Output only the translation.\n{en}"
                        ),
                    ]
                )
                assistant = nah
            else:
                src_spec = (
                    f" ({VARIANT_NAMES_EN[v]})" if (use_tags and v in VARIANT_NAMES_EN) else ""
                )
                user = rng.choice(
                    [
                        f"Translate from Nahuatl{src_spec} to English:\n{nah}",
                        (
                            f"Translate the following Nahuatl{src_spec} text into English. "
                            f"Output only the translation.\n{nah}"
                        ),
                    ]
                )
                assistant = en
            sft_rows.append(
                {
                    "messages": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                    "task": f"mt_pivot_en_{direction}",
                    "variant": v,
                    "words": word_count(user) + word_count(assistant),
                }
            )

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(sft_rows).write_parquet(args.output_parquet)
    print(
        f"[pivot] DONE in {time.time() - t0:.1f}s | kept={kept:,}/{len(rows):,} pairs -> "
        f"{len(sft_rows):,} bidirectional EN<->NAH SFT turns at {args.output_parquet}",
        flush=True,
    )


if __name__ == "__main__":
    main()
