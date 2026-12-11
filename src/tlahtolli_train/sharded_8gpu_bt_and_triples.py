"""8-GPU Sharded Ultra-Fast Zero-Synthetic-Nahuatl Data Flywheel Generator (vLLM + HF FLA).

Generates TWO 100%-authentic-Nahuatl-target datasets across all 8 RTX 5090 GPUs in ~4 minutes:
  1. `bt_es_en_to_real_nah.parquet`: Translates ALL ~45,000 real human monolingual living Nahuatl
     sentences (`backtrans_mono_source.parquet`) into BOTH Spanish (`es`) and English (`en`),
     strictly filtered for anti-copy / anti-loop / zero benchmark leakage, yielding ~85,000
     high-quality `ES/EN -> real human NAH` training pairs (0.0% synthetic Nahuatl!).
  2. `pivot_triples_50k.parquet`: Translates ALL ~50,000 Spanish texts in `pivot_es_source.parquet`
     into English (`en`), preserving authentic human `(es_text, en_text, nah_text, variant, source)`
     trilingual triples for both `EN <-> real NAH` SFT and Trilingual Triangular Soft-Min Self-Play!

Supports `--backend vllm` (blazing fast paged-attention continuous batching on RTX 5090) and
`--backend hf` (FLA-accelerated BF16 batched generation fallback).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import polars as pl

from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen35_4b_backtrans_sft import passes_bt_quality_filter


def _load_banned_keys(benchmarks_path: Path) -> set[str]:
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))
    return banned


def _render_no_think_prompt(tokenizer: Any, prompt: str) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return str(rendered)


def _generate_batch_vllm(
    llm: Any,
    prompts: list[str],
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> list[str]:
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=temperature,
        top_p=top_p if temperature > 0.0 else 1.0,
        max_tokens=max_tokens,
        seed=seed,
    )
    outputs = llm.generate(prompts, params, use_tqdm=True)
    return [clean_generation(o.outputs[0].text if o.outputs else "") for o in outputs]


def _generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_tokens: int,
    batch_size: int,
) -> list[str]:
    import torch

    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
    results: list[str] = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384,
        )
        input_ids = enc["input_ids"].to("cuda:0")
        attn_mask = enc["attention_mask"].to("cuda:0")
        in_len = int(input_ids.shape[1])
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        decoded = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        results.extend(clean_generation(d) for d in decoded)
        if ((start // batch_size) + 1) % 20 == 0 or start + batch_size >= len(prompts):
            rate = len(results) / max(1e-3, time.time() - t0)
            print(f"  [hf] {len(results):,}/{len(prompts):,} ({rate:.1f} sent/s)", flush=True)
    return results


def run_shard(args: argparse.Namespace) -> None:
    t0 = time.time()
    banned = _load_banned_keys(args.benchmarks)

    # 1. Load and deterministically filter mono NAH rows, then slice shard
    mono_df = pl.read_parquet(args.mono_parquet)
    mono_all: list[dict[str, str]] = []
    seen_nah: set[str] = set()
    for row in mono_df.iter_rows(named=True):
        nah = str(row["nah_text"] or "").strip()
        if len(nah) < 12 or len(nah) > 260:
            continue
        k = dedup_key(nah)
        if k in banned or k in seen_nah:
            continue
        seen_nah.add(k)
        mono_all.append(
            {
                "nah_text": nah,
                "variant": str(row.get("variant") or "unknown").strip().lower(),
                "source": str(row.get("source") or "mono_bt").strip(),
            }
        )
    mono_shard = [r for i, r in enumerate(mono_all) if i % args.num_shards == args.shard_idx]

    # 2. Load and deterministically filter pivot ES+NAH rows, then slice shard
    piv_df = pl.read_parquet(args.pivot_parquet)
    piv_all: list[dict[str, str]] = []
    seen_piv: set[str] = set()
    for row in piv_df.iter_rows(named=True):
        nah = str(row["nah_text"] or "").strip()
        es = str(row["es_text"] or "").strip()
        if len(nah) < 8 or len(nah) > 260 or len(es) < 8 or len(es) > 320:
            continue
        kn = dedup_key(nah)
        ke = dedup_key(es)
        if kn in banned or ke in banned or kn in seen_piv:
            continue
        seen_piv.add(kn)
        piv_all.append(
            {
                "nah_text": nah,
                "es_text": es,
                "variant": str(row.get("variant") or "unknown").strip().lower(),
                "source": str(row.get("source") or "pivot_es").strip(),
            }
        )
    piv_shard = [r for i, r in enumerate(piv_all) if i % args.num_shards == args.shard_idx]

    print(
        f"[shard {args.shard_idx}/{args.num_shards}] mono={len(mono_shard):,} "
        f"pivot={len(piv_shard):,} backend={args.backend}",
        flush=True,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    llm: Any = None
    hf_model: Any = None
    if args.backend == "vllm":
        from vllm import LLM

        llm = LLM(
            model=str(args.model),
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=args.gpu_mem_util,
            enable_prefix_caching=True,
            language_model_only=True,
        )
    else:
        from tlahtolli_train.qwen35_4b_gspo import _set_use_cache, load_qwen35_4b

        hf_model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=False)
        hf_model.eval()
        _set_use_cache(hf_model, True)
        tokenizer.padding_side = "left"

    def _gen(prompts: list[str], *, max_tokens: int, seed_offset: int) -> list[str]:
        if args.backend == "vllm":
            return _generate_batch_vllm(
                llm,
                prompts,
                max_tokens=max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + args.shard_idx * 100 + seed_offset,
            )
        return _generate_batch_hf(
            hf_model,
            tokenizer,
            prompts,
            max_tokens=max_tokens,
            batch_size=args.batch_size,
        )

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- TASK A: Back-translate mono NAH -> ES and EN ----
    bt_rows: list[dict[str, str]] = []
    for idx_lang, tgt_lang in enumerate(["es", "en"]):
        prompts = [
            _render_no_think_prompt(
                tokenizer,
                build_prompt(
                    {
                        "src": r["nah_text"],
                        "src_lang": "nah",
                        "tgt_lang": tgt_lang,
                        "variant": r["variant"],
                    }
                ),
            )
            for r in mono_shard
        ]
        preds = _gen(prompts, max_tokens=112, seed_offset=idx_lang)
        kept = 0
        for r, pred in zip(mono_shard, preds, strict=True):
            if not passes_bt_quality_filter(r["nah_text"], pred):
                continue
            if dedup_key(pred) in banned:
                continue
            kept += 1
            bt_rows.append(
                {
                    "src_text": pred,
                    "nah_text": r["nah_text"],
                    "src_lang": tgt_lang,
                    "variant": r["variant"],
                    "source": f"bt_{r['source']}",
                }
            )
        print(
            f"[shard {args.shard_idx}] BT nah->{tgt_lang}: kept={kept:,}/{len(mono_shard):,} "
            f"({100.0 * kept / max(1, len(mono_shard)):.1f}%) elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    bt_path = out_dir / f"bt_shard_{args.shard_idx:02d}.parquet"
    pl.DataFrame(bt_rows).write_parquet(bt_path)

    # ---- TASK B: Pivot ES -> EN to create authentic trilingual (ES, EN, real NAH) triples ----
    piv_prompts = [
        _render_no_think_prompt(
            tokenizer,
            f"Translate the following Spanish text accurately and naturally into English. "
            f"Output only the English translation.\n\n{r['es_text']}",
        )
        for r in piv_shard
    ]
    piv_en_preds = _gen(piv_prompts, max_tokens=128, seed_offset=10)
    triple_rows: list[dict[str, str]] = []
    for r, en_pred in zip(piv_shard, piv_en_preds, strict=True):
        if len(en_pred) < 6 or len(en_pred) > 360:
            continue
        if dedup_key(en_pred) in banned:
            continue
        # Reject Spanish copy-through (very short or identical to ES)
        if dedup_key(en_pred) == dedup_key(r["es_text"]):
            continue
        ratio = len(en_pred) / float(max(1, len(r["es_text"])))
        if ratio < 0.35 or ratio > 2.4:
            continue
        triple_rows.append(
            {
                "es_text": r["es_text"],
                "en_text": en_pred,
                "nah_text": r["nah_text"],
                "variant": r["variant"],
                "source": r["source"],
            }
        )
    piv_path = out_dir / f"triples_shard_{args.shard_idx:02d}.parquet"
    pl.DataFrame(triple_rows).write_parquet(piv_path)
    print(
        f"[shard {args.shard_idx}] DONE! bt={len(bt_rows):,} triples={len(triple_rows):,} "
        f"total_s={time.time() - t0:.1f}s",
        flush=True,
    )


def run_merge(args: argparse.Namespace) -> None:
    out_dir: Path = args.output_dir
    bt_files = sorted(out_dir.glob("bt_shard_*.parquet"))
    tr_files = sorted(out_dir.glob("triples_shard_*.parquet"))
    if not bt_files:
        raise FileNotFoundError(f"No bt_shard_*.parquet in {out_dir}")
    bt_df = pl.concat([pl.read_parquet(p) for p in bt_files], how="vertical")
    bt_out = out_dir / "bt_es_en_to_real_nah.parquet"
    bt_df.write_parquet(bt_out)
    print(f"[merge] Wrote {bt_out} ({len(bt_df):,} rows)", flush=True)

    if tr_files:
        tr_df = pl.concat([pl.read_parquet(p) for p in tr_files], how="vertical")
        tr_out = out_dir / "pivot_triples_50k.parquet"
        tr_df.write_parquet(tr_out)
        print(f"[merge] Wrote {tr_out} ({len(tr_df):,} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="8-GPU Sharded BT + Trilingual Triples Generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sh = sub.add_parser("shard")
    p_sh.add_argument("--model", required=True)
    p_sh.add_argument("--mono-parquet", type=Path, required=True)
    p_sh.add_argument("--pivot-parquet", type=Path, required=True)
    p_sh.add_argument("--benchmarks", type=Path, required=True)
    p_sh.add_argument("--output-dir", type=Path, required=True)
    p_sh.add_argument("--shard-idx", type=int, required=True)
    p_sh.add_argument("--num-shards", type=int, default=8)
    p_sh.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p_sh.add_argument("--batch-size", type=int, default=192)
    p_sh.add_argument("--gpu-mem-util", type=float, default=0.88)
    p_sh.add_argument("--temperature", type=float, default=0.0)
    p_sh.add_argument("--top-p", type=float, default=0.95)
    p_sh.add_argument("--seed", type=int, default=42)

    p_m = sub.add_parser("merge")
    p_m.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "shard":
        run_shard(args)
    else:
        run_merge(args)


if __name__ == "__main__":
    main()
