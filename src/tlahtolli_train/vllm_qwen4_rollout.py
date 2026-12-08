"""High-throughput vLLM 0.35.0 (`Qwen4ExpForCausalLM`) worker for eval, R1 rollouts & back-trans.

Runs inside `/root/vllm-venv/bin/python` (Blackwell cu130 + FlashInfer + Prefix Caching + LoRA)
with zero dependency conflict against the PyTorch 2.15+cu132 GSPO training environment.

Subcommands:
  - `eval`: Full qualitative traces + zero-leakage `dev` (2,100) + `test` (3,600) in <60s!
  - `rollout`: Super-batch parallel rollouts (`N × G=8`, `off` or `low` `<think>` reasoning).
  - `backtrans`: Zero-synthetic-Nahuatl back-translation of 45k real human living Nahuatl sentences
    into Spanish & English in ~4 minutes on 1× B300.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.release_qwen4_preview import QUALITATIVE_PROMPTS


def _encode_prompts(
    tokenizer: Any,
    user_texts: list[str],
    *,
    reasoning_effort: str = "off",
) -> list[list[int]]:
    out: list[list[int]] = []
    for text in user_texts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tools=None,
            add_generation_prompt=True,
            tokenize=True,
            reasoning_effort=reasoning_effort,
            preserve_thinking=False,
        )
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        out.append([int(x) for x in ids])
    return out


def _build_vllm_engine(
    model_path: str,
    *,
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.88,
    enable_lora: bool = False,
    max_lora_rank: int = 64,
    arch_override: str = "Qwen4ExpForCausalLM",
) -> tuple[Any, Any, list[int]]:
    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})

    kwargs: dict[str, Any] = {
        "model": model_path,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enable_prefix_caching": True,
        "enable_lora": enable_lora,
    }
    if enable_lora:
        kwargs["max_lora_rank"] = max_lora_rank
        kwargs["max_loras"] = 2
    if arch_override:
        kwargs["hf_overrides"] = {"architectures": [arch_override]}

    llm = LLM(**kwargs)
    return llm, tokenizer, eos_ids


def _vllm_generate_ids(
    llm: Any,
    prompt_id_lists: list[list[int]],
    *,
    eos_ids: list[int],
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    n: int = 1,
    lora_dir: Path | None = None,
) -> list[Any]:
    from vllm import SamplingParams

    sp = SamplingParams(
        n=n,
        temperature=temperature,
        top_p=top_p if temperature > 0.0 else 1.0,
        max_tokens=max_tokens,
        stop_token_ids=eos_ids,
    )
    inputs: list[Any] = [{"prompt_token_ids": ids} for ids in prompt_id_lists]
    gen_kwargs: dict[str, Any] = {}
    if lora_dir is not None:
        from vllm.lora.request import LoRARequest

        gen_kwargs["lora_request"] = LoRARequest("tlahtolli_rl", 1, str(lora_dir))
    return list(llm.generate(inputs, sp, **gen_kwargs))


def _run_eval_with_engine(
    llm: Any,
    tokenizer: Any,
    eos_ids: list[int],
    args: argparse.Namespace,
) -> None:
    import sacrebleu

    # 1. Qualitative traces
    if getattr(args, "traces_out", None) is not None:
        q_texts = [item["prompt"] for item in QUALITATIVE_PROMPTS]
        q_ids = _encode_prompts(tokenizer, q_texts, reasoning_effort=args.reasoning_effort)
        q_outs = _vllm_generate_ids(
            llm,
            q_ids,
            eos_ids=eos_ids,
            max_tokens=args.eval_max_new_tokens
            if hasattr(args, "eval_max_new_tokens")
            else args.max_new_tokens,
            temperature=0.0,
            lora_dir=args.lora_dir,
        )
        traces: list[dict[str, str]] = []
        for item, req_out in zip(QUALITATIVE_PROMPTS, q_outs, strict=True):
            raw = str(req_out.outputs[0].text)
            pred = clean_generation(raw)
            traces.append(
                {
                    "id": item["id"],
                    "label": item["label"],
                    "prompt": item["prompt"],
                    "human_ref": item["human_ref"],
                    "prediction": pred,
                    "raw_prediction": raw.strip(),
                }
            )
            print(f"  [TRACE {item['id']}] {pred}", flush=True)
        args.traces_out.parent.mkdir(parents=True, exist_ok=True)
        args.traces_out.write_text(
            json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 2. Benchmarks (`dev` and/or `test`)
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    eval_max_toks = (
        args.eval_max_new_tokens if hasattr(args, "eval_max_new_tokens") else args.max_new_tokens
    )
    runs: list[tuple[str, list[str], int, Path | None]] = [
        ("dev", [k for k in sorted(benchmarks) if "_dev_" in k], args.dev_samples, args.dev_out),
        (
            "test",
            [k for k in sorted(benchmarks) if "_test_" in k],
            getattr(args, "test_samples", 300),
            getattr(args, "test_out", None),
        ),
    ]
    for split_name, keys, max_samples, out_path in runs:
        if out_path is None or not keys:
            continue
        st0 = time.time()
        all_rows: list[tuple[str, dict[str, str]]] = []
        for k in keys:
            rows = benchmarks[k][:max_samples] if max_samples > 0 else benchmarks[k]
            all_rows.extend((k, r) for r in rows)
        prompt_texts = [build_prompt(r) for _, r in all_rows]
        prompt_ids = _encode_prompts(
            tokenizer, prompt_texts, reasoning_effort=args.reasoning_effort
        )
        outs = _vllm_generate_ids(
            llm,
            prompt_ids,
            eos_ids=eos_ids,
            max_tokens=eval_max_toks,
            temperature=0.0,
            lora_dir=args.lora_dir,
        )

        # Bucket predictions back by split key and score with exact sacrebleu metrics
        by_key_preds: dict[str, list[str]] = {k: [] for k in keys}
        by_key_refs: dict[str, list[str]] = {k: [] for k in keys}
        by_key_meta: dict[str, dict[str, str]] = {}
        for (k, r), req_out in zip(all_rows, outs, strict=True):
            by_key_preds[k].append(clean_generation(str(req_out.outputs[0].text)))
            by_key_refs[k].append(r["tgt"])
            if k not in by_key_meta:
                by_key_meta[k] = r

        results: dict[str, Any] = {}
        for k in keys:
            preds = by_key_preds[k]
            refs = by_key_refs[k]
            chrf_wo0 = sacrebleu.corpus_chrf(preds, [refs], word_order=0).score
            chrf_raw = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
            bleu_raw = sacrebleu.corpus_bleu(preds, [refs]).score
            is_to_nah = by_key_meta[k]["tgt_lang"] == "nah"
            if is_to_nah:
                p_n = [to_inali_norm(p) for p in preds]
                r_n = [to_inali_norm(r) for r in refs]
                chrf_inali = sacrebleu.corpus_chrf(p_n, [r_n], word_order=2).score
                chrf_wo0_inali = sacrebleu.corpus_chrf(p_n, [r_n], word_order=0).score
            else:
                chrf_inali = chrf_raw
                chrf_wo0_inali = chrf_wo0
            results[k] = {
                "n": len(preds),
                "src_lang": by_key_meta[k]["src_lang"],
                "tgt_lang": by_key_meta[k]["tgt_lang"],
                "variant": by_key_meta[k].get("variant", "unknown"),
                "chrf_wo0": round(float(chrf_wo0), 2),
                "chrf_wo0_inali": round(float(chrf_wo0_inali), 2),
                "chrfpp": round(float(chrf_raw), 2),
                "chrfpp_inali": round(float(chrf_inali), 2),
                "bleu": round(float(bleu_raw), 2),
                "samples": [
                    {"src": benchmarks[k][j]["src"], "ref": refs[j], "pred": preds[j]}
                    for j in range(min(5, len(preds)))
                ],
            }
            print(
                f"  {k:36s} | n={len(preds):4d} | ChrF={chrf_wo0:5.2f} "
                f"| chrF++={chrf_raw:5.2f} | INALI={chrf_inali:5.2f} | BLEU={bleu_raw:5.2f}",
                flush=True,
            )

        to_nah = [v for v in results.values() if v["tgt_lang"] == "nah"]
        from_nah = [v for v in results.values() if v["tgt_lang"] != "nah"]
        summary = {
            "model": args.model,
            "lora_dir": str(args.lora_dir) if args.lora_dir else None,
            "reasoning_effort": args.reasoning_effort,
            "split": split_name,
            "max_samples": max_samples,
            "elapsed_sec": round(time.time() - st0, 1),
            "mean_chrfpp_all": round(
                sum(v["chrfpp"] for v in results.values()) / max(1, len(results)), 2
            ),
            "mean_chrfpp_to_nah": round(
                sum(v["chrfpp"] for v in to_nah) / max(1, len(to_nah)), 2
            ),
            "mean_chrfpp_to_nah_inali": round(
                sum(v["chrfpp_inali"] for v in to_nah) / max(1, len(to_nah)), 2
            ),
            "mean_chrfpp_from_nah": round(
                sum(v["chrfpp"] for v in from_nah) / max(1, len(from_nah)), 2
            ),
            "benchmarks": results,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[vllm-eval] {split_name.upper()} DONE in {summary['elapsed_sec']}s | "
            f"ALL={summary['mean_chrfpp_all']} | ->NAH={summary['mean_chrfpp_to_nah']} "
            f"(INALI={summary['mean_chrfpp_to_nah_inali']}) | "
            f"NAH->={summary['mean_chrfpp_from_nah']}",
            flush=True,
        )


def cmd_eval(args: argparse.Namespace) -> None:
    t0 = time.time()
    llm, tokenizer, eos_ids = _build_vllm_engine(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=args.lora_dir is not None,
        arch_override=args.arch_override,
    )
    print(f"[vllm-eval] Engine ready in {time.time() - t0:.1f}s (eos={eos_ids})", flush=True)
    _run_eval_with_engine(llm, tokenizer, eos_ids, args)


def _run_rollout_with_engine(
    llm: Any,
    tokenizer: Any,
    eos_ids: list[int],
    args: argparse.Namespace,
) -> None:
    rt0 = time.time()
    prompts_raw: list[dict[str, Any]] = [
        json.loads(line)
        for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompt_texts = [str(p["prompt_text"]) for p in prompts_raw]
    prompt_ids = _encode_prompts(tokenizer, prompt_texts, reasoning_effort=args.reasoning_effort)
    outs = _vllm_generate_ids(
        llm,
        prompt_ids,
        eos_ids=eos_ids,
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=args.group_size,
        lora_dir=args.lora_dir,
    )
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_seqs = 0
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for meta, pids, req_out in zip(prompts_raw, prompt_ids, outs, strict=True):
            for cand in req_out.outputs:
                fh.write(
                    json.dumps(
                        {
                            **meta,
                            "prompt_ids": pids,
                            "comp_ids": [int(x) for x in cand.token_ids],
                            "raw_text": str(cand.text),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_seqs += 1
    dt = max(1e-6, time.time() - rt0)
    print(
        f"[vllm-rollout] Generated {n_seqs:,} rollouts ({len(prompts_raw):,} prompts × "
        f"{args.group_size}) in {dt:.1f}s ({n_seqs / dt:.1f} seqs/s) -> {args.out_jsonl}",
        flush=True,
    )


def cmd_rollout(args: argparse.Namespace) -> None:
    t0 = time.time()
    llm, tokenizer, eos_ids = _build_vllm_engine(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=args.lora_dir is not None,
        arch_override=args.arch_override,
    )
    print(f"[vllm-rollout] Engine ready in {time.time() - t0:.1f}s (eos={eos_ids})", flush=True)
    _run_rollout_with_engine(llm, tokenizer, eos_ids, args)


def cmd_rollout_and_eval(args: argparse.Namespace) -> None:
    """Single-load vLLM worker: evaluate full dev + traces AND generate super-batch rollouts."""
    t0 = time.time()
    llm, tokenizer, eos_ids = _build_vllm_engine(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=args.lora_dir is not None,
        arch_override=args.arch_override,
    )
    print(f"[vllm-combo] Engine ready in {time.time() - t0:.1f}s (eos={eos_ids})", flush=True)
    if args.dev_out is not None or args.traces_out is not None:
        _run_eval_with_engine(llm, tokenizer, eos_ids, args)
    _run_rollout_with_engine(llm, tokenizer, eos_ids, args)


def cmd_backtrans(args: argparse.Namespace) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    tbl = pq.read_table(args.mono_parquet)
    rows = tbl.to_pylist()
    if args.max_rows > 0:
        rows = rows[: args.max_rows]
    llm, tokenizer, eos_ids = _build_vllm_engine(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=args.lora_dir is not None,
        arch_override=args.arch_override,
    )

    out_records: list[dict[str, Any]] = []
    for tgt_lang in ("es", "en"):
        p_texts = [
            build_prompt(
                {
                    "src": str(r.get("text", r.get("src", ""))).strip(),
                    "src_lang": "nah",
                    "tgt_lang": tgt_lang,
                    "variant": str(r.get("variant", "unknown")),
                }
            )
            for r in rows
        ]
        p_ids = _encode_prompts(tokenizer, p_texts, reasoning_effort="off")
        outs = _vllm_generate_ids(
            llm,
            p_ids,
            eos_ids=eos_ids,
            max_tokens=args.max_new_tokens,
            temperature=0.0,
            lora_dir=args.lora_dir,
        )
        for r, req_out in zip(rows, outs, strict=True):
            nah_txt = str(r.get("text", r.get("src", ""))).strip()
            trans = clean_generation(str(req_out.outputs[0].text))
            variant = str(r.get("variant", "unknown"))
            if not nah_txt or not trans or len(trans.split()) < 3:
                continue
            # Back-translation pair: translated ES/EN -> 100% REAL HUMAN NAHUATL (zero synth NAH!)
            user_prompt = build_prompt(
                {
                    "src": trans,
                    "src_lang": tgt_lang,
                    "tgt_lang": "nah",
                    "variant": variant,
                }
            )
            out_records.append(
                {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": nah_txt},
                    ],
                    "task": f"mt_backtrans_{tgt_lang}_to_nah",
                    "variant": variant,
                    "source": str(r.get("source", "backtrans_mono")),
                    "words": len(nah_txt.split()) + len(trans.split()),
                }
            )
        print(
            f"[vllm-backtrans] Finished NAH->{tgt_lang.upper()} ({len(rows):,} rows) "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_records), args.out_parquet)
    print(
        f"[vllm-backtrans] Wrote {len(out_records):,} zero-synthetic-Nahuatl pairs -> "
        f"{args.out_parquet} in {(time.time() - t0) / 60.0:.2f} min.",
        flush=True,
    )


def cmd_ceiling(args: argparse.Namespace) -> None:
    """Measure Greedy pass@1 vs. Unsupervised MBR@N vs. Oracle pass@N ceiling on dev."""
    import sacrebleu

    t0 = time.time()
    llm, tokenizer, eos_ids = _build_vllm_engine(
        args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=args.lora_dir is not None,
        arch_override=args.arch_override,
    )
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    all_rows: list[tuple[str, dict[str, str]]] = []
    for k in keys:
        rows = benchmarks[k][: args.dev_samples] if args.dev_samples > 0 else benchmarks[k]
        all_rows.extend((k, r) for r in rows)

    prompt_ids = _encode_prompts(
        tokenizer,
        [build_prompt(r) for _, r in all_rows],
        reasoning_effort=args.reasoning_effort,
    )
    # 1. Greedy pass@1
    g_outs = _vllm_generate_ids(
        llm,
        prompt_ids,
        eos_ids=eos_ids,
        max_tokens=args.max_new_tokens,
        temperature=0.0,
        n=1,
        lora_dir=args.lora_dir,
    )
    # 2. Sampled N candidates for MBR@N and Oracle pass@N
    s_outs = _vllm_generate_ids(
        llm,
        prompt_ids,
        eos_ids=eos_ids,
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=args.num_samples,
        lora_dir=args.lora_dir,
    )

    by_k: dict[str, dict[str, list[str]]] = {
        k: {"refs": [], "greedy": [], "mbr": [], "oracle": [], "oracle_inali": []}
        for k in keys
    }
    meta_by_k: dict[str, dict[str, str]] = {}

    for (k, r), go, so in zip(all_rows, g_outs, s_outs, strict=True):
        if k not in meta_by_k:
            meta_by_k[k] = r
        ref = r["tgt"]
        g_pred = clean_generation(str(go.outputs[0].text))
        cands = [clean_generation(str(o.text)) for o in so.outputs]
        # Include greedy in the candidate pool for both MBR and Oracle
        pool = [g_pred, *[c for c in cands if c]]
        uniq_pool = list(dict.fromkeys(pool)) or [""]

        # Unsupervised MBR: pick candidate maximizing mean pairwise sentence chrF++
        best_mbr = uniq_pool[0]
        if len(uniq_pool) > 1:
            best_mbr_sc = -1.0
            for cand in uniq_pool:
                tot = sum(
                    float(sacrebleu.sentence_chrf(cand, [other], word_order=2).score)
                    for other in pool
                )
                if tot > best_mbr_sc:
                    best_mbr_sc = tot
                    best_mbr = cand

        # Oracle pass@N (raw chrF++ and INALI chrF++)
        best_or = max(
            uniq_pool,
            key=lambda c: float(sacrebleu.sentence_chrf(c, [ref], word_order=2).score),
        )
        if r["tgt_lang"] == "nah":
            ref_in = to_inali_norm(ref)
            best_or_in = max(
                uniq_pool,
                key=lambda c: float(
                    sacrebleu.sentence_chrf(to_inali_norm(c), [ref_in], word_order=2).score
                ),
            )
        else:
            best_or_in = best_or

        by_k[k]["refs"].append(ref)
        by_k[k]["greedy"].append(g_pred)
        by_k[k]["mbr"].append(best_mbr)
        by_k[k]["oracle"].append(best_or)
        by_k[k]["oracle_inali"].append(best_or_in)

    report: dict[str, Any] = {"num_samples": args.num_samples, "splits": {}}
    g_all: list[float] = []
    m_all: list[float] = []
    o_all: list[float] = []
    oi_to_nah: list[float] = []
    g_to_nah: list[float] = []
    m_to_nah: list[float] = []
    o_to_nah: list[float] = []
    g_from_nah: list[float] = []
    m_from_nah: list[float] = []
    o_from_nah: list[float] = []

    for k in keys:
        refs = by_k[k]["refs"]
        g_sc = float(sacrebleu.corpus_chrf(by_k[k]["greedy"], [refs], word_order=2).score)
        m_sc = float(sacrebleu.corpus_chrf(by_k[k]["mbr"], [refs], word_order=2).score)
        o_sc = float(sacrebleu.corpus_chrf(by_k[k]["oracle"], [refs], word_order=2).score)
        is_to_nah = meta_by_k[k]["tgt_lang"] == "nah"
        if is_to_nah:
            rn = [to_inali_norm(x) for x in refs]
            oi_sc = float(
                sacrebleu.corpus_chrf(
                    [to_inali_norm(x) for x in by_k[k]["oracle_inali"]], [rn], word_order=2
                ).score
            )
            g_to_nah.append(g_sc)
            m_to_nah.append(m_sc)
            o_to_nah.append(o_sc)
            oi_to_nah.append(oi_sc)
        else:
            oi_sc = o_sc
            g_from_nah.append(g_sc)
            m_from_nah.append(m_sc)
            o_from_nah.append(o_sc)
        g_all.append(g_sc)
        m_all.append(m_sc)
        o_all.append(o_sc)
        report["splits"][k] = {
            "greedy_pass1": round(g_sc, 2),
            "mbr": round(m_sc, 2),
            "oracle_passN": round(o_sc, 2),
            "oracle_passN_inali": round(oi_sc, 2),
        }
        print(
            f"  {k:34s} | pass@1={g_sc:5.2f} | MBR@{args.num_samples}={m_sc:5.2f} "
            f"| Oracle@{args.num_samples}={o_sc:5.2f} (INALI={oi_sc:5.2f})",
            flush=True,
        )

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 2)

    report["summary"] = {
        "all_pass1": _avg(g_all),
        "all_mbr": _avg(m_all),
        "all_oracle": _avg(o_all),
        "to_nah_pass1": _avg(g_to_nah),
        "to_nah_mbr": _avg(m_to_nah),
        "to_nah_oracle": _avg(o_to_nah),
        "to_nah_oracle_inali": _avg(oi_to_nah),
        "from_nah_pass1": _avg(g_from_nah),
        "from_nah_mbr": _avg(m_from_nah),
        "from_nah_oracle": _avg(o_from_nah),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[vllm-ceiling] SUMMARY: {report['summary']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="High-throughput vLLM 0.35 Qwen4 worker.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", type=str, required=True)
        p.add_argument("--lora-dir", type=Path, default=None)
        p.add_argument("--arch-override", type=str, default="Qwen4ExpForCausalLM")
        p.add_argument("--max-model-len", type=int, default=2048)
        p.add_argument("--gpu-memory-utilization", type=float, default=0.88)

    p_eval = sub.add_parser("eval")
    _add_common(p_eval)
    p_eval.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    p_eval.add_argument("--traces-out", type=Path, default=None)
    p_eval.add_argument("--dev-out", type=Path, default=None)
    p_eval.add_argument("--test-out", type=Path, default=None)
    p_eval.add_argument("--dev-samples", type=int, default=150)
    p_eval.add_argument("--test-samples", type=int, default=300)
    p_eval.add_argument("--max-new-tokens", type=int, default=160)
    p_eval.add_argument("--reasoning-effort", choices=["off", "low"], default="off")

    p_roll = sub.add_parser("rollout")
    _add_common(p_roll)
    p_roll.add_argument("--prompts-jsonl", type=Path, required=True)
    p_roll.add_argument("--out-jsonl", type=Path, required=True)
    p_roll.add_argument("--group-size", type=int, default=8)
    p_roll.add_argument("--max-new-tokens", type=int, default=96)
    p_roll.add_argument("--temperature", type=float, default=0.85)
    p_roll.add_argument("--top-p", type=float, default=0.95)
    p_roll.add_argument("--reasoning-effort", choices=["off", "low"], default="off")

    p_bt = sub.add_parser("backtrans")
    _add_common(p_bt)
    p_bt.add_argument("--mono-parquet", type=Path, required=True)
    p_bt.add_argument("--out-parquet", type=Path, required=True)
    p_bt.add_argument("--max-rows", type=int, default=0)
    p_bt.add_argument("--max-new-tokens", type=int, default=160)

    p_ceil = sub.add_parser("ceiling")
    _add_common(p_ceil)
    p_ceil.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    p_ceil.add_argument("--out-json", type=Path, required=True)
    p_ceil.add_argument("--dev-samples", type=int, default=150)
    p_ceil.add_argument("--num-samples", type=int, default=16)
    p_ceil.add_argument("--temperature", type=float, default=0.8)
    p_ceil.add_argument("--top-p", type=float, default=0.95)
    p_ceil.add_argument("--max-new-tokens", type=int, default=160)
    p_ceil.add_argument("--reasoning-effort", choices=["off", "low"], default="off")

    p_combo = sub.add_parser("rollout-and-eval")
    _add_common(p_combo)
    p_combo.add_argument("--prompts-jsonl", type=Path, required=True)
    p_combo.add_argument("--out-jsonl", type=Path, required=True)
    p_combo.add_argument("--group-size", type=int, default=16)
    p_combo.add_argument("--max-new-tokens", type=int, default=96)
    p_combo.add_argument("--eval-max-new-tokens", type=int, default=160)
    p_combo.add_argument("--temperature", type=float, default=0.85)
    p_combo.add_argument("--top-p", type=float, default=0.95)
    p_combo.add_argument("--reasoning-effort", choices=["off", "low"], default="off")
    p_combo.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    p_combo.add_argument("--traces-out", type=Path, default=None)
    p_combo.add_argument("--dev-out", type=Path, default=None)
    p_combo.add_argument("--dev-samples", type=int, default=150)

    args = parser.parse_args()
    if args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "rollout":
        cmd_rollout(args)
    elif args.cmd == "rollout-and-eval":
        cmd_rollout_and_eval(args)
    elif args.cmd == "backtrans":
        cmd_backtrans(args)
    elif args.cmd == "ceiling":
        cmd_ceiling(args)


if __name__ == "__main__":
    main()
