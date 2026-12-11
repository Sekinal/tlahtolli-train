"""Fast FLA-accelerated `Greedy` + `MBR@16` + `Oracle@16` ceiling evaluator for `Qwen3.5-4B`.

Measures three exact quantities on the zero-leakage `dev` (14 splits / 2,100 sents) or untouched
`Meta BOUQuET test` (12 splits / 3,600 sents) benchmarks:
  1. `pass@1` (greedy decoding): standard single-shot translation quality.
  2. `MBR@K` (Minimum Bayes Risk consensus over `K` sampled candidates): deployable test-time
     compute score using exact pairwise sentence `chrF++` utility (zero access to references!).
  3. `Oracle@K` (best-of-K against ground-truth reference): exact capability ceiling of the
     weights, plus mean candidate uniqueness ratio (tracks exploration vs entropy collapse!).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import patch_qwen35_frontier_kernels
from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import to_inali_norm


def _select_mbr_candidate(cands: list[str]) -> str:
    """Pick the candidate with highest average pairwise sentence chrF++ against the pool."""
    import sacrebleu

    uniq = list(dict.fromkeys(c for c in cands if c.strip()))
    if not uniq:
        return cands[0] if cands else ""
    if len(uniq) == 1:
        return uniq[0]

    # Weight duplicate candidates by their empirical frequency in the K samples!
    counts: dict[str, int] = {}
    for c in cands:
        if c.strip():
            counts[c] = counts.get(c, 0) + 1

    best_c = uniq[0]
    best_score = -1.0
    for cand in uniq:
        total = 0.0
        for other, cnt in counts.items():
            if other == cand:
                total += 100.0 * cnt
            else:
                total += float(sacrebleu.sentence_chrf(cand, [other], word_order=2).score) * cnt
        if total > best_score:
            best_score = total
            best_c = cand
    return best_c


def _select_oracle_candidate(cands: list[str], ref: str, *, is_to_nah: bool) -> str:
    """Pick the candidate with highest reference chrF++ (INALI-normalized for ->NAH)."""
    import sacrebleu

    uniq = list(dict.fromkeys(c for c in cands if c.strip()))
    if not uniq:
        return cands[0] if cands else ""
    ref_cmp = to_inali_norm(ref) if is_to_nah else ref
    best_c = uniq[0]
    best_score = -1.0
    for cand in uniq:
        c_cmp = to_inali_norm(cand) if is_to_nah else cand
        sc = float(sacrebleu.sentence_chrf(c_cmp, [ref_cmp], word_order=2).score)
        if sc > best_score:
            best_score = sc
            best_c = cand
    return best_c


def _score_preds(preds: list[str], refs: list[str], *, is_to_nah: bool) -> dict[str, float]:
    import sacrebleu

    chrf_wo0 = sacrebleu.corpus_chrf(preds, [refs], word_order=0).score
    chrf_raw = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    bleu_raw = sacrebleu.corpus_bleu(preds, [refs]).score
    if is_to_nah:
        pn = [to_inali_norm(p) for p in preds]
        rn = [to_inali_norm(r) for r in refs]
        chrf_inali = sacrebleu.corpus_chrf(pn, [rn], word_order=2).score
        chrf_wo0_inali = sacrebleu.corpus_chrf(pn, [rn], word_order=0).score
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


def evaluate_ceiling_4b(
    model_path: str,
    benchmarks_path: Path,
    *,
    split: str = "dev",
    k_samples: int = 16,
    max_samples: int = 150,
    greedy_batch_size: int = 64,
    sample_prompts_per_batch: int = 16,
    max_new_tokens: int = 128,
    temperature: float = 0.85,
    top_p: float = 0.95,
    enable_thinking: bool = False,
    seed: int = 3407,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
    model = model.to("cuda:0")
    with contextlib.suppress(Exception):
        patch_qwen35_frontier_kernels(
            model,
            precision="bf16",
            use_compile=False,
            use_fla_conv=True,
            use_fla_norm=True,
            use_liger_ce=False,
        )
    model.eval()
    model.config.use_cache = True
    if hasattr(model.config, "get_text_config"):
        tc = model.config.get_text_config()
        if hasattr(tc, "use_cache"):
            tc.use_cache = True
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    if split == "dev":
        keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    elif split == "test":
        keys = [k for k in sorted(benchmarks) if "_test_" in k]
    else:
        keys = sorted(benchmarks)

    results: dict[str, Any] = {}
    for key in keys:
        rows = benchmarks.get(key, [])
        if not rows:
            continue
        if max_samples > 0:
            rows = rows[:max_samples]
        is_to_nah = rows[0]["tgt_lang"] == "nah"
        refs = [r["tgt"] for r in rows]

        prompts: list[str] = []
        for r in rows:
            msgs = [{"role": "user", "content": build_prompt(r)}]
            try:
                txt = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                txt = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompts.append(str(txt))

        # 1. Greedy pass@1
        greedy_preds: list[str] = []
        for i in range(0, len(prompts), greedy_batch_size):
            enc = tokenizer(
                prompts[i : i + greedy_batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
                add_special_tokens=False,
            ).to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            dec = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
            greedy_preds.extend(clean_generation(d) for d in dec)

        # 2. K-sample generation for MBR@K + Oracle@K + MeanSample + Diversity
        mbr_preds: list[str] = []
        oracle_preds: list[str] = []
        sample_scores: list[float] = []
        uniq_ratios: list[float] = []
        import sacrebleu

        for i in range(0, len(prompts), sample_prompts_per_batch):
            sub_p = prompts[i : i + sample_prompts_per_batch]
            sub_r = refs[i : i + sample_prompts_per_batch]
            enc = tokenizer(
                sub_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
                add_special_tokens=False,
            )
            rep_ids = enc["input_ids"].repeat_interleave(k_samples, dim=0).to("cuda:0")
            rep_mask = enc["attention_mask"].repeat_interleave(k_samples, dim=0).to("cuda:0")
            in_len = int(rep_ids.shape[1])
            with torch.inference_mode():
                out = model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            dec = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
            for j, ref in enumerate(sub_r):
                grp = [
                    clean_generation(dec[j * k_samples + g_i]) for g_i in range(k_samples)
                ]
                sample_scores.extend(
                    float(sacrebleu.sentence_chrf(g_cand, [ref], word_order=2).score)
                    if g_cand
                    else 0.0
                    for g_cand in grp
                )
                # Include greedy as an extra anchor in MBR & Oracle pools!
                pool = [greedy_preds[i + j], *grp]
                uniq_ratios.append(len(set(grp)) / float(k_samples))
                mbr_preds.append(_select_mbr_candidate(pool))
                oracle_preds.append(_select_oracle_candidate(pool, ref, is_to_nah=is_to_nah))

        g_sc = _score_preds(greedy_preds, refs, is_to_nah=is_to_nah)
        m_sc = _score_preds(mbr_preds, refs, is_to_nah=is_to_nah)
        o_sc = _score_preds(oracle_preds, refs, is_to_nah=is_to_nah)
        div = round(sum(uniq_ratios) / max(1, len(uniq_ratios)), 3)
        mean_s = round(sum(sample_scores) / max(1, len(sample_scores)), 2)

        results[key] = {
            "n": len(rows),
            "greedy": g_sc,
            "mean_sample_sent_chrfpp": mean_s,
            f"mbr@{k_samples}": m_sc,
            f"oracle@{k_samples}": o_sc,
            "unique_ratio": div,
        }
        print(
            f"  {key:36s} | greedy={g_sc['chrfpp']:5.2f} "
            f"| meanS={mean_s:5.2f} "
            f"| MBR@{k_samples}={m_sc['chrfpp']:5.2f} "
            f"| Oracle@{k_samples}={o_sc['chrfpp']:5.2f} (INALI={o_sc['chrfpp_inali']:5.2f}) "
            f"| uniq={div:.2f}",
            flush=True,
        )

    to_nah_keys = [k for k in results if k.endswith(("_to_nah", "_to_nhe", "_to_azz", "_to_nlv"))]
    from_nah_keys = [k for k in results if k.endswith(("_to_es", "_to_en"))]

    def _agg(mode: str, metric: str, subset: list[str]) -> float:
        return round(
            sum(float(results[k][mode][metric]) for k in subset) / max(1, len(subset)), 2
        )

    all_keys = list(results)
    summary: dict[str, Any] = {
        "model": model_path,
        "split": split,
        "k_samples": k_samples,
        "max_samples": max_samples,
        "temperature": temperature,
        "enable_thinking": enable_thinking,
        "elapsed_sec": round(time.time() - t0, 1),
        "mean_unique_ratio": round(
            sum(float(results[k]["unique_ratio"]) for k in all_keys) / max(1, len(all_keys)), 3
        ),
        "mean_sample_sent_chrfpp": round(
            sum(float(results[k]["mean_sample_sent_chrfpp"]) for k in all_keys)
            / max(1, len(all_keys)),
            2,
        ),
        "greedy": {
            "all": _agg("greedy", "chrfpp", all_keys),
            "to_nah": _agg("greedy", "chrfpp", to_nah_keys),
            "to_nah_inali": _agg("greedy", "chrfpp_inali", to_nah_keys),
            "from_nah": _agg("greedy", "chrfpp", from_nah_keys),
        },
        f"mbr@{k_samples}": {
            "all": _agg(f"mbr@{k_samples}", "chrfpp", all_keys),
            "to_nah": _agg(f"mbr@{k_samples}", "chrfpp", to_nah_keys),
            "to_nah_inali": _agg(f"mbr@{k_samples}", "chrfpp_inali", to_nah_keys),
            "from_nah": _agg(f"mbr@{k_samples}", "chrfpp", from_nah_keys),
        },
        f"oracle@{k_samples}": {
            "all": _agg(f"oracle@{k_samples}", "chrfpp", all_keys),
            "to_nah": _agg(f"oracle@{k_samples}", "chrfpp", to_nah_keys),
            "to_nah_inali": _agg(f"oracle@{k_samples}", "chrfpp_inali", to_nah_keys),
            "from_nah": _agg(f"oracle@{k_samples}", "chrfpp", from_nah_keys),
        },
        "benchmarks": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy + MBR@K + Oracle@K ceiling eval for 4B.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--k-samples", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=150)
    parser.add_argument("--greedy-batch-size", type=int, default=64)
    parser.add_argument("--sample-prompts-per-batch", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()

    summary = evaluate_ceiling_4b(
        args.model,
        args.benchmarks,
        split=args.split,
        k_samples=args.k_samples,
        max_samples=args.max_samples,
        greedy_batch_size=args.greedy_batch_size,
        sample_prompts_per_batch=args.sample_prompts_per_batch,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        enable_thinking=args.enable_thinking,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    k = args.k_samples
    print(
        f"[ceiling-4b] DONE in {summary['elapsed_sec']}s | "
        f"Greedy={summary['greedy']['all']} (INALI={summary['greedy']['to_nah_inali']}) | "
        f"MBR@{k}={summary[f'mbr@{k}']['all']} | "
        f"Oracle@{k}={summary[f'oracle@{k}']['all']} "
        f"(INALI={summary[f'oracle@{k}']['to_nah_inali']}) | "
        f"uniq={summary['mean_unique_ratio']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
