"""Wave-2 Priority #4: 3-Minute AlphaZero Fork-Search Diagnostic (`G_FORK_128`) via vLLM 0.30.0.

Measures the exact decisive pretraining diagnostic co-designed with gpt-6.3-astra:
  "If we change JUST ONE uncertain greedy token at an early high-entropy fork and let the
   EXACT SAME student complete the translation greedily, how much chrF++ is available?"

  G_fork = E[ max_a u(g_student(h_t, a), h) - u(g_student(x), h) ]

Decision table (Astra):
  - G_fork < 0.5  -> Abandon distributed fork search
  - 0.5 - 1.5     -> Limited pilot
  - 1.5 - 3.0     -> Strong opportunity!
  - > 3.0         -> Prioritize aggressively across all 8 RTX 5090s!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key


@dataclass(frozen=True, slots=True)
class ForkJob:
    row_id: int
    position: int
    prefix: list[int]
    action: int
    gap: float


def _render_prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    rendered = str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    return [int(x) for x in tokenizer(rendered, add_special_tokens=False)["input_ids"]]


def probe_fork_headroom(
    model_path: str,
    prompts_ids: list[list[int]],
    references: list[str],
    *,
    max_forks: int = 2,
    actions: int = 3,
    max_gap: float = 1.5,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    import sacrebleu
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=640,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        language_model_only=True,
    )

    forbidden = {int(x) for x in tokenizer.all_special_ids}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            forbidden.add(tid)

    def _dec(ids: list[int]) -> str:
        clean: list[int] = []
        for t in ids:
            if t in forbidden:
                break
            clean.append(t)
        return clean_generation(tokenizer.decode(clean, skip_special_tokens=True))

    # 1. Greedy pass with top-10 token logprobs
    greedy_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        logprobs=max(10, actions * 2),
    )
    reqs = [{"prompt_token_ids": p} for p in prompts_ids]
    base_outs = llm.generate(reqs, greedy_params, use_tqdm=False)

    base_scores: list[float] = []
    jobs: list[ForkJob] = []
    for i, res in enumerate(base_outs):
        out = res.outputs[0]
        tokens = [int(t) for t in out.token_ids]
        base_txt = _dec(tokens)
        base_scores.append(
            float(sacrebleu.sentence_chrf(base_txt, [references[i]], word_order=2).score)
        )

        options: list[tuple[float, int, list[tuple[int, float]]]] = []
        for t, lp_dict in enumerate(out.logprobs or []):
            if not lp_dict or t >= len(tokens):
                continue
            chosen = tokens[t]
            if chosen in forbidden or chosen not in lp_dict:
                continue
            chosen_lp = float(lp_dict[chosen].logprob)
            alts = sorted(
                [
                    (int(a), chosen_lp - float(lp_obj.logprob))
                    for a, lp_obj in lp_dict.items()
                    if int(a) != chosen and int(a) not in forbidden
                ],
                key=lambda x: x[1],
            )
            alts = [(a, gap) for a, gap in alts if -1e-5 <= gap <= max_gap]
            if alts:
                options.append((alts[0][1], t, alts))

        sel_pos: list[int] = []
        for _, t, alts in sorted(options):
            if any(abs(t - p) < 3 for p in sel_pos):
                continue
            sel_pos.append(t)
            prefix = list(prompts_ids[i]) + tokens[:t]
            for act, gap in alts[: actions - 1]:
                jobs.append(ForkJob(i, t, prefix, act, gap))
            if len(sel_pos) >= max_forks:
                break

    # 2. Forced-action greedy completions across all forks in ONE vLLM batch!
    fork_reqs = [{"prompt_token_ids": [*j.prefix, j.action]} for j in jobs]
    alt_params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    alt_outs = llm.generate(fork_reqs, alt_params, use_tqdm=False) if fork_reqs else []

    best_by_row: dict[int, float] = defaultdict(lambda: -1e9)
    for job, res in zip(jobs, alt_outs, strict=True):
        out = res.outputs[0]
        gen_prefix_toks = job.prefix[len(prompts_ids[job.row_id]) :]
        full_toks = gen_prefix_toks + [job.action] + [int(t) for t in out.token_ids]
        alt_txt = _dec(full_toks)
        sc = float(sacrebleu.sentence_chrf(alt_txt, [references[job.row_id]], word_order=2).score)
        if sc > best_by_row[job.row_id]:
            best_by_row[job.row_id] = sc

    gains: list[float] = []
    pos_count = 0
    for i, b_sc in enumerate(base_scores):
        best_alt = max(b_sc, best_by_row.get(i, b_sc))
        g = best_alt - b_sc
        gains.append(g)
        if g > 0.5:
            pos_count += 1

    import torch

    del llm
    torch.cuda.empty_cache()

    mean_base = sum(base_scores) / max(1, len(base_scores))
    mean_gain = sum(gains) / max(1, len(gains))
    return {
        "model": model_path,
        "n_prompts": len(prompts_ids),
        "n_forks_evaluated": len(jobs),
        "mean_greedy_chrfpp": round(mean_base, 2),
        "mean_fork_oracle_chrfpp": round(mean_base + mean_gain, 2),
        "g_fork": round(mean_gain, 3),
        "helpful_fork_rate_gt_0_5": round(pos_count / max(1, len(base_scores)), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave-2 G_FORK_128 AlphaZero Fork Diagnostic")
    parser.add_argument("--fwd-model", required=True)
    parser.add_argument("--rev-model", required=True)
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-per-dir", type=int, default=128)
    parser.add_argument("--max-forks", type=int, default=2)
    parser.add_argument("--actions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    df = pl.read_parquet(args.pivot_parquet)
    pairs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 20 or len(nah) < 20 or len(es) > 220 or len(nah) > 220:
            continue
        kn = dedup_key(nah)
        ke = dedup_key(es)
        if kn in banned or ke in banned or kn in seen:
            continue
        seen.add(kn)
        pairs.append((es, nah, var))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    sub = pairs[: args.n_per_dir]

    tok = AutoTokenizer.from_pretrained(args.fwd_model)
    fwd_prompts = [
        _render_prompt_ids(
            tok, build_prompt({"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": var})
        )
        for es, _, var in sub
    ]
    fwd_refs = [nah for _, nah, _ in sub]
    rev_prompts = [
        _render_prompt_ids(
            tok, build_prompt({"src": nah, "src_lang": "nah", "tgt_lang": "es", "variant": var})
        )
        for _, nah, var in sub
    ]
    rev_refs = [es for es, _, _ in sub]

    fwd_res = probe_fork_headroom(
        args.fwd_model,
        fwd_prompts,
        fwd_refs,
        max_forks=args.max_forks,
        actions=args.actions,
    )
    print(f"[G_FORK FWD] {fwd_res}", flush=True)

    rev_res = probe_fork_headroom(
        args.rev_model,
        rev_prompts,
        rev_refs,
        max_forks=args.max_forks,
        actions=args.actions,
    )
    print(f"[G_FORK REV] {rev_res}", flush=True)

    out = {"forward": fwd_res, "reverse": rev_res}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[G_FORK] SAVED -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
