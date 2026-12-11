"""MOONSHOT_0: Fast 5-Minute Reasoning, Plan-Value & Source-Blind Diff-Repair Probe (Qwen3.5-4B).

Measures FOUR transformative capabilities on 256 clean, leakage-free authentic living parallel pairs
(`es -> nah` and `nah -> es`) before spending hours on training:
  1. `DIRECT`: standard `enable_thinking=False` greedy baseline.
  2. `THINK_NATIVE`: native `enable_thinking=True` (`max_new_tokens=160`), tracking closure rate
     (`</think>` present) and downstream `chrF++` / `INALI` / `BLEU`.
  3. `PLAN_VALUE` (Astra Moonshot #1): generates `G=4` short (`32`-token) source-derived translation
     plans `z_1..z_4` (never seeing the human target `h`!), then scores exact frozen teacher-forced
     likelihood gain `V(z_i) - V_0 = (log p(h|x,z_i) - log p(h|x)) / |h|` plus a shuffled-plan
     control! Proves whether short planning genuinely unlocks real human Nahuatl!
  4. `SOURCE_BLIND_DIFF_REPAIR` (Astra Moonshot #2): translates `x -> y_1`, back-translates
     `y_1 -> x_hat` via a source-blind reader (never seeing `x`!), extracts compact semantic
     discrepancy flags (missing numbers, entities, polarity flip, length drop), generates `y_2`,
     and reports `Q1`, `Q2`, `PAIR_ORACLE_GAIN`, `HELPFUL_RATE`, and `HARMFUL_RATE`!
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.calibrate_selfplay_judges import _load_qwen_eval, _qwen_byte_logprobs
from tlahtolli_train.eval_chrf import build_prompt, clean_generation
from tlahtolli_train.orthography import dedup_key, to_inali_norm

_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_NEG_ES = frozenset({"no", "nunca", "jamás", "jamas", "nada", "nadie", "ni", "tampoco", "sin"})


def _semantic_diff_flags(src: str, recon: str) -> dict[str, Any]:
    """Compact semantic discrepancy flags between original `src` and source-blind `recon`."""
    src_nums = set(_NUM_RE.findall(src))
    rec_nums = set(_NUM_RE.findall(recon))
    missing_nums = sorted(src_nums - rec_nums)

    # Capitalized mid-sentence named entities
    src_ents = {w.strip(".,;:!?\"'()") for w in src.split()[1:] if len(w) >= 3 and w[0].isupper()}
    rec_low = recon.lower()
    missing_ents = sorted(e for e in src_ents if e.lower() not in rec_low)

    src_neg = any(w.strip(".,;:!?").lower() in _NEG_ES for w in src.split())
    rec_neg = any(w.strip(".,;:!?").lower() in _NEG_ES for w in recon.split())
    polarity_conflict = src_neg != rec_neg

    len_ratio = len(recon) / float(max(1, len(src)))
    possible_omission = len_ratio < 0.65
    return {
        "missing_numbers": missing_nums,
        "missing_entities": missing_ents[:4],
        "polarity_conflict": polarity_conflict,
        "possible_omission": possible_omission,
        "len_ratio": round(len_ratio, 2),
    }


def _render_msgs(tok: Any, prompt: str, *, enable_thinking: bool) -> str:
    try:
        return str(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )


def _batched_gen(
    model: Any,
    tok: Any,
    rendered: list[str],
    eos_ids: list[int],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.85,
) -> list[str]:
    import torch

    out_texts: list[str] = []
    for i in range(0, len(rendered), batch_size):
        enc = tok(
            rendered[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=False,
        ).to("cuda:0")
        in_l = int(enc["input_ids"].shape[1])
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
            "eos_token_id": eos_ids,
            "pad_token_id": tok.pad_token_id,
        }
        if do_sample:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = 0.95
        with torch.inference_mode():
            gen = model.generate(**enc, **kwargs)
        out_texts.extend(tok.batch_decode(gen[:, in_l:], skip_special_tokens=True))
    return out_texts


def main() -> None:
    import polars as pl
    import sacrebleu
    import torch

    parser = argparse.ArgumentParser(
        description="MOONSHOT_0: Reasoning, Plan-Value & Repair Probe."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-pairs", type=int, default=128, help="Pairs per direction (x2 total)")
    parser.add_argument("--seed", type=int, default=9001)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    df = pl.read_parquet(args.pivot_parquet)
    clean_rows: list[dict[str, str]] = []
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        v = str(row["variant"] or "unknown").strip().lower()
        if v not in ("nhe", "azz", "nlv"):
            continue
        if len(es) < 25 or len(es) > 180 or len(nah) < 25 or len(nah) > 180:
            continue
        if dedup_key(es) in banned or dedup_key(nah) in banned:
            continue
        clean_rows.append({"es": es, "nah": nah, "variant": v})
    rng.shuffle(clean_rows)
    probe_rows = clean_rows[: args.n_pairs]
    items: list[dict[str, str]] = []
    for r in probe_rows:
        items.append(
            {
                "src": r["es"],
                "ref": r["nah"],
                "src_lang": "es",
                "tgt_lang": "nah",
                "variant": r["variant"],
            }
        )
        items.append(
            {
                "src": r["nah"],
                "ref": r["es"],
                "src_lang": "nah",
                "tgt_lang": "es",
                "variant": r["variant"],
            }
        )
    print(f"[moonshot0] Probing {len(items)} authentic pairs on {args.model}...", flush=True)

    model, tok = _load_qwen_eval(args.model)
    raw_eos = [
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})

    # 1. DIRECT baseline (`enable_thinking=False`)
    base_prompts = [build_prompt(it) for it in items]
    direct_raw = _batched_gen(
        model,
        tok,
        [_render_msgs(tok, p, enable_thinking=False) for p in base_prompts],
        eos_ids,
        batch_size=64,
        max_new_tokens=110,
    )
    direct_preds = [clean_generation(x) for x in direct_raw]

    # 2. NATIVE THINKING (`enable_thinking=True`)
    think_raw = _batched_gen(
        model,
        tok,
        [_render_msgs(tok, p, enable_thinking=True) for p in base_prompts],
        eos_ids,
        batch_size=32,
        max_new_tokens=180,
    )
    think_closed = [("</think>" in x) for x in think_raw]
    think_preds = [clean_generation(x) for x in think_raw]

    # 3. PLAN_VALUE PROBE (Astra Moonshot #1): 4 short 32-tok plans -> V(z_i) - V_0 on real human h!
    plan_prompts = [
        (
            f"List in <=25 words the key dialect, subject/object roles, tense, polarity, and rare "
            f"concepts to translate this sentence ({it['src_lang']}->{it['tgt_lang']}, "
            f"variant={it['variant']}). Do NOT write the final translation yet.\n{it['src']}"
        )
        for it in items
    ]
    rep_plan_rendered: list[str] = []
    for pp in plan_prompts:
        rd = _render_msgs(tok, pp, enable_thinking=False)
        rep_plan_rendered.extend([rd] * 4)
    plans_flat = _batched_gen(
        model,
        tok,
        rep_plan_rendered,
        eos_ids,
        batch_size=64,
        max_new_tokens=40,
        do_sample=True,
        temperature=0.85,
    )
    plans_grouped = [[plans_flat[i * 4 + j].strip() for j in range(4)] for i in range(len(items))]

    # Score V_0 = log p(h | x), V(z_i) = log p(h | x, z_i), and V(z_shuf) = log p(h | x, z_other)!
    v0_pairs = [(base_prompts[i], items[i]["ref"]) for i in range(len(items))]
    v0_scores = _qwen_byte_logprobs(model, tok, v0_pairs, batch_size=32)

    vz_pairs: list[tuple[str, str]] = []
    vshuf_pairs: list[tuple[str, str]] = []
    for i, it in enumerate(items):
        for j in range(4):
            p_with_plan = f"Translation plan: {plans_grouped[i][j]}\n\n{base_prompts[i]}"
            vz_pairs.append((p_with_plan, it["ref"]))
        shuf_plan = plans_grouped[(i + 7) % len(items)][0]
        vshuf_pairs.append((f"Translation plan: {shuf_plan}\n\n{base_prompts[i]}", it["ref"]))
    vz_flat = _qwen_byte_logprobs(model, tok, vz_pairs, batch_size=32)
    vshuf_scores = _qwen_byte_logprobs(model, tok, vshuf_pairs, batch_size=32)

    best_plan_gains: list[float] = []
    mean_plan_gains: list[float] = []
    shuf_plan_gains: list[float] = []
    best_plan_prompts: list[str] = []
    for i in range(len(items)):
        gs = [vz_flat[i * 4 + j] - v0_scores[i] for j in range(4)]
        best_j = max(range(4), key=lambda jj: gs[jj])
        best_plan_gains.append(gs[best_j])
        mean_plan_gains.append(sum(gs) / 4.0)
        shuf_plan_gains.append(vshuf_scores[i] - v0_scores[i])
        best_plan_prompts.append(
            f"Translation plan: {plans_grouped[i][best_j]}\n\n{base_prompts[i]}"
        )

    plan_decoded = [
        clean_generation(x)
        for x in _batched_gen(
            model,
            tok,
            [_render_msgs(tok, p, enable_thinking=False) for p in best_plan_prompts],
            eos_ids,
            batch_size=64,
            max_new_tokens=110,
        )
    ]

    # 4. SOURCE-BLIND SEMANTIC DIFF-GUIDED REPAIR PROBE (Astra Moonshot #2)
    recon_prompts = [
        build_prompt(
            {
                "src": direct_preds[i] or ".",
                "src_lang": items[i]["tgt_lang"],
                "tgt_lang": items[i]["src_lang"],
                "variant": items[i]["variant"],
            }
        )
        for i in range(len(items))
    ]
    recons = [
        clean_generation(x)
        for x in _batched_gen(
            model,
            tok,
            [_render_msgs(tok, p, enable_thinking=False) for p in recon_prompts],
            eos_ids,
            batch_size=64,
            max_new_tokens=110,
        )
    ]

    repair_prompts: list[str] = []
    for i, it in enumerate(items):
        flags = _semantic_diff_flags(it["src"], recons[i])
        flag_str = json.dumps(flags, ensure_ascii=False)
        rp = (
            f"Original ({it['src_lang']}): {it['src']}\n"
            f"Draft ({it['tgt_lang']}, variant={it['variant']}): {direct_preds[i]}\n"
            f"Source-blind back-translation: {recons[i]}\n"
            f"Discrepancy check: {flag_str}\n"
            f"If the draft is already accurate, repeat it unchanged; otherwise fix only the "
            f"missing or distorted meaning. "
            f"Output ONLY the final {it['tgt_lang']} translation."
        )
        repair_prompts.append(rp)

    repair_preds = [
        clean_generation(x)
        for x in _batched_gen(
            model,
            tok,
            [_render_msgs(tok, p, enable_thinking=False) for p in repair_prompts],
            eos_ids,
            batch_size=32,
            max_new_tokens=110,
        )
    ]

    # Score everything cleanly by direction!
    report: dict[str, Any] = {
        "model": args.model,
        "n_items": len(items),
        "think_close_rate": round(sum(think_closed) / max(1, len(think_closed)), 4),
        "plan_best_nll_gain": round(sum(best_plan_gains) / len(best_plan_gains), 5),
        "plan_mean_nll_gain": round(sum(mean_plan_gains) / len(mean_plan_gains), 5),
        "plan_shuffled_nll_gain": round(sum(shuf_plan_gains) / len(shuf_plan_gains), 5),
        "directions": {},
    }

    for direction, flt in [("es_to_nah", "nah"), ("nah_to_es", "es")]:
        idxs = [i for i, it in enumerate(items) if it["tgt_lang"] == flt]
        refs = [items[i]["ref"] for i in idxs]
        is_nah = flt == "nah"

        def _sc(
            preds_all: list[str],
            sub_idxs: list[int] = idxs,
            sub_refs: list[str] = refs,
            nah_flag: bool = is_nah,
        ) -> dict[str, float]:
            sub = [preds_all[i] for i in sub_idxs]
            c_raw = sacrebleu.corpus_chrf(sub, [sub_refs], word_order=2).score
            c_in = (
                sacrebleu.corpus_chrf(
                    [to_inali_norm(p) for p in sub],
                    [[to_inali_norm(r) for r in sub_refs]],
                    word_order=2,
                ).score
                if nah_flag
                else c_raw
            )
            bl = sacrebleu.corpus_bleu(sub, [sub_refs]).score
            return {"chrfpp": round(c_raw, 2), "inali": round(c_in, 2), "bleu": round(bl, 2)}

        # Pair oracle + helpful/harmful revision rates!
        q1_list: list[float] = []
        q2_list: list[float] = []
        pair_o: list[float] = []
        helpful = 0
        harmful = 0
        kept_same = 0
        for i in idxs:
            ref = items[i]["ref"]
            s1 = float(sacrebleu.sentence_chrf(direct_preds[i], [ref], word_order=2).score)
            s2 = float(sacrebleu.sentence_chrf(repair_preds[i], [ref], word_order=2).score)
            q1_list.append(s1)
            q2_list.append(s2)
            pair_o.append(max(s1, s2))
            if direct_preds[i] == repair_preds[i]:
                kept_same += 1
            elif s2 > s1 + 1.0:
                helpful += 1
            elif s2 < s1 - 1.0:
                harmful += 1

        q1 = sum(q1_list) / len(q1_list)
        q2 = sum(q2_list) / len(q2_list)
        po = sum(pair_o) / len(pair_o)
        dir_rep = {
            "direct": _sc(direct_preds),
            "think_native": _sc(think_preds),
            "plan_best_decoded": _sc(plan_decoded),
            "diff_repair": _sc(repair_preds),
            "repair_diagnostics": {
                "q1_sent": round(q1, 2),
                "q2_sent": round(q2, 2),
                "pair_oracle_sent": round(po, 2),
                "pair_oracle_gain": round(po - q1, 2),
                "helpful_rate": round(helpful / len(idxs), 3),
                "harmful_rate": round(harmful / len(idxs), 3),
                "keep_rate": round(kept_same / len(idxs), 3),
            },
        }
        report["directions"][direction] = dir_rep
        print(
            f"[moonshot0:{direction}] DIRECT={dir_rep['direct']['chrfpp']} "
            f"| THINK={dir_rep['think_native']['chrfpp']} "
            f"| PLAN={dir_rep['plan_best_decoded']['chrfpp']} "
            f"| REPAIR={dir_rep['diff_repair']['chrfpp']} "
            f"| PairOracleGain=+{po - q1:.2f} "
            f"(help={helpful / len(idxs):.0%}, harm={harmful / len(idxs):.0%})",
            flush=True,
        )

    report["elapsed_sec"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[moonshot0] DONE in {report['elapsed_sec']}s "
        f"| think_close={report['think_close_rate']:.1%} "
        f"| plan_best_nll_gain={report['plan_best_nll_gain']:+.5f} "
        f"(shuf={report['plan_shuffled_nll_gain']:+.5f}) -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
