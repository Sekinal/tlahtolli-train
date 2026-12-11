"""Self-Play v2/v3 Engine for `Qwen3.5-4B`: Frozen Jury + ByT5 Byte Verifier + Trilingual Triangle.

Builds directly on our historic `Exp RL-4` (`32.18 -> 33.77` ALL / `26.19 -> 29.12` `->NAH`)
breakthrough with four mathematically grounded upgrades co-designed with GPT-6.3-Astra:

1. **Frozen Consensus Jury (`70%` Frozen Anchor + `30%` Live):**
   Samples `J=6` anchor translations using frozen `disable_4b_rslora(model)` (zero extra memory!)
   and scores each live rollout against BOTH the frozen anchor pool and live peers — preventing
   late-step consensus collapse!
2. **Directional Semantic Rebalancing (`NAH->ES/EN` Unlock):**
   In `Exp RL-4`, `->NAH` jumped `+2.93` while `NAH->` only rose `+0.24` despite `47.09` Oracle@16
   headroom, because fluent Spanish/English paraphrases weaken surface Self-MBR. For `NAH->ES/EN`,
   weights `75%` Frozen-`pi_ref` Round-Trip + Contrastive Source Margin + `25%` Frozen-Jury MBR!
3. **Optional Independent `ByT5-Large` Byte-Level Verifier (`--byt5-model`, `--byt5-weight`):**
   Adds cross-architecture UTF-8 byte-level Contrastive Source Margin
   `D_B(i) = (log p_B(y_i | x) - log p_B(y_i | x-)) / bytes(y_i)` and Reverse RT `B_B(i)`
   (loaded cleanly alongside 4B on 80GB A100 — `4.5 GB` VRAM!).
4. **Trilingual Triangular Soft-Minimum Dual Adequacy (`--triples-parquet`):**
   Given authentic living `(es_text, en_text, variant)` triples (from `50k` `pivot_es_source`),
   requires each generated Nahuatl candidate `y_i` to reconstruct BOTH Spanish AND English via
   soft-minimum dual adequacy `R_dual = -tau * log((exp(-Z_dir/tau) + exp(-Z_tri/tau)) / 2)`!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.calibrate_selfplay_judges import _byt5_byte_logprobs, _byt5_prompt
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, evaluate_suite
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen4_gspo import (
    RLPromptItem,
    _alpha_words,
    _norm_cmp,
    build_zero_leakage_rl_pool,
    compute_dr_grpo_advantages,
)
from tlahtolli_train.qwen35_4b_frontier_rl import (
    compute_cispo_loss,
    compute_morph_mbr_group_rewards,
)
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _rebalance_to_nah,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)


@dataclass(frozen=True, slots=True)
class SelfPlayItem:
    prompt_text: str
    src_text: str
    src_lang: str
    tgt_lang: str
    variant: str
    tri_text: str = ""  # Optional third-language equivalent (e.g. EN for ES->NAH->EN!)
    tri_lang: str = ""
    human_anchor: str = ""  # Optional authentic human Nahuatl anchor for sparse supervision


def softmin_dual(z_a: float, z_b: float, *, tau: float = 0.5) -> float:
    """Smooth soft-minimum `-tau * log((exp(-z_a/tau) + exp(-z_b/tau)) / 2)`."""
    a = -z_a / tau
    b = -z_b / tau
    m = max(a, b)
    val = m + math.log(0.5 * (math.exp(a - m) + math.exp(b - m)))
    return -tau * val


def _zscore_list(vals: list[float], *, min_sd: float = 0.05) -> list[float]:
    if not vals:
        return []
    mu = sum(vals) / float(len(vals))
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / float(len(vals)))
    sd = max(sd, min_sd)
    return [max(-3.0, min(3.0, (v - mu) / sd)) for v in vals]


def _sigmoid(x: float) -> float:
    x = max(-8.0, min(8.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def load_selfplay_v2_pool(
    mono_nah_parquet: Path | None,
    pivot_es_parquet: Path | None,
    triples_parquet: Path | None,
    benchmarks_path: Path,
    *,
    max_items: int = 30000,
    seed: int = 4201,
) -> list[SelfPlayItem]:
    import polars as pl

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        benchmarks_path.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    rng = random.Random(seed)
    items: list[SelfPlayItem] = []

    # 1. Trilingual authentic triples (ES, EN, human NAH) -> BOTH ES->NAH(->EN) and EN->NAH(->ES)!
    if triples_parquet is not None and triples_parquet.exists():
        df_t = pl.read_parquet(triples_parquet)
        for row in df_t.iter_rows(named=True):
            es = str(row.get("es_text") or "").strip()
            en = str(row.get("en_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            v = str(row.get("variant") or "unknown").strip().lower()
            if not es or not en or len(es) < 16 or len(es) > 220:
                continue
            if (
                dedup_key(es) in banned
                or dedup_key(en) in banned
                or (nah and dedup_key(nah) in banned)
            ):
                continue
            if v not in ("nhe", "azz", "nlv"):
                v = rng.choice(["nhe", "azz", "nlv"])
            p_es = build_prompt({"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": v})
            items.append(
                SelfPlayItem(p_es, es, "es", "nah", v, tri_text=en, tri_lang="en", human_anchor=nah)
            )
            p_en = build_prompt({"src": en, "src_lang": "en", "tgt_lang": "nah", "variant": v})
            items.append(
                SelfPlayItem(p_en, en, "en", "nah", v, tri_text=es, tri_lang="es", human_anchor=nah)
            )

    # 2. Authentic monolingual living Nahuatl (NAH -> ES & NAH -> EN)
    if mono_nah_parquet is not None and mono_nah_parquet.exists():
        df_m = pl.read_parquet(mono_nah_parquet)
        for row in df_m.iter_rows(named=True):
            nah = str(row.get("nah_text") or "").strip()
            if len(nah) < 18 or len(nah) > 240 or dedup_key(nah) in banned:
                continue
            v = str(row.get("variant") or "unknown").strip().lower()
            tgt_lang = "es" if rng.random() < 0.60 else "en"
            p = build_prompt({"src": nah, "src_lang": "nah", "tgt_lang": tgt_lang, "variant": v})
            items.append(SelfPlayItem(p, nah, "nah", tgt_lang, v))

    # 3. Authentic pivot ES -> NAH (if no triples supplied)
    if (
        (triples_parquet is None or not triples_parquet.exists())
        and pivot_es_parquet is not None
        and pivot_es_parquet.exists()
    ):
        df_p = pl.read_parquet(pivot_es_parquet)
        for row in df_p.iter_rows(named=True):
            es = str(row.get("es_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            v = str(row.get("variant") or "").strip().lower()
            if (
                len(es) < 18
                or len(es) > 220
                or dedup_key(es) in banned
                or (nah and dedup_key(nah) in banned)
            ):
                continue
            if v not in ("nhe", "azz", "nlv"):
                v = rng.choice(["nhe", "azz", "nlv"])
            p = build_prompt({"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": v})
            items.append(SelfPlayItem(p, es, "es", "nah", v, human_anchor=nah))

    rng.shuffle(items)
    return items[:max_items]


def _batched_ref_byte_ll(
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    *,
    pad_id: int,
    microbatch_seqs: int = 32,
) -> list[float]:
    import torch

    seqs: list[tuple[list[int], int, int]] = []
    for p_txt, t_txt in pairs:
        pids = _render_4b_prompt_ids(tokenizer, p_txt)[:320]
        tids = [int(x) for x in tokenizer(t_txt, add_special_tokens=False)["input_ids"]][:128]
        nbytes = max(1, len(t_txt.encode("utf-8")))
        seqs.append((pids + tids, len(pids), nbytes))

    out = [-5.0] * len(seqs)
    with torch.no_grad(), disable_4b_rslora(model):
        for ms in range(0, len(seqs), microbatch_seqs):
            chunk = seqs[ms : ms + microbatch_seqs]
            max_l = max(len(c[0]) for c in chunk)
            if max_l < 2:
                continue
            mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
            for i, (seq, plen, _) in enumerate(chunk):
                mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                if len(seq) > plen:
                    mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
            mb_ids_g = mb_ids.to("cuda", non_blocking=True)
            mb_mask_g = mb_mask.to("cuda", non_blocking=True)
            lp = compute_4b_chunked_token_logprobs(
                model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
            )
            sum_lp = (lp * mb_mask_g).sum(dim=-1).cpu().tolist()
            for j, val in enumerate(sum_lp):
                out[ms + j] = float(val) / float(chunk[j][2])
    return out


def score_selfplay_v2_group(
    model: Any,
    tokenizer: Any,
    item: SelfPlayItem,
    neg_item: SelfPlayItem,
    raw_completions: list[str],
    frozen_jury: list[str],
    *,
    pad_id: int,
    microbatch_seqs: int = 32,
    byt5_model: Any = None,
    byt5_tok: Any = None,
    byt5_weight: float = 0.0,
) -> list[dict[str, float]]:
    """Score unlabeled candidates with Frozen-Jury MBR + Direct/Triangular RT + optional ByT5!"""
    import sacrebleu

    cleaned = [clean_generation(c) for c in raw_completions]
    jury_clean = [clean_generation(c) for c in frozen_jury if clean_generation(c)]
    src_set = {_norm_cmp(w) for w in _alpha_words(item.src_text) if len(w) >= 4}
    is_to_nah = item.tgt_lang == "nah"

    purities: list[float] = []
    formats: list[float] = []
    valid_idxs: list[int] = []
    rev_pairs: list[tuple[str, str]] = []
    tri_pairs: list[tuple[str, str]] = []
    fwd_pos_pairs: list[tuple[str, str]] = []
    fwd_neg_pairs: list[tuple[str, str]] = []

    for idx, cand in enumerate(cleaned):
        if not cand or len(cand) < 4:
            purities.append(0.0)
            formats.append(0.0)
            continue
        cw = _alpha_words(cand)
        copied = (
            sum(1 for w in cw if _norm_cmp(w) in src_set) / float(len(cw))
            if (src_set and cw)
            else 0.0
        )
        pur = max(0.0, 1.0 - max(0.0, copied - 0.25) * 2.5)
        if is_to_nah and item.variant == "azz" and sum(1 for w in cw if w.endswith("tl")) >= 2:
            pur *= 0.5
        ratio = len(cand) / float(max(1, len(item.src_text)))
        fmt = 1.0
        if ratio < 0.35 or ratio > 2.6:
            fmt *= 0.4
        if len(cw) >= 6 and (len(set(cw)) / float(len(cw))) < 0.45:
            fmt *= 0.2
        purities.append(pur)
        formats.append(fmt)

        valid_idxs.append(idx)
        rev_p = build_prompt(
            {
                "src": cand,
                "src_lang": item.tgt_lang,
                "tgt_lang": item.src_lang,
                "variant": item.variant,
            }
        )
        rev_pairs.append((rev_p, item.src_text))
        if item.tri_text and item.tri_lang:
            tri_p = build_prompt(
                {
                    "src": cand,
                    "src_lang": item.tgt_lang,
                    "tgt_lang": item.tri_lang,
                    "variant": item.variant,
                }
            )
            tri_pairs.append((tri_p, item.tri_text))
        fwd_pos_pairs.append((item.prompt_text, cand))
        fwd_neg_pairs.append((neg_item.prompt_text, cand))

    if not valid_idxs:
        return [{"total": 0.0, "chrfpp": 0.0, "purity": 0.0, "format": 0.0} for _ in cleaned]

    # 1. Frozen Qwen RT (direct + optional trilingual triangle softmin!)
    ll_dir = _batched_ref_byte_ll(
        model, tokenizer, rev_pairs, pad_id=pad_id, microbatch_seqs=microbatch_seqs
    )
    z_dir = _zscore_list(ll_dir)
    if tri_pairs:
        ll_tri = _batched_ref_byte_ll(
            model, tokenizer, tri_pairs, pad_id=pad_id, microbatch_seqs=microbatch_seqs
        )
        z_tri = _zscore_list(ll_tri)
        sem_raw = [softmin_dual(a, b, tau=0.5) for a, b in zip(z_dir, z_tri, strict=True)]
    else:
        sem_raw = z_dir

    # Add Contrastive Source Margin D_Q for NAH->ES/EN (unlocks reverse direction!)
    if not is_to_nah:
        ll_fp = _batched_ref_byte_ll(
            model, tokenizer, fwd_pos_pairs, pad_id=pad_id, microbatch_seqs=microbatch_seqs
        )
        ll_fn = _batched_ref_byte_ll(
            model, tokenizer, fwd_neg_pairs, pad_id=pad_id, microbatch_seqs=microbatch_seqs
        )
        z_dq = _zscore_list([a - b for a, b in zip(ll_fp, ll_fn, strict=True)])
        sem_raw = [0.65 * s + 0.35 * d for s, d in zip(sem_raw, z_dq, strict=True)]

    sem_map = {valid_idxs[k]: _sigmoid(sem_raw[k]) for k in range(len(valid_idxs))}

    # 2. Optional ByT5-Large Byte-Level Contrastive + Reverse Verifier
    byt5_map: dict[int, float] = {}
    if byt5_model is not None and byt5_tok is not None and byt5_weight > 0.0:
        bf_pos = [
            (_byt5_prompt(item.src_text, item.src_lang, item.tgt_lang, item.variant), cleaned[i])
            for i in valid_idxs
        ]
        bf_neg = [
            (
                _byt5_prompt(
                    neg_item.src_text, neg_item.src_lang, neg_item.tgt_lang, neg_item.variant
                ),
                cleaned[i],
            )
            for i in valid_idxs
        ]
        br_pairs = [
            (_byt5_prompt(cleaned[i], item.tgt_lang, item.src_lang, item.variant), item.src_text)
            for i in valid_idxs
        ]
        sf = _byt5_byte_logprobs(byt5_model, byt5_tok, bf_pos, batch_size=48)
        sn = _byt5_byte_logprobs(byt5_model, byt5_tok, bf_neg, batch_size=48)
        sr = _byt5_byte_logprobs(byt5_model, byt5_tok, br_pairs, batch_size=48)
        z_db = _zscore_list([a - b for a, b in zip(sf, sn, strict=True)])
        z_bb = _zscore_list(sr)
        for k, vidx in enumerate(valid_idxs):
            byt5_map[vidx] = _sigmoid(0.60 * z_db[k] + 0.40 * z_bb[k])

    # 3. Frozen-Jury (70%) + Live (30%) Consensus MBR (raw + INALI blend for ->NAH!)
    norm_cleaned = [to_inali_norm(c) for c in cleaned] if is_to_nah else cleaned
    norm_jury = [to_inali_norm(c) for c in jury_clean] if is_to_nah else jury_clean
    mbr_scores = [0.0] * len(cleaned)
    for idx in valid_idxs:
        c = cleaned[idx]
        cn = norm_cleaned[idx]
        # Live consensus
        live_acc = 0.0
        live_n = 0
        for j in valid_idxs:
            if j == idx:
                continue
            sc = float(sacrebleu.sentence_chrf(c, [cleaned[j]], word_order=2).score)
            if is_to_nah:
                sc = 0.75 * sc + 0.25 * float(
                    sacrebleu.sentence_chrf(cn, [norm_cleaned[j]], word_order=2).score
                )
            live_acc += sc
            live_n += 1
        live_mbr = (live_acc / float(100.0 * max(1, live_n))) if live_n > 0 else 0.5

        if jury_clean:
            frz_acc = 0.0
            for jc, jcn in zip(jury_clean, norm_jury, strict=True):
                sc = float(sacrebleu.sentence_chrf(c, [jc], word_order=2).score)
                if is_to_nah:
                    sc = 0.75 * sc + 0.25 * float(
                        sacrebleu.sentence_chrf(cn, [jcn], word_order=2).score
                    )
                frz_acc += sc
            frz_mbr = frz_acc / float(100.0 * len(jury_clean))
            mbr_scores[idx] = 0.70 * frz_mbr + 0.30 * live_mbr
        else:
            mbr_scores[idx] = live_mbr

    # 4. Combine directional weights cleanly
    out: list[dict[str, float]] = []
    for idx in range(len(cleaned)):
        pur = purities[idx]
        fmt = formats[idx]
        if idx not in sem_map or pur <= 0.1 or fmt <= 0.1:
            out.append({"total": 0.0, "chrfpp": 0.0, "purity": pur, "format": fmt})
            continue
        sem = sem_map[idx]
        mbr = mbr_scores[idx]
        bw = byt5_weight if idx in byt5_map else 0.0
        rem = 1.0 - bw
        if is_to_nah:
            base_sc = rem * (0.55 * sem + 0.45 * mbr) + bw * byt5_map.get(idx, 0.5)
        else:
            # NAH->ES/EN: heavier semantic RT + contrastive margin (75% sem / 25% MBR)
            base_sc = rem * (0.75 * sem + 0.25 * mbr) + bw * byt5_map.get(idx, 0.5)
        total = base_sc * (0.5 + 0.5 * pur) * fmt
        out.append({"total": total, "chrfpp": sem, "purity": pur, "format": fmt})
    return out


def main() -> None:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Self-Play v2/v3 RL for Qwen3.5-4B.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--mono-nah-parquet", type=Path, default=None)
    parser.add_argument("--pivot-es-parquet", type=Path, default=None)
    parser.add_argument("--triples-parquet", type=Path, default=None)
    parser.add_argument("--byt5-model", type=str, default=None)
    parser.add_argument("--byt5-weight", type=float, default=0.0)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-cache", type=Path, default=None)
    parser.add_argument("--cycle-ratio", type=float, default=0.70)
    parser.add_argument(
        "--direction-mode",
        choices=["both", "to_nah", "from_nah"],
        default="both",
    )
    parser.add_argument("--jury-size", type=int, default=6)
    parser.add_argument("--total-steps", type=int, default=120)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--microbatch-seqs", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--r", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=4.5e-6)
    parser.add_argument("--beta-kl", type=float, default=0.025)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=6301)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "selfplay_v2_metrics.jsonl"
    t0 = time.time()

    if args.pool_cache is not None and args.pool_cache.exists():
        raw_pool = json.loads(args.pool_cache.read_text(encoding="utf-8"))
        gold_pool = _rebalance_to_nah(
            [RLPromptItem(**item) for item in raw_pool], to_nah_ratio=0.55, seed=args.seed
        )
    else:
        gold_pool = _rebalance_to_nah(
            build_zero_leakage_rl_pool(args.sft_parquet, None, args.benchmarks, seed=args.seed),
            to_nah_ratio=0.55,
            seed=args.seed,
        )

    sp_pool = load_selfplay_v2_pool(
        args.mono_nah_parquet,
        args.pivot_es_parquet,
        args.triples_parquet,
        args.benchmarks,
        max_items=30000,
        seed=args.seed,
    )
    if args.direction_mode == "to_nah":
        gold_pool = [x for x in gold_pool if x.tgt_lang == "nah"]
        sp_pool = [x for x in sp_pool if x.tgt_lang == "nah"]
    elif args.direction_mode == "from_nah":
        gold_pool = [x for x in gold_pool if x.src_lang == "nah"]
        sp_pool = [x for x in sp_pool if x.src_lang == "nah"]
    n_tri = sum(1 for x in sp_pool if x.tri_text)
    print(
        f"[sp-v2] dir={args.direction_mode} gold={len(gold_pool):,} "
        f"| selfplay={len(sp_pool):,} (triples={n_tri:,}) "
        f"| jury={args.jury_size} | byt5_w={args.byt5_weight}",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=not args.no_grad_ckpt)
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(f"[sp-v2] Loaded Actor {args.model} | rsLoRA={stats}", flush=True)

    byt5_model = None
    byt5_tok = None
    if args.byt5_model and args.byt5_weight > 0.0:
        byt5_tok = AutoTokenizer.from_pretrained(args.byt5_model)
        byt5_model = AutoModelForSeq2SeqLM.from_pretrained(
            args.byt5_model, dtype=torch.bfloat16
        ).to("cuda:0")
        byt5_model.eval()
        for p in byt5_model.parameters():
            p.requires_grad_(False)
        print(
            f"[sp-v2] Loaded Frozen ByT5 Verifier {args.byt5_model} (w={args.byt5_weight})",
            flush=True,
        )

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )
    pad_id = int(tokenizer.pad_token_id)
    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
    eos_set = set(eos_ids)

    benchmarks_data: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    dev_keys = [k for k in sorted(benchmarks_data) if "_dev_" in k]

    best_dev_all = -1.0
    g_cur = 0
    s_cur = 0
    n_sp = round(args.prompts_per_step * args.cycle_ratio) if sp_pool else 0
    n_gd = args.prompts_per_step - n_sp

    for step in range(1, args.total_steps + 1):
        st0 = time.time()
        b_gold = [gold_pool[(g_cur + j) % len(gold_pool)] for j in range(n_gd)]
        g_cur += n_gd
        b_sp = [sp_pool[(s_cur + j) % len(sp_pool)] for j in range(n_sp)]
        s_cur += n_sp
        batch_all: list[RLPromptItem | SelfPlayItem] = [*b_gold, *b_sp]

        prompt_id_lists = [
            _render_4b_prompt_ids(tokenizer, it.prompt_text)[:384] for it in batch_all
        ]
        max_p = max(len(x) for x in prompt_id_lists)
        bsz = len(batch_all)
        g = args.group_size

        in_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
        in_mask = torch.zeros((bsz, max_p), dtype=torch.long)
        for i, seq in enumerate(prompt_id_lists):
            ln = len(seq)
            in_ids[i, max_p - ln :] = torch.tensor(seq, dtype=torch.long)
            in_mask[i, max_p - ln :] = 1

        # 1. Sample live G=16 rollouts from trainable actor
        rep_ids = in_ids.repeat_interleave(g, dim=0).to("cuda", non_blocking=True)
        rep_mask = in_mask.repeat_interleave(g, dim=0).to("cuda", non_blocking=True)
        model.eval()
        _set_use_cache(model, True)
        with torch.inference_mode():
            gen = model.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
        comp_block = gen[:, max_p:].cpu()

        # 2. Sample FROZEN JURY (`J=6`) on Self-Play prompts via zero-memory `disable_4b_rslora`!
        jury_txts: dict[int, list[str]] = {}
        if args.jury_size > 0 and n_sp > 0:
            sp_in_ids = (
                in_ids[n_gd:].repeat_interleave(args.jury_size, dim=0).to("cuda", non_blocking=True)
            )
            sp_in_mask = (
                in_mask[n_gd:]
                .repeat_interleave(args.jury_size, dim=0)
                .to("cuda", non_blocking=True)
            )
            with torch.inference_mode(), disable_4b_rslora(model):
                j_gen = model.generate(
                    input_ids=sp_in_ids,
                    attention_mask=sp_in_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
            j_dec = tokenizer.batch_decode(j_gen[:, max_p:], skip_special_tokens=True)
            for sp_i in range(n_sp):
                jury_txts[n_gd + sp_i] = j_dec[sp_i * args.jury_size : (sp_i + 1) * args.jury_size]
        t_gen = time.time() - st0

        # Decode live groups & compute rewards
        kept: list[tuple[list[int], int, float]] = []
        all_r: list[float] = []
        for p_idx, item in enumerate(batch_all):
            g_ids: list[list[int]] = []
            g_txts: list[str] = []
            for j in range(g):
                raw_toks = [int(t) for t in comp_block[p_idx * g + j].tolist()]
                trimmed: list[int] = []
                for tok_id in raw_toks:
                    trimmed.append(tok_id)
                    if tok_id in eos_set:
                        break
                while trimmed and trimmed[-1] == pad_id:
                    trimmed.pop()
                g_ids.append(trimmed)
                g_txts.append(tokenizer.decode(trimmed, skip_special_tokens=True))

            if isinstance(item, SelfPlayItem):
                neg_it = sp_pool[(s_cur + p_idx + 17) % len(sp_pool)]
                rdicts = score_selfplay_v2_group(
                    model,
                    tokenizer,
                    item,
                    neg_it,
                    g_txts,
                    jury_txts.get(p_idx, []),
                    pad_id=pad_id,
                    microbatch_seqs=args.microbatch_seqs,
                    byt5_model=byt5_model,
                    byt5_tok=byt5_tok,
                    byt5_weight=args.byt5_weight,
                )
            else:
                rdicts = compute_morph_mbr_group_rewards(g_txts, item=item, use_mbr_bonus=True)

            grp_r = [d["total"] for d in rdicts]
            all_r.extend(grp_r)
            advs, kmask = compute_dr_grpo_advantages(grp_r, g, min_reward_std=0.01)
            pids = prompt_id_lists[p_idx]
            for j in range(g):
                if not kmask[j] or not g_ids[j]:
                    continue
                full = (pids + g_ids[j])[:512]
                if len(full) > len(pids):
                    kept.append((full, len(pids), advs[j]))

        if not kept:
            continue
        kept.sort(key=lambda x: len(x[0]))
        n_kept = len(kept)

        # Precompute ref_lp & old_lp once, then run multi-epoch CISPO!
        model.eval()
        _set_use_cache(model, False)
        mb_cache: list[tuple[Any, Any, Any, Any, Any, float]] = []
        with torch.no_grad():
            for ms in range(0, n_kept, args.microbatch_seqs):
                chunk = kept[ms : ms + args.microbatch_seqs]
                w = float(len(chunk)) / float(n_kept)
                max_l = max(len(c[0]) for c in chunk)
                mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
                mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
                mb_adv = torch.tensor([c[2] for c in chunk], dtype=torch.float32, device="cuda")
                for i, (seq, plen, _) in enumerate(chunk):
                    mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
                mb_ids_g = mb_ids.to("cuda", non_blocking=True)
                mb_mask_g = mb_mask.to("cuda", non_blocking=True)
                with disable_4b_rslora(model):
                    ref_lp = compute_4b_chunked_token_logprobs(
                        model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                    )
                old_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=False
                )
                mb_cache.append((mb_ids_g, mb_mask_g, mb_adv, ref_lp, old_lp, w))

        model.train()
        _set_use_cache(model, False)
        lr_mult = lr_schedule_multiplier(
            step - 1, args.total_steps, schedule="cosine", warmup_frac=0.05, min_ratio=0.1
        )
        opt.set_lr_multiplier(lr_mult)
        kl_acc = 0.0
        clip_acc = 0.0
        gnorm = 0.0
        for ep in range(args.ppo_epochs):
            opt.zero_grad()
            ep_kl = 0.0
            ep_clip = 0.0
            for mb_ids_g, mb_mask_g, mb_adv, ref_lp, old_lp, w in mb_cache:
                cur_lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=True
                )
                loss, st = compute_cispo_loss(
                    cur_lp,
                    old_lp,
                    ref_lp,
                    mb_mask_g,
                    mb_adv,
                    eps_low=0.15,
                    eps_high=0.28,
                    beta_kl=args.beta_kl,
                )
                (loss * w).backward()
                ep_kl += st["kl_mean"] * w
                ep_clip += st["clip_frac"] * w
            gnorm = float(opt.step(max_grad_norm=1.0))
            if ep == args.ppo_epochs - 1:
                kl_acc, clip_acc = ep_kl, ep_clip
        del mb_cache

        mean_r = sum(all_r) / float(max(1, len(all_r)))
        dt = time.time() - st0
        rec = {
            "step": step,
            "reward": round(mean_r, 4),
            "kl": round(kl_acc, 4),
            "clip": round(clip_acc, 3),
            "gnorm": round(gnorm, 3),
            "gen_s": round(t_gen, 1),
            "step_s": round(dt, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step % 5 == 0 or step == 1 or step == args.total_steps:
            print(
                f"[sp-v2] step {step:3d}/{args.total_steps} | R={mean_r:.4f} "
                f"kl={kl_acc:.4f} clip={clip_acc:.1%} gn={gnorm:.3f} "
                f"({t_gen:.1f}s gen / {dt:.1f}s tot)",
                flush=True,
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.total_steps):
            _save_adapter_state(model, args.output_dir / f"step_{step:04d}_adapter", rec)
            model.eval()
            _set_use_cache(model, True)
            dev_summary = evaluate_suite(
                model,
                tokenizer,
                benchmarks_data,
                bench_keys=dev_keys,
                max_samples=args.dev_samples,
                batch_size=args.eval_batch_size,
                max_new_tokens=160,
            )
            dev_summary["model"] = f"{args.model}@spv2-step{step}"
            dev_summary["split"] = "dev"
            (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                json.dumps(dev_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            cur_all = float(dev_summary["mean_chrfpp_all"])
            if args.direction_mode == "to_nah":
                cur_metric = float(dev_summary["mean_chrfpp_to_nah"])
            elif args.direction_mode == "from_nah":
                cur_metric = float(dev_summary["mean_chrfpp_from_nah"])
            else:
                cur_metric = cur_all
            am = dev_summary["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
            print(
                f"[sp-v2] FULL DEV step {step}: ALL={cur_all} | "
                f"->NAH={dev_summary['mean_chrfpp_to_nah']} "
                f"(INALI={dev_summary['mean_chrfpp_to_nah_inali']}) | "
                f"NAH->={dev_summary['mean_chrfpp_from_nah']} | AMNLP={am}",
                flush=True,
            )
            if cur_metric > best_dev_all:
                best_dev_all = cur_metric
                _save_adapter_state(model, args.output_dir / "best_dev_adapter", rec)
                best_merged = args.output_dir / "best_dev_merged"
                _export_merged_copy(model, tokenizer, args.model, best_merged)
                print(
                    f"[sp-v2] NEW BEST ({args.direction_mode}={cur_metric}) -> {best_merged}",
                    flush=True,
                )

    print(
        f"[sp-v2] ALL DONE in {(time.time() - t0) / 60.0:.2f} min | best_dev={best_dev_all}",
        flush=True,
    )


if __name__ == "__main__":
    main()
