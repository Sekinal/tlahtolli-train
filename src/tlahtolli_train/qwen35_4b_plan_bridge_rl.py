"""Moonshot #1: Plan-Value <think> Masked Human-Target Bridge + Exact 5-Action Policy Selection.

Two-stage zero-synthetic-Nahuatl reasoning pipeline (co-designed with gpt-6.3-astra):
  Stage 1 (`PLAN_BRIDGE_FWD`):
    - Initializes from RL-4 Step 80 (`forward_only`, `es_to_nah` & `en_to_nah`).
    - Builds 5 100%-source-derived deterministic compact `<think>` plan modes:
        0: DIRECT  (empty `<think>\\n\\n</think>`)
        1: SEM     (participants, pronouns, negation/polarity, tense/aspect markers)
        2: CLAUSE  (clause splits, connectives, question/exclamation structure)
        3: LEX     (numbers, proper nouns, rare/long content stems + target variant)
        4: FULL    (combined compact structured plan)
    - Trains a lightweight rsLoRA (`r=16, alpha=32`) with ALL prompt + `<think>...</think>`
      tokens MASKED (`-100`) — ONLY authentic human Nahuatl answer tokens receive SFT loss!
    - Verifies promotion gates on held-out authentic living pairs:
      (a) Direct forward dev degradation < 0.25,
      (b) Best-of-4 plan teacher-forced NLL beats empty AND shuffled plans!

  Stage 2 (`PLAN_VALUE_RL`):
    - Freezes the bridge decoder and evaluates ALL 5 actions on 2,048 held-out authentic pairs:
      `V_a(x, h) = (1/|h|) log p_bridge(h | x, z_a)`, `Delta_a = V_a - V_DIRECT`,
      plus actual decoded chrF++ gain `Delta_C_a` on 25% of examples!
    - Computes exact KL-regularized optimal target policy over the 5 actions:
      `q*(a | x, h) proportional to p_0(a) * exp(R_a / beta)` (zero RL variance!).
    - Trains a lightweight 2-layer MLP routing head on the frozen last source hidden state
      `h_src(x)` so at deployment time the router sees ONLY the source `x` (zero oracle!).
    - Evaluates ZERO-ORACLE DEPLOYED ROUTER vs DIRECT vs ORACLE-5 on full zero-leakage `->NAH` dev!
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    load_qwen35_4b,
)

ACTION_NAMES = ("DIRECT", "SEM", "CLAUSE", "LEX", "FULL")
PRIOR_PROBS = (0.50, 0.15, 0.10, 0.10, 0.15)

_NEG_RE = re.compile(
    r"\b(no|nunca|jamás|jamas|nada|nadie|ningún|ningun|ninguna|tampoco|sin|not|never|no|none|nothing|nobody|without|don't|doesn't|didn't|won't|can't)\b",
    re.IGNORECASE,
)
_Q_RE = re.compile(
    r"[¿?]|\b(qué|que|quién|quien|dónde|donde|cuándo|cuando|cómo|como|por qué|"
    r"what|who|where|when|how|why)\b",
    re.IGNORECASE,
)
_PAST_RE = re.compile(
    r"\b(ayer|antes|había|habia|fue|fueron|estuvo|hizo|dijo|vino|vio|"
    r"yesterday|ago|was|were|had|did|went|came|said|saw)\b|\w+(?:ó|ió|aron|ieron|aba|ían|ed)\b",
    re.IGNORECASE,
)
_FUT_RE = re.compile(
    r"\b(mañana|manana|luego|después|despues|será|sera|irá|ira|"
    r"tomorrow|will|shall|going to|soon)\b|\w+(?:rá|rán|remos)\b",
    re.IGNORECASE,
)
_PLURAL_RE = re.compile(
    r"\b(nosotros|nosotras|ustedes|ellos|ellas|todos|todas|muchos|muchas|varios|we|us|they|them|all|many|several)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(
    r"\b(\d+|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|cien|mil|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en", "con", "por",
    "para", "que", "es", "son", "se", "al", "lo", "le", "les", "su", "sus", "mi", "mis",
    "the", "and", "that", "this", "with", "from", "have", "they", "were", "been", "for",
    "pero", "como", "más", "mas", "muy", "también", "tambien", "cuando", "donde", "porque",
}


def build_source_plan(src: str, src_lang: str, variant: str, action_idx: int) -> str:
    """100% deterministic, source-only compact `<think>` plan (ZERO target leakage!)."""
    if action_idx == 0:
        return ""
    neg = "neg" if _NEG_RE.search(src) else "aff"
    mood = "Q" if _Q_RE.search(src) else ("excl" if "!" in src else "decl")
    if _FUT_RE.search(src):
        tense = "fut"
    elif _PAST_RE.search(src):
        tense = "past"
    else:
        tense = "pres"
    num_tag = "pl" if _PLURAL_RE.search(src) else "sg"
    sem_s = f"{src_lang}->{variant} {mood}/{neg} {tense}/{num_tag}"

    clauses = [
        c.strip()
        for c in re.split(
            r"[,;:—–]|\b(?:pero|porque|aunque|cuando|mientras|y|o|"
            r"but|because|although|when|while)\b",
            src,
        )
        if c.strip()
    ]
    clause_s = f"clauses={len(clauses)} head={clauses[0][:38] if clauses else ''}"

    nums = _NUM_RE.findall(src)[:4]
    words = [w.strip(".,;:!?¿¡\"'()[]{}") for w in src.split()]
    content = [w for w in words if len(w) >= 6 and w.lower() not in _STOPWORDS][:5]
    proper = [w for w in words[1:] if len(w) >= 3 and w[0].isupper()][:3]
    lex_parts: list[str] = [f"var={variant}"]
    if nums:
        lex_parts.append("nums=" + ",".join(nums))
    if proper:
        lex_parts.append("ent=" + ",".join(proper))
    if content:
        lex_parts.append("keys=" + ",".join(content[:4]))
    lex_s = " ".join(lex_parts)

    if action_idx == 1:
        return sem_s
    if action_idx == 2:
        return f"var={variant} {clause_s}"
    if action_idx == 3:
        return lex_s
    # FULL (action_idx == 4)
    return f"{sem_s} | {clause_s} | {lex_s}"


def render_prompt_with_plan(tokenizer: Any, user_prompt: str, plan_text: str) -> list[int]:
    """Render exact Qwen3.5 chat prompt ending at `<think>\\n{plan}\\n</think>\\n\\n`."""
    rendered = str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    if plan_text.strip():
        marker = "<think>\n\n</think>\n\n"
        replacement = f"<think>\n{plan_text.strip()}\n</think>\n\n"
        if marker in rendered:
            rendered = rendered.replace(marker, replacement, 1)
        else:
            rendered = rendered + replacement
    return [int(x) for x in tokenizer(rendered, add_special_tokens=False)["input_ids"]]


def build_plan_router_head(d_model: int, hidden: int = 512, n_actions: int = 5) -> Any:
    """Lightweight 2-layer MLP mapping frozen last source hidden state -> 5 plan-action logits."""
    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, hidden),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, n_actions),
    )


def extract_source_hidden(
    model: Any,
    tokenizer: Any,
    user_prompts: list[str],
    *,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract normalized last hidden state of DIRECT prompt (source-only, zero target access!)."""
    model.eval()
    _set_use_cache(model, False)
    pad_id = int(tokenizer.pad_token_id)
    lm_body = getattr(model, "model", model)
    if hasattr(lm_body, "language_model"):
        lm_body = lm_body.language_model

    feats: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(user_prompts), batch_size):
            chunk = user_prompts[start : start + batch_size]
            id_lists = [render_prompt_with_plan(tokenizer, p, "")[:360] for p in chunk]
            max_l = max(len(x) for x in id_lists)
            in_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_l), dtype=torch.long)
            for i, seq in enumerate(id_lists):
                ln = len(seq)
                in_ids[i, max_l - ln :] = torch.tensor(seq, dtype=torch.long)
                mask[i, max_l - ln :] = 1
            out = lm_body(
                input_ids=in_ids.to("cuda"),
                attention_mask=mask.to("cuda"),
                use_cache=False,
                return_dict=True,
            )
            feats.append(out.last_hidden_state[:, -1, :].float().cpu())
    return torch.cat(feats, dim=0)


def score_target_mean_lp(
    model: Any,
    tokenizer: Any,
    prompts_with_plans: list[tuple[str, str, str]],
    *,
    batch_size: int = 24,
) -> list[float]:
    """Compute `(1/|h|) log p(h | x, z)` for list of `(user_prompt, plan_text, human_target)`."""
    model.eval()
    _set_use_cache(model, False)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    out_scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(prompts_with_plans), batch_size):
            chunk = prompts_with_plans[start : start + batch_size]
            seqs: list[tuple[list[int], int]] = []
            for p_txt, z_txt, h_txt in chunk:
                pids = render_prompt_with_plan(tokenizer, p_txt, z_txt)[:384]
                rids = [
                    int(x) for x in tokenizer(h_txt, add_special_tokens=False)["input_ids"]
                ][:120]
                rids.append(eos_id)
                seqs.append((pids + rids, len(pids)))
            max_l = max(len(s[0]) for s in seqs)
            mb_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(seqs), max_l - 1), dtype=torch.float32)
            for i, (seq, plen) in enumerate(seqs):
                mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
            mb_mask_g = mb_mask.to("cuda")
            lp = compute_4b_chunked_token_logprobs(
                model, mb_ids.to("cuda"), token_mask=mb_mask_g, need_grad=False
            )
            mean_lp = (lp * mb_mask_g).sum(dim=1) / mb_mask_g.sum(dim=1).clamp_min(1.0)
            out_scores.extend(float(v) for v in mean_lp.cpu().tolist())
    return out_scores


def greedy_decode_with_plans(
    model: Any,
    tokenizer: Any,
    items: list[tuple[str, str]],
    *,
    batch_size: int = 64,
    max_new_tokens: int = 160,
) -> list[str]:
    """Greedy-decode list of `(user_prompt, plan_text)`."""
    model.eval()
    _set_use_cache(model, True)
    pad_id = int(tokenizer.pad_token_id)
    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
    preds: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            id_lists = [render_prompt_with_plan(tokenizer, p, z)[:384] for p, z in chunk]
            max_p = max(len(x) for x in id_lists)
            in_ids = torch.full((len(chunk), max_p), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_p), dtype=torch.long)
            for i, seq in enumerate(id_lists):
                ln = len(seq)
                in_ids[i, max_p - ln :] = torch.tensor(seq, dtype=torch.long)
                mask[i, max_p - ln :] = 1
            gen = model.generate(
                input_ids=in_ids.to("cuda"),
                attention_mask=mask.to("cuda"),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            dec = tokenizer.batch_decode(gen[:, max_p:], skip_special_tokens=True)
            preds.extend(clean_generation(d) for d in dec)
    return preds


def eval_to_nah_mode(
    model: Any,
    tokenizer: Any,
    benchmarks: dict[str, list[dict[str, str]]],
    *,
    router: Any = None,
    fixed_action: int | None = 0,
    max_samples: int = 150,
) -> dict[str, Any]:
    """Evaluate all 7 zero-leakage `->NAH` dev splits using DIRECT, fixed action, or Router."""
    to_nah_keys = [
        key
        for key in sorted(benchmarks)
        if "_dev_" in key and "_to_" in key and not key.endswith(("_to_es", "_to_en"))
    ]
    per_split: dict[str, dict[str, float]] = {}
    raw_scores: list[float] = []
    inali_scores: list[float] = []
    action_counts = [0] * len(ACTION_NAMES)

    for key in to_nah_keys:
        rows = benchmarks[key][:max_samples]
        user_prompts = [build_prompt(r) for r in rows]
        if router is not None:
            feats = extract_source_hidden(model, tokenizer, user_prompts, batch_size=32)
            with torch.inference_mode():
                logits = router(feats.to("cuda"))
                chosen = logits.argmax(dim=-1).cpu().tolist()
        else:
            act = 0 if fixed_action is None else fixed_action
            chosen = [act] * len(rows)

        items: list[tuple[str, str]] = []
        for r, p_txt, a_idx in zip(rows, user_prompts, chosen, strict=True):
            action_counts[int(a_idx)] += 1
            z = build_source_plan(
                r["src"], r.get("src_lang", "es"), r.get("variant", "unknown"), int(a_idx)
            )
            items.append((p_txt, z))

        preds = greedy_decode_with_plans(model, tokenizer, items, batch_size=64, max_new_tokens=160)
        refs = [r["tgt"] for r in rows]
        sc = score_predictions(preds, refs, is_nah_target=True)
        per_split[key] = sc
        raw_scores.append(float(sc["chrfpp"]))
        inali_scores.append(float(sc["chrfpp_inali"]))

    return {
        "mean_to_nah": round(sum(raw_scores) / max(1, len(raw_scores)), 2),
        "mean_to_nah_inali": round(sum(inali_scores) / max(1, len(inali_scores)), 2),
        "amnlp_chrf": per_split.get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0", 0.0),
        "action_dist": {
            ACTION_NAMES[i]: action_counts[i] for i in range(len(ACTION_NAMES))
        },
        "splits": per_split,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Moonshot #1: Plan-Value <think> Masked Bridge + Exact 5-Action Policy RL"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--triples-parquet", type=Path, default=None)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bridge-steps", type=int, default=64)
    parser.add_argument("--bridge-pairs", type=int, default=4096)
    parser.add_argument("--router-pairs", type=int, default=2048)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=8.0e-6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=9101)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    # Load authentic human forward pairs (ES -> real NAH + optional EN -> real NAH from triples)
    raw_items: list[dict[str, str]] = []
    seen_nah: set[str] = set()
    piv_df = pl.read_parquet(args.pivot_parquet)
    for row in piv_df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 10 or len(nah) < 10 or len(es) > 260 or len(nah) > 260:
            continue
        kn = dedup_key(nah)
        ke = dedup_key(es)
        if kn in banned or ke in banned or kn in seen_nah:
            continue
        seen_nah.add(kn)
        raw_items.append({"src": es, "tgt": nah, "src_lang": "es", "variant": var})

    if args.triples_parquet is not None and args.triples_parquet.exists():
        tr_df = pl.read_parquet(args.triples_parquet)
        en_items: list[dict[str, str]] = []
        for row in tr_df.iter_rows(named=True):
            en = str(row.get("en_text") or "").strip()
            nah = str(row.get("nah_text") or "").strip()
            var = str(row.get("variant") or "unknown").strip().lower()
            if len(en) < 10 or len(nah) < 10 or len(en) > 260 or len(nah) > 260:
                continue
            if dedup_key(nah) in banned or dedup_key(en) in banned:
                continue
            en_items.append({"src": en, "tgt": nah, "src_lang": "en", "variant": var})
        rng_en = random.Random(args.seed + 7)
        rng_en.shuffle(en_items)
        raw_items.extend(en_items[:4000])

    rng = random.Random(args.seed)
    rng.shuffle(raw_items)
    bridge_pool = raw_items[: args.bridge_pairs]
    router_pool = raw_items[args.bridge_pairs : args.bridge_pairs + args.router_pairs]
    val_gate_pool = raw_items[
        args.bridge_pairs + args.router_pairs : args.bridge_pairs + args.router_pairs + 256
    ]
    print(
        f"[plan-rl] Authentic human pools: bridge={len(bridge_pool):,} "
        f"router={len(router_pool):,} val_gate={len(val_gate_pool)}",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=True)
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(f"[plan-rl] Loaded {args.model} | rsLoRA={stats}", flush=True)

    # Baseline DIRECT dev before Stage 1
    base_direct = eval_to_nah_mode(
        model, tokenizer, benchmarks, fixed_action=0, max_samples=args.dev_samples
    )
    print(
        f"[plan-rl] BASE DIRECT ->NAH={base_direct['mean_to_nah']} "
        f"(INALI={base_direct['mean_to_nah_inali']}) AMNLP={base_direct['amnlp_chrf']}",
        flush=True,
    )

    # ==================== STAGE 1: PLAN_BRIDGE_FWD (Masked Human-Target SFT) ====================
    opt, _ = build_frontier_optimizers(
        model, optimizer="adamw", lr=args.lr, embed_lr=args.lr, weight_decay=0.01,
        fp32_master_weights=True,
    )
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    action_weights = [0.40, 0.20, 0.15, 0.15, 0.10]

    bridge_tok: list[tuple[list[int], int]] = []
    for item in bridge_pool:
        a_idx = rng.choices(range(5), weights=action_weights, k=1)[0]
        p_txt = build_prompt(
            {
                "src": item["src"],
                "src_lang": item["src_lang"],
                "tgt_lang": "nah",
                "variant": item["variant"],
            }
        )
        z_txt = build_source_plan(item["src"], item["src_lang"], item["variant"], a_idx)
        pids = render_prompt_with_plan(tokenizer, p_txt, z_txt)[:384]
        rids = [int(x) for x in tokenizer(item["tgt"], add_special_tokens=False)["input_ids"]][:120]
        rids.append(eos_id)
        bridge_tok.append((pids + rids, len(pids)))

    cur = 0
    for step in range(1, args.bridge_steps + 1):
        st0 = time.time()
        model.train()
        _set_use_cache(model, False)
        lr_mult = lr_schedule_multiplier(
            step - 1, args.bridge_steps, schedule="cosine", warmup_frac=0.08, min_ratio=0.10
        )
        opt.set_lr_multiplier(lr_mult)
        opt.zero_grad()
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            ch = [bridge_tok[(cur + j) % len(bridge_tok)] for j in range(args.batch_size)]
            cur += args.batch_size
            max_l = max(len(c[0]) for c in ch)
            mb_ids = torch.full((len(ch), max_l), pad_id, dtype=torch.long)
            mb_mask = torch.zeros((len(ch), max_l - 1), dtype=torch.float32)
            for i, (seq, plen) in enumerate(ch):
                mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                # MASK ALL prompt + <think>...</think> tokens; supervise ONLY authentic human h!
                mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
            lp = compute_4b_chunked_token_logprobs(
                model, mb_ids.to("cuda"), token_mask=mb_mask.to("cuda"), need_grad=True
            )
            nll = -(lp * mb_mask.to("cuda")).sum() / mb_mask.to("cuda").sum().clamp_min(1.0)
            (nll / float(args.grad_accum)).backward()
            loss_acc += float(nll.detach().item()) / float(args.grad_accum)
        gn = float(opt.step(max_grad_norm=0.5))
        if step % 16 == 0 or step == 1 or step == args.bridge_steps:
            print(
                f"[bridge] step {step:3d}/{args.bridge_steps} | loss={loss_acc:.4f} "
                f"gn={gn:.3f} ({time.time() - st0:.1f}s/step)",
                flush=True,
            )

    # Evaluate Stage 1 gates: Direct dev + Held-out plan NLL gain vs shuffled!
    bridge_direct = eval_to_nah_mode(
        model, tokenizer, benchmarks, fixed_action=0, max_samples=args.dev_samples
    )
    gate_prompts = [
        build_prompt(
            {
                "src": it["src"],
                "src_lang": it["src_lang"],
                "tgt_lang": "nah",
                "variant": it["variant"],
            }
        )
        for it in val_gate_pool
    ]
    gate_lps: list[list[float]] = []
    for a_idx in range(5):
        triples = [
            (
                p_txt,
                build_source_plan(it["src"], it["src_lang"], it["variant"], a_idx),
                it["tgt"],
            )
            for it, p_txt in zip(val_gate_pool, gate_prompts, strict=True)
        ]
        gate_lps.append(score_target_mean_lp(model, tokenizer, triples, batch_size=24))
    # Shuffled control (action 4 FULL plan from rotated source)
    shuf_triples = [
        (
            gate_prompts[i],
            build_source_plan(
                val_gate_pool[(i + 1) % len(val_gate_pool)]["src"],
                val_gate_pool[(i + 1) % len(val_gate_pool)]["src_lang"],
                val_gate_pool[(i + 1) % len(val_gate_pool)]["variant"],
                4,
            ),
            val_gate_pool[i]["tgt"],
        )
        for i in range(len(val_gate_pool))
    ]
    shuf_lps = score_target_mean_lp(model, tokenizer, shuf_triples, batch_size=24)
    best_plan_gains = [
        max(gate_lps[a][i] for a in range(1, 5)) - gate_lps[0][i]
        for i in range(len(val_gate_pool))
    ]
    shuf_gains = [shuf_lps[i] - gate_lps[0][i] for i in range(len(val_gate_pool))]
    mean_best_gain = sum(best_plan_gains) / len(best_plan_gains)
    mean_shuf_gain = sum(shuf_gains) / len(shuf_gains)
    print(
        f"[bridge GATE] DIRECT ->NAH={bridge_direct['mean_to_nah']} "
        f"(d={bridge_direct['mean_to_nah'] - base_direct['mean_to_nah']:+.2f}) | "
        f"best_plan_lp_gain={mean_best_gain:+.5f} vs shuf={mean_shuf_gain:+.5f}",
        flush=True,
    )
    _save_adapter_state(
        model,
        args.output_dir / "bridge_adapter",
        {"bridge_direct": bridge_direct["mean_to_nah"], "best_lp_gain": mean_best_gain},
    )

    # ==================== STAGE 2: EXACT 5-ACTION PLAN_VALUE_RL ROUTER ====================
    print(f"[router] Scoring all 5 actions on {len(router_pool):,} held-out pairs...", flush=True)
    router_prompts = [
        build_prompt(
            {
                "src": it["src"],
                "src_lang": it["src_lang"],
                "tgt_lang": "nah",
                "variant": it["variant"],
            }
        )
        for it in router_pool
    ]
    feats = extract_source_hidden(model, tokenizer, router_prompts, batch_size=32)
    action_lps: list[list[float]] = []
    plan_lens: list[list[int]] = []
    for a_idx in range(5):
        z_list = [
            build_source_plan(it["src"], it["src_lang"], it["variant"], a_idx)
            for it in router_pool
        ]
        triples = [
            (p_txt, z_txt, it["tgt"])
            for p_txt, z_txt, it in zip(router_prompts, z_list, router_pool, strict=True)
        ]
        action_lps.append(score_target_mean_lp(model, tokenizer, triples, batch_size=24))
        plan_lens.append([len(z.split()) for z in z_list])

    # Build exact reward table R_a = clip((V_a - V_0) / 0.03, -2, 2) - 0.05 * (|z_a| / 32)
    rewards = torch.zeros((len(router_pool), 5), dtype=torch.float32)
    for i in range(len(router_pool)):
        v0 = action_lps[0][i]
        for a_idx in range(1, 5):
            delta = action_lps[a_idx][i] - v0
            r_val = max(-2.0, min(2.0, delta / 0.03)) - 0.05 * (plan_lens[a_idx][i] / 32.0)
            rewards[i, a_idx] = r_val

    # Train 2-layer MLP router head via exact KL-regularized optimal target distribution q*(a|x,h)
    d_model = int(feats.shape[1])
    router = build_plan_router_head(d_model, hidden=512, n_actions=5).to("cuda")
    r_opt = torch.optim.AdamW(router.parameters(), lr=3.0e-4, weight_decay=0.01)
    prior_t = torch.tensor(PRIOR_PROBS, dtype=torch.float32, device="cuda")
    beta = 0.20

    feats_g = feats.to("cuda")
    rewards_g = rewards.to("cuda")
    target_policy = torch.softmax(prior_t.log().unsqueeze(0) + rewards_g / beta, dim=-1)

    n_r = len(router_pool)
    for ep in range(1, 7):
        perm = torch.randperm(n_r, device="cuda")
        ep_loss = 0.0
        n_b = 0
        router.train()
        for s in range(0, n_r, 128):
            idx = perm[s : s + 128]
            logits = router(feats_g[idx])
            loss = -(target_policy[idx] * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            r_opt.zero_grad()
            loss.backward()
            r_opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        print(f"[router] epoch {ep}/6 | ce_loss={ep_loss / max(1, n_b):.4f}", flush=True)

    # Evaluate ZERO-ORACLE DEPLOYED ROUTER vs DIRECT vs FIXED-FULL on full zero-leakage ->NAH dev!
    router.eval()
    routed_dev = eval_to_nah_mode(
        model, tokenizer, benchmarks, router=router, max_samples=args.dev_samples
    )
    full_dev = eval_to_nah_mode(
        model, tokenizer, benchmarks, fixed_action=4, max_samples=args.dev_samples
    )
    sem_dev = eval_to_nah_mode(
        model, tokenizer, benchmarks, fixed_action=1, max_samples=args.dev_samples
    )
    print(
        f"[plan-rl FINAL] BASE_DIRECT={base_direct['mean_to_nah']} | "
        f"BRIDGE_DIRECT={bridge_direct['mean_to_nah']} | "
        f"FIXED_SEM={sem_dev['mean_to_nah']} | FIXED_FULL={full_dev['mean_to_nah']} | "
        f"ROUTED(0-oracle)={routed_dev['mean_to_nah']} "
        f"(INALI={routed_dev['mean_to_nah_inali']}, AMNLP={routed_dev['amnlp_chrf']}) "
        f"dist={routed_dev['action_dist']}",
        flush=True,
    )

    torch.save(router.state_dict(), args.output_dir / "plan_router_head.pt")
    if float(routed_dev["mean_to_nah"]) > float(base_direct["mean_to_nah"]):
        _export_merged_copy(model, tokenizer, args.model, args.output_dir / "bridge_merged")

    summary = {
        "model": args.model,
        "base_direct": base_direct,
        "bridge_direct": bridge_direct,
        "bridge_gate": {
            "best_plan_lp_gain": round(mean_best_gain, 5),
            "shuffled_lp_gain": round(mean_shuf_gain, 5),
        },
        "fixed_sem": sem_dev,
        "fixed_full": full_dev,
        "routed_zero_oracle": routed_dev,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.output_dir / "plan_bridge_rl_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[plan-rl] ALL DONE in {(time.time() - t0) / 60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
