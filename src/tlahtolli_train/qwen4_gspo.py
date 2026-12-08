"""Stage 3: Hyper-Efficient MoE GSPO RL (`qwen4_moe`) for Nahuatl & Pipil MT on 1× B300.

Frontier MoE RL architecture (Qwen4 GSPO + Dr.GRPO + DAPO Dynamic Sampling + GLM-5 Routing Freeze):
  1. Merges the Stage-2 SFT delta into the base `Qwen4MoeForCausalLM` and attaches a fresh
     lightweight RL rsLoRA (`r_dense=32, r_expert=8`, ~360M params) with **100% Frozen MoE
     Routers & Frozen Embeddings/LM-Head** (eliminates MoE expert-flip collapse and gives
     zero-memory, zero-copy exact π_ref logprobs via `disable_qwen4_rslora(model)`!).
  2. Batched parallel rollout generation (`B_prompts × G=8` sequences in a single GPU call,
     left-padded under `torch.inference_mode()` with `use_cache=True` and multi-EOS stop IDs).
  3. DAPO Dynamic Filtering skips zero-variance prompt groups (`std(R) < min_reward_std`) before
     computing reference logprobs or backward gradients.
  4. Sequence-level geometric mean importance ratio `s_i(θ)` (exact GSPO) with asymmetric
     Clip-Higher (`eps_low=3e-4, eps_high=5e-4`), Dr.GRPO unbiased advantage `A_i = R_i - mean(R)`
     (no std distortion, no length bias), and unbiased Schulman k3 KL penalty against Stage-2 SFT.
  5. Checkpointed chunked 248k-vocab log-softmax + right-padded `attention_mask=None` backward
     (0 NaNs in Qwen4 QSA backward, <2 GB logits VRAM) + FP32 master weights + periodic best/latest
     checkpointing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import clean_generation, evaluate_suite
from tlahtolli_train.orthography import dedup_key, to_inali_norm
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    disable_qwen4_rslora,
    encode_qwen4_eval_prompt,
    load_qwen4_delta_checkpoint,
    load_qwen4_text_lm,
    merge_qwen4_moe_rslora,
    save_qwen4_delta_checkpoint,
)

# High-frequency source-language function words that should NOT leak into Nahuatl outputs.
_ES_FUNC_WORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "una",
        "unos",
        "unas",
        "del",
        "para",
        "porque",
        "pero",
        "muy",
        "también",
        "tambien",
        "cuando",
        "donde",
        "sobre",
        "entre",
        "hacia",
        "desde",
        "ellos",
        "ellas",
        "nosotros",
        "ustedes",
    }
)
_EN_FUNC_WORDS = frozenset(
    {
        "the",
        "and",
        "that",
        "with",
        "from",
        "this",
        "they",
        "have",
        "will",
        "would",
        "there",
        "their",
        "about",
        "which",
        "when",
        "where",
        "because",
        "should",
        "could",
    }
)
_PREAMBLE_RE = re.compile(
    r"^(traducción|traduccion|translation|respuesta|answer|aquí|aqui|here is)\s*[:\-]",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-zÁÉÍÓÚáéíóúÑñĀĒĪŌŪāēīōū']+")
_T_DIALECT_VARIANTS = frozenset({"azz", "ppl", "nhx", "nhp", "ncl"})


@dataclass(frozen=True, slots=True)
class RLPromptItem:
    prompt_text: str
    src_text: str
    reference: str
    src_lang: str
    tgt_lang: str
    variant: str
    source_name: str


def _alpha_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _norm_cmp(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", to_inali_norm(word))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def compute_translation_reward(
    raw_completion: str,
    *,
    src_text: str,
    reference: str,
    src_lang: str,
    tgt_lang: str,
    variant: str,
) -> dict[str, float]:
    """Composite verifiable reward in `[0.0, 1.0]` for MT quality, anti-copy, and orthography."""
    import sacrebleu

    pred = clean_generation(raw_completion)
    if not pred:
        return {
            "total": 0.0,
            "chrfpp": 0.0,
            "bridge": 0.0,
            "purity": 0.0,
            "format": 0.0,
        }

    # 1. Exact sentence-level chrF++ (0.45): drives exact target orthography & phrasing
    chrfpp = float(sacrebleu.sentence_chrf(pred, [reference], word_order=2).score) / 100.0

    # 2. Morphological / orthography bridge (0.25)
    if tgt_lang == "nah":
        p_norm = to_inali_norm(pred)
        r_norm = to_inali_norm(reference)
        bridge = float(sacrebleu.sentence_chrf(p_norm, [r_norm], word_order=2).score) / 100.0
    else:
        bridge = float(sacrebleu.sentence_chrf(pred, [reference], word_order=0).score) / 100.0

    # 3. Anti-untranslated-copy & dialect-purity reward (0.15)
    pred_words = _alpha_words(pred)
    ref_word_set = set(_alpha_words(reference))
    src_words = _alpha_words(src_text)
    purity = 1.0

    if src_lang == "nah" and tgt_lang in ("es", "en"):
        # Directly penalize copying long untranslated Nahuatl compounds (e.g. ajacatlakatl)
        # that do NOT legitimately appear in the human reference!
        ref_norm_set = {_norm_cmp(w) for w in ref_word_set}
        long_src = {w for w in src_words if len(w) >= 6 and _norm_cmp(w) not in ref_norm_set}
        if long_src:
            pred_norm_set = {_norm_cmp(w) for w in pred_words}
            leaked = sum(1 for w in long_src if _norm_cmp(w) in pred_norm_set)
            leak_frac = leaked / float(len(long_src))
            purity = max(0.0, 1.0 - 1.2 * leak_frac)
    elif tgt_lang == "nah":
        bad_fn = _ES_FUNC_WORDS if src_lang == "es" else _EN_FUNC_WORDS
        # Only penalize function words that aren't present in the human reference
        leaked_fn = sum(1 for w in pred_words if w in bad_fn and w not in ref_word_set)
        fn_frac = leaked_fn / float(max(1, len(pred_words)))
        purity -= min(0.75, 2.5 * fn_frac)

        # Dialect purity: penalize `-tl` absolutive leakage in pure `t`-dialects (azz / ppl)
        if variant in _T_DIALECT_VARIANTS and pred_words:
            tl_hits = sum(1 for w in pred_words if w.endswith("tl") and w not in ref_word_set)
            if tl_hits > 0:
                purity -= min(0.5, 0.25 * tl_hits)
        purity = max(0.0, purity)

    # 4. Format, anti-repetition & healthy length-ratio guard (0.15)
    fmt = 1.0
    if "<think>" in raw_completion or "\n" in raw_completion.strip() or _PREAMBLE_RE.match(pred):
        fmt -= 0.45

    p_len = max(1, len(pred_words))
    r_len = max(1, len(_alpha_words(reference)))
    ratio = p_len / float(r_len)
    if ratio < 0.45 or ratio > 2.2:
        fmt -= 0.55
    elif ratio < 0.65 or ratio > 1.6:
        fmt -= 0.20

    if len(pred_words) >= 4:
        max_run = 1
        cur_run = 1
        for prev_w, cur_w in itertools.pairwise(pred_words):
            if cur_w == prev_w:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        if max_run >= 3:
            fmt -= 0.65
        else:
            bigrams = list(itertools.pairwise(pred_words))
            uniq_bi = len(set(bigrams)) / float(max(1, len(bigrams)))
            most_common = Counter(pred_words).most_common(1)[0][1]
            if most_common >= max(4, int(len(pred_words) * 0.45)) or uniq_bi < 0.6:
                fmt -= 0.45
    fmt = max(0.0, fmt)

    total = 0.45 * chrfpp + 0.25 * bridge + 0.15 * purity + 0.15 * fmt
    return {
        "total": float(max(0.0, min(1.0, total))),
        "chrfpp": chrfpp,
        "bridge": bridge,
        "purity": purity,
        "format": fmt,
    }


def compute_dr_grpo_advantages(
    rewards: list[float],
    group_size: int,
    *,
    min_reward_std: float = 0.01,
) -> tuple[list[float], list[bool]]:
    """Dr.GRPO unbiased advantages (`R_i - mean(R_group)`) + DAPO dynamic zero-variance mask."""
    if len(rewards) % group_size != 0:
        msg = f"rewards len ({len(rewards)}) must be divisible by group_size ({group_size})"
        raise ValueError(msg)

    advantages: list[float] = []
    keep_mask: list[bool] = []
    for i in range(0, len(rewards), group_size):
        grp = rewards[i : i + group_size]
        mean_r = sum(grp) / float(group_size)
        var_r = sum((r - mean_r) ** 2 for r in grp) / float(group_size)
        std_r = math.sqrt(var_r)
        keep = std_r >= min_reward_std
        for r in grp:
            advantages.append(r - mean_r)
            keep_mask.append(keep)
    return advantages, keep_mask


def compute_gspo_sequence_loss(
    cur_tok_logp: Any,
    old_tok_logp: Any,
    ref_tok_logp: Any,
    comp_mask: Any,
    advantages: Any,
    *,
    eps_low: float = 3e-4,
    eps_high: float = 5e-4,
    beta_kl: float = 0.02,
) -> tuple[Any, dict[str, float]]:
    """Exact Qwen4 GSPO sequence-level clipped surrogate + unbiased Schulman k3 KL penalty.

    Args:
        cur_tok_logp: `(B, T)` differentiable log π_θ(y_t | x, y_<t).
        old_tok_logp: `(B, T)` detached log π_old(y_t | x, y_<t).
        ref_tok_logp: `(B, T)` detached log π_ref(y_t | x, y_<t).
        comp_mask: `(B, T)` float mask (`1.0` on completion tokens, `0.0` on prompt/pad).
        advantages: `(B,)` Dr.GRPO advantages.
    """
    import torch

    mask_f = comp_mask.float()
    seq_lens = mask_f.sum(dim=-1).clamp_min(1.0)

    # Sequence-level geometric mean log-ratio: (1 / |y_i|) * sum_t (log π_θ - log π_old)
    tok_log_ratio = (cur_tok_logp - old_tok_logp) * mask_f
    seq_log_ratio = (tok_log_ratio.sum(dim=-1) / seq_lens).clamp(-10.0, 10.0)
    seq_ratio = torch.exp(seq_log_ratio)
    clipped_ratio = torch.clamp(seq_ratio, 1.0 - eps_low, 1.0 + eps_high)

    adv = advantages.float()
    surr1 = seq_ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss = -torch.minimum(surr1, surr2).mean()

    # Unbiased Schulman k3 KL estimator against Stage-2 SFT π_ref: exp(d) - d - 1 >= 0
    ref_diff = (ref_tok_logp - cur_tok_logp).clamp(-10.0, 10.0)
    tok_kl = (torch.exp(ref_diff) - ref_diff - 1.0) * mask_f
    seq_kl = tok_kl.sum(dim=-1) / seq_lens
    kl_mean = seq_kl.mean()

    total_loss = pg_loss + float(beta_kl) * kl_mean
    with torch.no_grad():
        clipped = ((seq_ratio < (1.0 - eps_low)) | (seq_ratio > (1.0 + eps_high))).float().mean()
        stats = {
            "pg_loss": float(pg_loss.item()),
            "kl_mean": float(kl_mean.item()),
            "ratio_mean": float(seq_ratio.mean().item()),
            "clip_frac": float(clipped.item()),
        }
    return total_loss, stats


def compute_chunked_token_logprobs(
    model: Any,
    input_ids: Any,
    *,
    chunk_tokens: int = 1024,
    need_grad: bool = True,
) -> Any:
    """Compute exact per-token log-probabilities `(B, T-1)` without `[B, T, 248320]` FP32 OOM.

    Expects RIGHT-padded `input_ids` with `attention_mask=None` (causal attention guarantees valid
    tokens never attend to trailing pads AND eliminates Qwen4 QSA backward NaN on masked pad rows).
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    backbone = getattr(model, "model", model)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        msg = "Model has no `lm_head` attribute!"
        raise RuntimeError(msg)

    out = backbone(
        input_ids=input_ids,
        attention_mask=None,
        use_cache=False,
        output_router_logits=False,
        return_dict=True,
    )
    hidden = out.last_hidden_state[:, :-1, :].contiguous()
    targets = input_ids[:, 1:].contiguous()
    bsz, seq_m1, hdim = hidden.shape
    flat_h = hidden.reshape(-1, hdim)
    flat_t = targets.reshape(-1)
    n_tok = int(flat_t.shape[0])
    w = lm_head.weight
    b = lm_head.bias

    def _chunk_logp(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h_chunk, w, b).float()
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)

    chunks: list[torch.Tensor] = []
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        hc = flat_h[start:end]
        tc = flat_t[start:end]
        if need_grad and hc.requires_grad:
            lp = checkpoint(_chunk_logp, hc, tc, use_reentrant=False)
        else:
            lp = _chunk_logp(hc, tc)
        chunks.append(lp)

    return torch.cat(chunks, dim=0).reshape(bsz, seq_m1)


def _extract_src_from_prompt(prompt: str) -> str:
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    if len(lines) >= 2:
        return "\n".join(lines[1:]).strip()
    return prompt.strip()


_VARIANT_NAMES_ES = {
    "nhe": "náhuatl de la Huasteca Oriental",
    "nhw": "náhuatl de la Huasteca Occidental",
    "azz": "náhuatl de la Sierra de Puebla",
    "nlv": "náhuatl de Orizaba",
    "nhn": "náhuatl central",
    "nhi": "náhuatl de Zacatlán-Ahuacatlán-Tepetzintla",
    "ppl": "náhuat pipil",
}
_VARIANT_NAMES_EN = {
    "nhe": "Eastern Huasteca Nahuatl",
    "nhw": "Western Huasteca Nahuatl",
    "azz": "Highland Puebla Nahuatl",
    "nlv": "Orizaba Nahuatl",
    "nhn": "Central Nahuatl",
    "nhi": "Zacatlán-Ahuacatlán-Tepetzintla Nahuatl",
    "ppl": "Pipil Nawat",
}


def _build_rl_prompt(src: str, src_lang: str, tgt_lang: str, variant: str) -> str:
    if src_lang == "es" and tgt_lang == "nah":
        spec = (
            f" (variante: {_VARIANT_NAMES_ES[variant]} ({variant}))"
            if variant in _VARIANT_NAMES_ES
            else ""
        )
        return f"Traduce del español al náhuatl{spec}. Responde solo con la traducción.\n{src}"
    if src_lang == "nah" and tgt_lang == "es":
        spec = f" ({_VARIANT_NAMES_ES[variant]})" if variant in _VARIANT_NAMES_ES else ""
        return f"Traduce del náhuatl{spec} al español. Responde solo con la traducción.\n{src}"
    if src_lang == "en" and tgt_lang == "nah":
        spec = (
            f" ({_VARIANT_NAMES_EN[variant]} ({variant}))" if variant in _VARIANT_NAMES_EN else ""
        )
        return f"Translate from English to Nahuatl{spec}. Output only the translation.\n{src}"
    if src_lang == "nah" and tgt_lang == "en":
        spec = f" ({_VARIANT_NAMES_EN[variant]})" if variant in _VARIANT_NAMES_EN else ""
        return f"Translate from Nahuatl{spec} to English. Output only the translation.\n{src}"
    return f"Translate:\n{src}"


def _infer_langs_from_task(task: str, user_prompt: str) -> tuple[str, str] | None:
    t = task.lower()
    if t in ("mt_gold_to_nah", "mt_es_to_nah", "es_to_nah"):
        return "es", "nah"
    if t in ("mt_gold_from_nah", "mt_nah_to_es", "nah_to_es"):
        return "nah", "es"
    if t in ("mt_pivot_en_to_nah", "mt_en_to_nah", "en_to_nah"):
        return "en", "nah"
    if t in ("mt_pivot_en_from_nah", "mt_nah_to_en", "nah_to_en"):
        return "nah", "en"
    if t == "tail_variant_mt":
        low = user_prompt.lower()
        if "del español al náhuat" in low:
            return "es", "nah"
        if "al español" in low:
            return "nah", "es"
        if "english to nahuat" in low:
            return "en", "nah"
        if "to english" in low:
            return "nah", "en"
    return None


def _extract_user_assistant(row: dict[str, Any]) -> tuple[str, str]:
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        u = str(msgs[0].get("content", "")).strip()
        a = str(msgs[1].get("content", "")).strip()
        return u, a
    return str(row.get("prompt", "")).strip(), str(row.get("response", "")).strip()


def build_zero_leakage_rl_pool(
    sft_parquet: Path,
    extra_sft_parquet: Path | None,
    benchmarks_json: Path | None,
    *,
    max_prompts: int = 12000,
    seed: int = 42,
) -> list[RLPromptItem]:
    """Curate a balanced, 100% zero-leakage living secular + polysynthetic MT RL prompt pool."""
    import pyarrow.parquet as pq

    forbidden_keys: set[str] = set()
    if benchmarks_json is not None and benchmarks_json.exists():
        benches: dict[str, list[dict[str, str]]] = json.loads(
            benchmarks_json.read_text(encoding="utf-8")
        )
        for rows in benches.values():
            for r in rows:
                for col in ("src", "tgt"):
                    k = dedup_key(str(r.get(col, "")))
                    if k:
                        forbidden_keys.add(k)

    buckets: dict[str, list[RLPromptItem]] = {
        "es_to_nah": [],
        "en_to_nah": [],
        "nah_to_es": [],
        "nah_to_en": [],
        "polysynthetic_nah_to_es_en": [],
    }
    seen_pairs: set[tuple[str, str, str]] = set()
    # Strictly living gold secular MT + lossless EN<->NAH pivot + tail living variants (0% Bible!)
    gold_tasks = {
        "mt_gold_to_nah",
        "mt_gold_from_nah",
        "mt_pivot_en_to_nah",
        "mt_pivot_en_from_nah",
        "tail_variant_mt",
        "mt_es_to_nah",
        "mt_nah_to_es",
        "mt_en_to_nah",
        "mt_nah_to_en",
    }

    paths = [sft_parquet] + ([extra_sft_parquet] if extra_sft_parquet is not None else [])
    for p in paths:
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        for row in tbl.to_pylist():
            task = str(row.get("task", ""))
            if task not in gold_tasks:
                continue
            domain = str(row.get("domain", "secular"))
            source = str(row.get("source", ""))
            if domain == "religious" or "ebible" in source.lower() or "bible" in source.lower():
                continue

            raw_prompt, ref = _extract_user_assistant(row)
            if not raw_prompt or not ref or "\n" in ref:
                continue
            langs = _infer_langs_from_task(task, raw_prompt)
            if langs is None:
                continue
            src_lang, tgt_lang = langs
            src = _extract_src_from_prompt(raw_prompt)
            r_words = _alpha_words(ref)
            s_words = _alpha_words(src)
            if not (4 <= len(r_words) <= 45 and 3 <= len(s_words) <= 45):
                continue

            # Double-check zero eval leakage
            if dedup_key(src) in forbidden_keys or dedup_key(ref) in forbidden_keys:
                continue

            variant = str(row.get("variant", "unknown")).strip().lower()
            pair_sig = (f"{src_lang}_{tgt_lang}", dedup_key(src), dedup_key(ref))
            if pair_sig in seen_pairs:
                continue
            seen_pairs.add(pair_sig)

            # Use harmonized eval-matching variant prompt header!
            clean_prompt = _build_rl_prompt(src, src_lang, tgt_lang, variant)
            item = RLPromptItem(
                prompt_text=clean_prompt,
                src_text=src,
                reference=ref,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                variant=variant,
                source_name=source or task,
            )
            key = f"{src_lang}_to_{tgt_lang}"
            if src_lang == "nah" and any(len(w) >= 12 for w in s_words):
                buckets["polysynthetic_nah_to_es_en"].append(item)
            if key in buckets:
                buckets[key].append(item)

    rng = random.Random(seed)
    for items in buckets.values():
        rng.shuffle(items)

    # Target mix: 30% ES->NAH, 25% EN->NAH, 20% NAH->ES, 15% NAH->EN, 10% hard polysynthetic
    quotas = {
        "es_to_nah": int(max_prompts * 0.30),
        "en_to_nah": int(max_prompts * 0.25),
        "nah_to_es": int(max_prompts * 0.20),
        "nah_to_en": int(max_prompts * 0.15),
        "polysynthetic_nah_to_es_en": int(max_prompts * 0.10),
    }
    pool: list[RLPromptItem] = []
    for k, q in quotas.items():
        pool.extend(buckets[k][:q])
    rng.shuffle(pool)
    return pool


def _qwen4_eos_ids(tokenizer: Any) -> list[int]:
    raw = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    return sorted({int(x) for x in raw if isinstance(x, int) and x >= 0})


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(
        description="Stage 3: Hyper-Efficient MoE GSPO RL for Qwen4-35B-A3B."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument(
        "--sft-delta",
        type=Path,
        default=None,
        help="Optional Stage-2 SFT delta to merge into base as frozen π_ref before RL LoRA.",
    )
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--extra-sft-parquet", type=Path, default=None)
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rl-r-dense", type=int, default=32)
    parser.add_argument("--rl-alpha-dense", type=float, default=64.0)
    parser.add_argument("--rl-r-expert", type=int, default=8)
    parser.add_argument("--rl-alpha-expert", type=float, default=16.0)
    parser.add_argument("--max-prompts", type=int, default=12000)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--gspo-epochs", type=int, default=2)
    parser.add_argument("--microbatch-seqs", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--eps-low", type=float, default=3e-4)
    parser.add_argument("--eps-high", type=float, default=5e-4)
    parser.add_argument("--beta-kl", type=float, default=0.02)
    parser.add_argument("--min-reward-std", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument(
        "--dev-eval-every",
        type=int,
        default=50,
        help="Run a fast zero-leakage dev micro-eval (n=30/split) every N steps (0=off).",
    )
    parser.add_argument("--dev-eval-samples", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reasoning-effort", choices=["off", "low"], default="off")
    parser.add_argument("--ple-on-gpu", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "gspo_metrics.jsonl"

    print("[qwen4-gspo] Building zero-leakage living RL prompt pool...", flush=True)
    pool = build_zero_leakage_rl_pool(
        args.sft_parquet,
        args.extra_sft_parquet,
        args.benchmarks,
        max_prompts=args.max_prompts,
        seed=args.seed,
    )
    if not pool:
        msg = "RL prompt pool is empty! Check task names and parquet schema."
        raise RuntimeError(msg)
    dir_counts = Counter(f"{x.src_lang}->{x.tgt_lang}" for x in pool)
    print(
        f"[qwen4-gspo] Curated {len(pool):,} zero-leakage living secular MT prompts: "
        f"{dict(dir_counts)}",
        flush=True,
    )

    print("[qwen4-gspo] Loading Qwen4 base + Stage-2 SFT π_ref...", flush=True)
    model, tokenizer, mem = load_qwen4_text_lm(
        args.model,
        device="cuda:0",
        gradient_checkpointing=True,
        ple_on_gpu=args.ple_on_gpu,
    )
    print(f"[qwen4-gspo] Placement: {mem}", flush=True)

    if args.sft_delta is not None:
        sft_man = json.loads((args.sft_delta / "delta_manifest.json").read_text(encoding="utf-8"))
        sft_cfg = Qwen4AdapterConfig(**sft_man["adapter_config"])
        apply_qwen4_moe_rslora(model, sft_cfg)
        load_qwen4_delta_checkpoint(model, args.sft_delta)
        n_merged = merge_qwen4_moe_rslora(model)
        print(
            f"[qwen4-gspo] Merged {n_merged} Stage-2 SFT rsLoRA modules as frozen π_ref.",
            flush=True,
        )

    # Attach fresh lightweight RL rsLoRA with 100% Frozen MoE Routers & Frozen Embed/LM-Head!
    rl_cfg = Qwen4AdapterConfig(
        r_expert=args.rl_r_expert,
        alpha_expert=args.rl_alpha_expert,
        r_dense=args.rl_r_dense,
        alpha_dense=args.rl_alpha_dense,
        dropout=0.0,
        train_embeddings=False,
        train_lm_head=False,
        train_router_and_ple=False,
        train_hyper_connections=False,
        router_aux_loss_coef=0.0,
    )
    rl_stats = apply_qwen4_moe_rslora(model, rl_cfg)
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = False
    print(f"[qwen4-gspo] Fresh RL rsLoRA (routers frozen): {rl_stats}", flush=True)

    opt, opt_counts = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )
    print(f"[qwen4-gspo] Optimizer: {opt_counts}", flush=True)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_ids = _qwen4_eos_ids(tokenizer)
    best_ema_reward = -1.0
    best_dev_chrf = -1.0
    ema_reward: float | None = None
    prompt_cursor = 0
    dev_benchmarks: dict[str, list[dict[str, str]]] = {}
    dev_keys: list[str] = []
    if args.dev_eval_every > 0 and args.benchmarks is not None and args.benchmarks.exists():
        dev_benchmarks = json.loads(args.benchmarks.read_text(encoding="utf-8"))
        dev_keys = [k for k in sorted(dev_benchmarks) if "_dev_" in k]
        # Step 0 baseline micro-dev eval (~40s) so every +delta is exact!
        model.eval()
        model.config.use_cache = True
        s0_dev = evaluate_suite(
            model,
            tokenizer,
            dev_benchmarks,
            bench_keys=dev_keys,
            max_samples=args.dev_eval_samples,
            batch_size=64,
            max_new_tokens=96,
        )
        best_dev_chrf = float(s0_dev["mean_chrfpp_all"])
        print(
            f"[qwen4-gspo] Step 0 Micro-Dev (n={args.dev_eval_samples}): "
            f"ALL={s0_dev['mean_chrfpp_all']} | ->NAH={s0_dev['mean_chrfpp_to_nah']} "
            f"(INALI={s0_dev['mean_chrfpp_to_nah_inali']}) | "
            f"NAH->={s0_dev['mean_chrfpp_from_nah']}",
            flush=True,
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "event": "micro_dev",
                        "step": 0,
                        "all": s0_dev["mean_chrfpp_all"],
                        "to_nah": s0_dev["mean_chrfpp_to_nah"],
                        "to_nah_inali": s0_dev["mean_chrfpp_to_nah_inali"],
                        "from_nah": s0_dev["mean_chrfpp_from_nah"],
                    }
                )
                + "\n"
            )

    for step in range(1, args.max_steps + 1):
        step_t0 = time.time()
        batch_items: list[RLPromptItem] = []
        for _ in range(args.prompts_per_step):
            batch_items.append(pool[prompt_cursor % len(pool)])
            prompt_cursor += 1

        # 1. Encode prompts and replicate G times for batched left-padded rollout generation
        prompt_id_lists = [
            encode_qwen4_eval_prompt(
                tokenizer,
                [{"role": "user", "content": it.prompt_text}],
                reasoning_effort=args.reasoning_effort,
            )[:384]
            for it in batch_items
        ]
        rep_items: list[RLPromptItem] = []
        rep_prompt_ids: list[list[int]] = []
        for it, pids in zip(batch_items, prompt_id_lists, strict=True):
            for _ in range(args.group_size):
                rep_items.append(it)
                rep_prompt_ids.append(pids)

        max_p_len = max(len(x) for x in rep_prompt_ids)
        gen_in = torch.full((len(rep_prompt_ids), max_p_len), pad_id, dtype=torch.long)
        gen_mask = torch.zeros((len(rep_prompt_ids), max_p_len), dtype=torch.long)
        for idx, pids in enumerate(rep_prompt_ids):
            ln = len(pids)
            gen_in[idx, max_p_len - ln :] = torch.tensor(pids, dtype=torch.long)
            gen_mask[idx, max_p_len - ln :] = 1

        # Rollout generation under inference_mode + KV-cache
        model.eval()
        model.config.use_cache = True
        gen_t0 = time.time()
        with torch.inference_mode():
            gen_out = model.generate(
                input_ids=gen_in.to("cuda"),
                attention_mask=gen_mask.to("cuda"),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
            )
        gen_dt = time.time() - gen_t0
        comp_tokens_batch = gen_out[:, max_p_len:].cpu().tolist()

        # Trim completion tokens after first EOS and score verifiable rewards
        trimmed_comps: list[list[int]] = []
        raw_texts: list[str] = []
        reward_dicts: list[dict[str, float]] = []
        eos_set = set(eos_ids)
        for toks, it in zip(comp_tokens_batch, rep_items, strict=True):
            clean_toks: list[int] = []
            for tid in toks:
                clean_toks.append(int(tid))
                if int(tid) in eos_set:
                    break
            if not clean_toks:
                clean_toks = [eos_ids[0]]
            trimmed_comps.append(clean_toks)
            txt = str(tokenizer.decode(clean_toks, skip_special_tokens=True))
            raw_texts.append(txt)
            reward_dicts.append(
                compute_translation_reward(
                    txt,
                    src_text=it.src_text,
                    reference=it.reference,
                    src_lang=it.src_lang,
                    tgt_lang=it.tgt_lang,
                    variant=it.variant,
                )
            )

        rewards = [d["total"] for d in reward_dicts]
        mean_r = sum(rewards) / float(len(rewards))
        mean_chrf = sum(d["chrfpp"] for d in reward_dicts) / float(len(reward_dicts))
        mean_purity = sum(d["purity"] for d in reward_dicts) / float(len(reward_dicts))
        ema_reward = mean_r if ema_reward is None else 0.9 * ema_reward + 0.1 * mean_r

        # 2. Dr.GRPO advantages + DAPO dynamic zero-variance filtering
        advantages, keep_mask = compute_dr_grpo_advantages(
            rewards, args.group_size, min_reward_std=args.min_reward_std
        )
        kept_indices = [i for i, k in enumerate(keep_mask) if k]
        kept_frac = len(kept_indices) / float(len(keep_mask))
        if not kept_indices:
            print(
                f"step {step:4d}/{args.max_steps} | SKIPPED (zero variance) | "
                f"R={mean_r:.4f} (ema={ema_reward:.4f}) | gen={gen_dt:.1f}s",
                flush=True,
            )
            continue

        # 3. Repack kept sequences as RIGHT-padded tensors (attention_mask=None safe for QSA!)
        kept_full_ids: list[list[int]] = []
        kept_prompt_lens: list[int] = []
        kept_advs: list[float] = []
        for idx in kept_indices:
            pids = rep_prompt_ids[idx]
            cids = trimmed_comps[idx]
            kept_full_ids.append(pids + cids)
            kept_prompt_lens.append(len(pids))
            kept_advs.append(advantages[idx])

        max_seq_len = max(len(s) for s in kept_full_ids)
        n_kept = len(kept_full_ids)
        seq_ids_cpu = torch.full((n_kept, max_seq_len), pad_id, dtype=torch.long)
        comp_mask_cpu = torch.zeros((n_kept, max_seq_len - 1), dtype=torch.float32)
        for i, (seq, plen) in enumerate(zip(kept_full_ids, kept_prompt_lens, strict=True)):
            seq_ids_cpu[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            # In shifted targets [1..len-1], completion tokens occupy [plen-1 .. len-2]
            comp_mask_cpu[i, plen - 1 : len(seq) - 1] = 1.0
        adv_cpu = torch.tensor(kept_advs, dtype=torch.float32)

        # 4. Precompute exact zero-memory π_ref (Stage-2 SFT) token logprobs in model.train()
        # (dropout=0.0) so Step 1 kl_mean is bitwise 0.0000! When gspo_epochs==1 (pure on-policy),
        # old_logp = cur_logp.detach() — skipping an entire redundant forward pass!
        model.train()
        model.config.use_cache = False
        old_logp_cpu: torch.Tensor | None = None
        if args.gspo_epochs > 1:
            old_lp_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for mb_s in range(0, n_kept, args.microbatch_seqs):
                    mb_e = min(mb_s + args.microbatch_seqs, n_kept)
                    mb_ids = seq_ids_cpu[mb_s:mb_e].to("cuda", non_blocking=True)
                    old_lp_chunks.append(
                        compute_chunked_token_logprobs(model, mb_ids, need_grad=False).cpu()
                    )
            old_logp_cpu = torch.cat(old_lp_chunks, dim=0)

        ref_lp_chunks: list[torch.Tensor] = []
        with torch.no_grad(), disable_qwen4_rslora(model):
            for mb_s in range(0, n_kept, args.microbatch_seqs):
                mb_e = min(mb_s + args.microbatch_seqs, n_kept)
                mb_ids = seq_ids_cpu[mb_s:mb_e].to("cuda", non_blocking=True)
                ref_lp_chunks.append(
                    compute_chunked_token_logprobs(model, mb_ids, need_grad=False).cpu()
                )
        ref_logp_cpu = torch.cat(ref_lp_chunks, dim=0)

        # 5. GSPO updates (with cosine LR + FP32MasterOptimizer)
        lr_mult = lr_schedule_multiplier(
            step - 1,
            args.max_steps,
            schedule="cosine",
            warmup_frac=0.05,
            min_ratio=0.1,
        )
        opt.set_lr_multiplier(lr_mult)
        model.train()

        last_stats = {"pg_loss": 0.0, "kl_mean": 0.0, "ratio_mean": 1.0, "clip_frac": 0.0}
        last_gnorm = 0.0
        for _ep in range(args.gspo_epochs):
            opt.zero_grad()
            ep_pg = 0.0
            ep_kl = 0.0
            ep_clip = 0.0
            ep_ratio = 0.0
            for mb_s in range(0, n_kept, args.microbatch_seqs):
                mb_e = min(mb_s + args.microbatch_seqs, n_kept)
                weight = float(mb_e - mb_s) / float(n_kept)
                mb_ids = seq_ids_cpu[mb_s:mb_e].to("cuda", non_blocking=True)
                mb_mask = comp_mask_cpu[mb_s:mb_e].to("cuda", non_blocking=True)
                mb_ref = ref_logp_cpu[mb_s:mb_e].to("cuda", non_blocking=True)
                mb_adv = adv_cpu[mb_s:mb_e].to("cuda", non_blocking=True)

                cur_lp = compute_chunked_token_logprobs(model, mb_ids, need_grad=True)
                mb_old = (
                    cur_lp.detach()
                    if old_logp_cpu is None
                    else old_logp_cpu[mb_s:mb_e].to("cuda", non_blocking=True)
                )
                loss, st = compute_gspo_sequence_loss(
                    cur_lp,
                    mb_old,
                    mb_ref,
                    mb_mask,
                    mb_adv,
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    beta_kl=args.beta_kl,
                )
                (loss * weight).backward()
                ep_pg += st["pg_loss"] * weight
                ep_kl += st["kl_mean"] * weight
                ep_clip += st["clip_frac"] * weight
                ep_ratio += st["ratio_mean"] * weight

            last_gnorm = opt.step(max_grad_norm=1.0)
            last_stats = {
                "pg_loss": ep_pg,
                "kl_mean": ep_kl,
                "ratio_mean": ep_ratio,
                "clip_frac": ep_clip,
            }

        dt = time.time() - step_t0
        avg_gen_len = sum(len(c) for c in trimmed_comps) / float(len(trimmed_comps))
        vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(
            f"step {step:4d}/{args.max_steps} | R={mean_r:.4f} (ema={ema_reward:.4f}) "
            f"| chrF={mean_chrf:.3f} pur={mean_purity:.3f} | kept={kept_frac:.0%} "
            f"| kl={last_stats['kl_mean']:.4f} clip={last_stats['clip_frac']:.2%} "
            f"| gnorm={last_gnorm:.3f} | len={avg_gen_len:.1f} | {dt:.1f}s (gen {gen_dt:.1f}s) "
            f"| VRAM={vram_gb:.1f}GB",
            flush=True,
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "step": step,
                        "reward_mean": round(mean_r, 5),
                        "reward_ema": round(ema_reward, 5),
                        "chrfpp_mean": round(mean_chrf, 5),
                        "purity_mean": round(mean_purity, 5),
                        "kept_frac": round(kept_frac, 4),
                        "kl_mean": round(last_stats["kl_mean"], 5),
                        "clip_frac": round(last_stats["clip_frac"], 5),
                        "grad_norm": round(last_gnorm, 4) if math.isfinite(last_gnorm) else -1.0,
                        "avg_gen_len": round(avg_gen_len, 2),
                        "step_sec": round(dt, 2),
                        "gen_sec": round(gen_dt, 2),
                    }
                )
                + "\n"
            )

        if (
            args.dev_eval_every > 0
            and dev_keys
            and (step % args.dev_eval_every == 0 or step == args.max_steps)
        ):
            model.eval()
            model.config.use_cache = True
            cur_dev = evaluate_suite(
                model,
                tokenizer,
                dev_benchmarks,
                bench_keys=dev_keys,
                max_samples=args.dev_eval_samples,
                batch_size=64,
                max_new_tokens=96,
            )
            cur_all = float(cur_dev["mean_chrfpp_all"])
            print(
                f"[qwen4-gspo] Step {step} Micro-Dev (n={args.dev_eval_samples}): "
                f"ALL={cur_all} | ->NAH={cur_dev['mean_chrfpp_to_nah']} "
                f"(INALI={cur_dev['mean_chrfpp_to_nah_inali']}) | "
                f"NAH->={cur_dev['mean_chrfpp_from_nah']}",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "event": "micro_dev",
                            "step": step,
                            "all": cur_all,
                            "to_nah": cur_dev["mean_chrfpp_to_nah"],
                            "to_nah_inali": cur_dev["mean_chrfpp_to_nah_inali"],
                            "from_nah": cur_dev["mean_chrfpp_from_nah"],
                        }
                    )
                    + "\n"
                )
            if cur_all > best_dev_chrf:
                best_dev_chrf = cur_all
                save_qwen4_delta_checkpoint(
                    model,
                    args.output_dir / "best_dev_rl_delta",
                    rl_cfg,
                    {"step": step, "micro_dev_all": cur_all, "kl_mean": last_stats["kl_mean"]},
                )
                print(
                    f"[qwen4-gspo] NEW BEST Micro-Dev ({cur_all}) -> best_dev_rl_delta",
                    flush=True,
                )

        if args.save_every > 0 and (step % args.save_every == 0 or step == args.max_steps):
            step_dir = args.output_dir / f"step_{step:04d}_rl_delta"
            meta = {
                "step": step,
                "reward_ema": round(ema_reward, 5),
                "kl_mean": round(last_stats["kl_mean"], 5),
                "sft_delta": str(args.sft_delta) if args.sft_delta is not None else args.model,
            }
            save_qwen4_delta_checkpoint(model, step_dir, rl_cfg, meta)
            if ema_reward > best_ema_reward:
                best_ema_reward = ema_reward
                save_qwen4_delta_checkpoint(model, args.output_dir / "best_rl_delta", rl_cfg, meta)
            print(
                f"[qwen4-gspo] Saved checkpoint step {step} -> {step_dir} "
                f"(best_ema={best_ema_reward:.4f})",
                flush=True,
            )

    print(f"[qwen4-gspo] DONE in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
