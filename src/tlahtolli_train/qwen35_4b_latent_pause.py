"""Moonshot #5: Learned Latent Pause / Computation Slots for Qwen3.5-4B GatedDeltaNet.

Inserts K continuous learned embeddings (K=8 -> 20,480 trainable params!) directly between the
formatted user/assistant prompt boundary (`<think>\\n\\n</think>\\n\\n`) and the first authentic
human Nahuatl response token. Because Qwen3.5-4B has 24 recurrent GatedDeltaNet layers, K pause
slots execute K extra recurrent state-update steps before emitting the first Nahuatl morpheme —
with ZERO synthetic Nahuatl, ZERO English reasoning token overhead, and a frozen backbone!

Evaluates all three scientific controls on full zero-leakage `->NAH` dev:
  1. Zero slots (baseline)
  2. K fixed neutral random embeddings (RMS-matched control)
  3. K learned pause slots (trained on authentic human living `->NAH` targets)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from tlahtolli_train.eval_chrf import build_prompt, clean_generation, score_predictions
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen35_4b_gspo import (
    _render_4b_prompt_ids,
    _set_use_cache,
    load_qwen35_4b,
)


def _get_input_embeddings(model: Any) -> nn.Embedding:
    emb = model.get_input_embeddings()
    if not isinstance(emb, nn.Embedding):
        raise TypeError(f"Expected nn.Embedding, got {type(emb)}")
    return emb


def _forward_with_slots_nll(
    model: Any,
    embed_layer: nn.Embedding,
    slots: torch.Tensor | None,
    prompt_ids_list: list[list[int]],
    resp_ids_list: list[list[int]],
    pad_id: int,
    device: str,
) -> torch.Tensor:
    """Compute completion-only mean NLL with optional K latent slots at prompt end."""
    bsz = len(prompt_ids_list)
    k = 0 if slots is None else int(slots.shape[0])
    d_model = int(embed_layer.weight.shape[1])
    dtype = embed_layer.weight.dtype

    max_len = max(len(p) + k + len(r) for p, r in zip(prompt_ids_list, resp_ids_list, strict=True))
    inputs_embeds = torch.zeros((bsz, max_len, d_model), dtype=dtype, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    target_ids = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)

    pad_vec = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=device))[0]
    inputs_embeds[:] = pad_vec

    for i, (pids, rids) in enumerate(zip(prompt_ids_list, resp_ids_list, strict=True)):
        pt = torch.tensor(pids, dtype=torch.long, device=device)
        rt = torch.tensor(rids, dtype=torch.long, device=device)
        pe = embed_layer(pt)
        re = embed_layer(rt)
        lp = len(pids)
        lr = len(rids)
        inputs_embeds[i, :lp] = pe
        if slots is not None and k > 0:
            inputs_embeds[i, lp : lp + k] = slots.to(dtype=dtype)
        inputs_embeds[i, lp + k : lp + k + lr] = re
        attn_mask[i, : lp + k + lr] = 1
        target_ids[i, lp + k : lp + k + lr] = rt

    # Run backbone to get hidden states, then chunked/masked LM-head CE only on response positions!
    lm_body = getattr(model, "model", model)
    if hasattr(lm_body, "language_model"):
        lm_body = lm_body.language_model
    out = lm_body(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = out.last_hidden_state[:, :-1, :]
    shift_targets = target_ids[:, 1:]
    valid = shift_targets != -100
    valid_hidden = hidden[valid]
    valid_targets = shift_targets[valid]
    lm_head = model.get_output_embeddings()
    logits = lm_head(valid_hidden).float()
    return F.cross_entropy(logits, valid_targets, reduction="mean")


def evaluate_to_nah_with_slots(
    model: Any,
    tokenizer: Any,
    embed_layer: nn.Embedding,
    slots: torch.Tensor | None,
    benchmarks: dict[str, list[dict[str, str]]],
    *,
    max_samples: int,
    batch_size: int,
    max_new_tokens: int,
    device: str,
) -> dict[str, Any]:
    """Greedy-decode all zero-leakage `->NAH` dev splits with optional K latent slots."""
    model.eval()
    _set_use_cache(model, True)
    pad_id = int(tokenizer.pad_token_id)
    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})
    k = 0 if slots is None else int(slots.shape[0])
    d_model = int(embed_layer.weight.shape[1])
    dtype = embed_layer.weight.dtype
    with torch.inference_mode():
        pad_vec = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=device))[0]

    to_nah_keys = [
        key
        for key in sorted(benchmarks)
        if "_dev_" in key and "_to_" in key and not key.endswith(("_to_es", "_to_en"))
    ]
    per_split: dict[str, dict[str, float]] = {}
    raw_scores: list[float] = []
    inali_scores: list[float] = []

    with torch.inference_mode():
        for key in to_nah_keys:
            rows = benchmarks[key][:max_samples]
            prompt_ids_all = [
                _render_4b_prompt_ids(tokenizer, build_prompt(r))[:384] for r in rows
            ]
            preds: list[str] = []
            for start in range(0, len(prompt_ids_all), batch_size):
                chunk = prompt_ids_all[start : start + batch_size]
                bsz = len(chunk)
                max_p = max(len(x) for x in chunk)
                total_l = max_p + k
                inputs_embeds = pad_vec.view(1, 1, d_model).expand(bsz, total_l, d_model).clone()
                attn_mask = torch.zeros((bsz, total_l), dtype=torch.long, device=device)
                for i, seq in enumerate(chunk):
                    ln = len(seq)
                    pt = torch.tensor(seq, dtype=torch.long, device=device)
                    inputs_embeds[i, max_p - ln : max_p] = embed_layer(pt)
                    attn_mask[i, max_p - ln : max_p] = 1
                    if slots is not None and k > 0:
                        inputs_embeds[i, max_p : max_p + k] = slots.to(dtype=dtype)
                        attn_mask[i, max_p : max_p + k] = 1

                gen = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
                preds.extend(clean_generation(d) for d in decoded)

            refs = [r["tgt"] for r in rows]
            sc = score_predictions(preds, refs, is_nah_target=True)
            per_split[key] = sc
            raw_scores.append(float(sc["chrfpp"]))
            inali_scores.append(float(sc["chrfpp_inali"]))

    return {
        "mean_to_nah": round(sum(raw_scores) / max(1, len(raw_scores)), 2),
        "mean_to_nah_inali": round(sum(inali_scores) / max(1, len(inali_scores)), 2),
        "amnlp_chrf": per_split.get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0", 0.0),
        "splits": per_split,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Moonshot #5: Learned Latent Pause Slots (LATENT8)"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--pivot-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7701)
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

    # Load authentic human ES -> NAH living pairs from pivot_es_source (0% synthetic Nahuatl!)
    df = pl.read_parquet(args.pivot_parquet)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in df.iter_rows(named=True):
        es = str(row["es_text"] or "").strip()
        nah = str(row["nah_text"] or "").strip()
        var = str(row.get("variant") or "unknown").strip().lower()
        if len(es) < 10 or len(nah) < 10 or len(es) > 260 or len(nah) > 260:
            continue
        kn = dedup_key(nah)
        ke = dedup_key(es)
        if kn in banned or ke in banned or kn in seen:
            continue
        seen.add(kn)
        p = build_prompt({"src": es, "src_lang": "es", "tgt_lang": "nah", "variant": var})
        pairs.append((p, nah))

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    val_pairs = pairs[:256]
    train_pairs = pairs[256 : 256 + 12000]
    print(
        f"[latent{args.num_slots}] Loaded {len(train_pairs):,} train + {len(val_pairs)} val "
        f"authentic ES->NAH pairs.",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=True)
    for param in model.parameters():
        param.requires_grad_(False)
    embed_layer = _get_input_embeddings(model)
    d_model = int(embed_layer.weight.shape[1])
    emp_rms = float(embed_layer.weight.detach().float().pow(2).mean().sqrt().item())
    print(f"[latent{args.num_slots}] d_model={d_model} empirical_emb_rms={emp_rms:.5f}", flush=True)

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    def _tok_pair(p_txt: str, r_txt: str) -> tuple[list[int], list[int]]:
        pids = _render_4b_prompt_ids(tokenizer, p_txt)[:340]
        rids = [int(x) for x in tokenizer(r_txt, add_special_tokens=False)["input_ids"]][:120]
        rids.append(eos_id)
        return pids, rids

    val_tok = [_tok_pair(p, r) for p, r in val_pairs]
    train_tok = [_tok_pair(p, r) for p, r in train_pairs]

    def _eval_val_nll(slot_vec: torch.Tensor | None) -> float:
        model.eval()
        _set_use_cache(model, False)
        losses: list[float] = []
        with torch.inference_mode():
            for s in range(0, len(val_tok), 16):
                ch = val_tok[s : s + 16]
                loss = _forward_with_slots_nll(
                    model,
                    embed_layer,
                    slot_vec,
                    [c[0] for c in ch],
                    [c[1] for c in ch],
                    pad_id,
                    "cuda:0",
                )
                losses.append(float(loss.item()))
        return sum(losses) / max(1, len(losses))

    # Control 1: Zero slots
    base_nll = _eval_val_nll(None)
    base_dev = evaluate_to_nah_with_slots(
        model,
        tokenizer,
        embed_layer,
        None,
        benchmarks,
        max_samples=args.dev_samples,
        batch_size=64,
        max_new_tokens=160,
        device="cuda:0",
    )
    print(
        f"[CONTROL: ZERO SLOTS] val_nll={base_nll:.4f} | ->NAH={base_dev['mean_to_nah']} "
        f"(INALI={base_dev['mean_to_nah_inali']}) | AMNLP={base_dev['amnlp_chrf']}",
        flush=True,
    )

    # Control 2: Fixed RMS-matched random neutral slots
    fixed_slots = torch.randn((args.num_slots, d_model), device="cuda:0", dtype=torch.float32)
    fixed_slots = fixed_slots * (emp_rms / fixed_slots.pow(2).mean().sqrt().clamp_min(1e-6))
    fixed_nll = _eval_val_nll(fixed_slots)
    fixed_dev = evaluate_to_nah_with_slots(
        model,
        tokenizer,
        embed_layer,
        fixed_slots,
        benchmarks,
        max_samples=args.dev_samples,
        batch_size=64,
        max_new_tokens=160,
        device="cuda:0",
    )
    print(
        f"[CONTROL: FIXED RAND {args.num_slots}] val_nll={fixed_nll:.4f} | "
        f"->NAH={fixed_dev['mean_to_nah']} (INALI={fixed_dev['mean_to_nah_inali']}) | "
        f"AMNLP={fixed_dev['amnlp_chrf']}",
        flush=True,
    )

    # Trainable learned slots (FP32 master params!)
    learned_slots = nn.Parameter(fixed_slots.clone())
    opt = torch.optim.AdamW([learned_slots], lr=args.lr, weight_decay=0.01)

    results: dict[str, Any] = {
        "model": args.model,
        "num_slots": args.num_slots,
        "zero_slots": {"val_nll": round(base_nll, 5), **base_dev},
        "fixed_random_slots": {"val_nll": round(fixed_nll, 5), **fixed_dev},
        "checkpoints": [],
    }
    best_to_nah = -1.0
    cur_idx = 0

    for step in range(1, args.steps + 1):
        st0 = time.time()
        model.train()
        _set_use_cache(model, False)
        opt.zero_grad()
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            ch = [train_tok[(cur_idx + j) % len(train_tok)] for j in range(args.batch_size)]
            cur_idx += args.batch_size
            nll = _forward_with_slots_nll(
                model,
                embed_layer,
                learned_slots,
                [c[0] for c in ch],
                [c[1] for c in ch],
                pad_id,
                "cuda:0",
            )
            (nll / float(args.grad_accum)).backward()
            loss_acc += float(nll.detach().item()) / float(args.grad_accum)
        gn = float(torch.nn.utils.clip_grad_norm_([learned_slots], 1.0).item())
        opt.step()

        if step % 10 == 0 or step == 1 or step == args.steps:
            print(
                f"[latent{args.num_slots}] step {step:3d}/{args.steps} | "
                f"loss={loss_acc:.4f} gn={gn:.3f} ({time.time() - st0:.2f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_nll = _eval_val_nll(learned_slots.detach())
            dev_res = evaluate_to_nah_with_slots(
                model,
                tokenizer,
                embed_layer,
                learned_slots.detach(),
                benchmarks,
                max_samples=args.dev_samples,
                batch_size=64,
                max_new_tokens=160,
                device="cuda:0",
            )
            delta_nll = base_nll - val_nll
            delta_chrf = float(dev_res["mean_to_nah"]) - float(base_dev["mean_to_nah"])
            print(
                f"[latent{args.num_slots} EVAL step {step}] val_nll={val_nll:.4f} "
                f"(dNLL={delta_nll:+.4f}) | ->NAH={dev_res['mean_to_nah']} ({delta_chrf:+.2f}) "
                f"(INALI={dev_res['mean_to_nah_inali']}) | AMNLP={dev_res['amnlp_chrf']}",
                flush=True,
            )
            results["checkpoints"].append(
                {
                    "step": step,
                    "val_nll": round(val_nll, 5),
                    "delta_nll": round(delta_nll, 5),
                    "delta_to_nah": round(delta_chrf, 2),
                    **dev_res,
                }
            )
            if float(dev_res["mean_to_nah"]) > best_to_nah:
                best_to_nah = float(dev_res["mean_to_nah"])
                torch.save(
                    {"slots": learned_slots.detach().cpu(), "step": step, "val_nll": val_nll},
                    args.output_dir / "best_latent_slots.pt",
                )

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = args.output_dir / "latent_pause_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[latent{args.num_slots}] DONE in {(time.time() - t0) / 60:.1f}m -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
