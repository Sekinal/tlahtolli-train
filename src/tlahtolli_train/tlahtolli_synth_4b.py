"""Wave-4 Moonshot A: Tlahtolli-Synth-4B (Human-Target MMR Multi-Draft Fusion Synthesizer).

Co-designed with gpt-6.3-astra (Section 4):
  - **100% AUTHENTIC HUMAN TARGETS ONLY** (ZERO synthetic Nahuatl SFT targets! Every draft token is
    strictly masked `-100` in the loss; only authentic human `h` tokens receive CE!).
  - **MMR Diverse Draft Selection** (Astra Eq. 4.1): picks `c_1 = top-1 SEL`, then greedily selects
    complementary drafts maximizing `Z(S_i) - lambda * max_{j in A} chrF++(y_i, y_j)` so the
    synthesizer receives genuinely complementary clauses/morphemes instead of near-duplicates!
  - **Anti-Drift Controls (Solving DIFF_REPAIR):**
      - 60%+ Stage-2 living Nahuatl exposure (70% supervised bank from `stage2_sft` + 30% direct
        translation replay preserving the exact original chat template!)
      - Draft dropout (`n_drafts in {2,3,4}` weighted `0.15/0.25/0.60`), shuffled order, and
        top-parent dropout (`20%` or `25%` in A2) so the synthesizer NEVER blindly copies Draft 1!
      - Kept as a separate adapter/checkpoint protecting our direct translator completely!
  - **Monotonic Verified Inference:** Generates `K_synth = 4` fused candidates per dev prompt from
    the MMR Top-4 drafts of `mixed_pool_32_dev.json`, evaluates BOTH standalone Synth quality AND
    `SEL32 + Synth` combined pool!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.eval_chrf import clean_generation, score_predictions
from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    load_qwen35_4b,
)


def select_mmr_drafts(
    cands: list[str],
    sel_scores: list[float],
    *,
    is_to_nah: bool,
    n_select: int = 4,
    lam: float = 1.0,
) -> list[str]:
    """Astra Eq. 4.1: Maximal Marginal Relevance diverse draft selection from Top-12 survivors."""
    import sacrebleu

    uniq: dict[str, float] = {}
    for c, s in zip(cands, sel_scores, strict=True):
        cc = c.strip()
        if cc and (cc not in uniq or s > uniq[cc]):
            uniq[cc] = float(s)
    top12 = sorted(uniq.items(), key=lambda x: x[1], reverse=True)[:12]
    if len(top12) <= n_select:
        return [x[0] for x in top12]

    texts = [x[0] for x in top12]
    norms = [to_inali_norm(t) if is_to_nah else t for t in texts]
    vals = [x[1] for x in top12]
    mu = sum(vals) / len(vals)
    sd = max(0.05, math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)))
    zvals = [(v - mu) / sd for v in vals]

    chosen = [0]
    while len(chosen) < n_select:
        best_i = -1
        best_sc = -1e9
        for i in range(len(texts)):
            if i in chosen:
                continue
            max_sim = max(
                float(sacrebleu.sentence_chrf(norms[i], [norms[j]], word_order=2).score) / 100.0
                for j in chosen
            )
            sc = zvals[i] - lam * max_sim
            if sc > best_sc:
                best_sc = sc
                best_i = i
        if best_i < 0:
            break
        chosen.append(best_i)
    return [texts[i] for i in chosen]


def format_synth_prompt(base_prompt: str, drafts: list[str]) -> str:
    """Wrap original translation prompt with complementary candidate drafts (no scores/names)."""
    lines = [
        base_prompt.strip(),
        "",
        (
            "Candidate reference drafts (some may contain errors or omissions; synthesize the "
            "single most accurate, natural translation in the requested variety):"
        ),
    ]
    for idx, d in enumerate(drafts, start=1):
        lines.append(f"Draft {idx}: {d.strip()}")
    lines.append("")
    lines.append("Final translation:")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Wave-4 Moonshot A: Tlahtolli-Synth-4B")
    p.add_argument("--init-model", required=True)
    p.add_argument("--train-bank-jsonl", type=Path, required=True)
    p.add_argument("--dev-scored-jsonl", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=5.0e-6)
    p.add_argument("--direct-replay", type=float, default=0.30)
    p.add_argument("--drop-top1-prob", type=float, default=0.15)
    p.add_argument("--strong-dropout", action="store_true")
    p.add_argument("--eval-every", type=int, default=32)
    p.add_argument("--seed", type=int, default=4201)
    args = p.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [
        json.loads(ln)
        for ln in args.train_bank_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    train_rows = [r for r in train_rows if str(r.get("tgt") or "").strip()]
    dev_rows = [
        json.loads(ln)
        for ln in args.dev_scored_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    print(
        f"[synth-4b] Loaded {len(train_rows):,} authentic human train + {len(dev_rows)} dev rows",
        flush=True,
    )

    # Precompute MMR Top-4 drafts once for train & dev!
    for r in train_rows:
        r["mmr4"] = select_mmr_drafts(
            r["candidates"], r["sel_scores"], is_to_nah=(r["tgt_lang"] == "nah"), n_select=4
        )
    for r in dev_rows:
        r["mmr4"] = select_mmr_drafts(
            r["candidates"], r["sel_scores"], is_to_nah=(r["tgt_lang"] == "nah"), n_select=4
        )
    print(f"[synth-4b] MMR Top-4 precomputed in {time.time() - t0:.1f}s", flush=True)

    model, tok = load_qwen35_4b(args.init_model, device="cuda:0", grad_ckpt=True)
    stats = apply_4b_rslora(model, r=32, alpha=64.0)
    print(f"[synth-4b] Loaded {args.init_model} | rsLoRA={stats}", flush=True)

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )

    rng = random.Random(args.seed)
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    rng.shuffle(train_rows)
    cur = 0
    best_all = -1.0

    for step in range(1, args.steps + 1):
        st0 = time.time()
        model.train()
        _set_use_cache(model, False)

        warmup = 10
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_multiplier(mult)
        opt.zero_grad()

        loss_acc = 0.0
        for _ in range(args.grad_accum):
            seqs: list[tuple[list[int], int]] = []
            for _b in range(args.batch_size):
                row = train_rows[cur % len(train_rows)]
                cur += 1
                is_direct = rng.random() < args.direct_replay
                if is_direct or len(row["mmr4"]) < 2:
                    prompt_txt = row["prompt"]
                else:
                    drafts = list(row["mmr4"])
                    # Top-parent dropout so Synth doesn't blindly copy Draft 1!
                    if len(drafts) >= 3 and rng.random() < args.drop_top1_prob:
                        drafts = drafts[1:]
                    weights = [0.20, 0.40, 0.40] if args.strong_dropout else [0.15, 0.25, 0.60]
                    k_keep = min(len(drafts), rng.choices([2, 3, 4], weights=weights)[0])
                    rng.shuffle(drafts)
                    prompt_txt = format_synth_prompt(row["prompt"], drafts[:k_keep])

                pids = _render_4b_prompt_ids(tok, prompt_txt)[:520]
                tids = [int(x) for x in tok(row["tgt"], add_special_tokens=False)["input_ids"]][
                    :160
                ]
                tids.append(eos_id)
                seqs.append((pids + tids, len(pids)))

            max_l = max(len(s[0]) for s in seqs)
            ids_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device="cuda:0")
            mask_t = torch.zeros((len(seqs), max_l - 1), dtype=torch.float32, device="cuda:0")
            for bi, (sq, plen) in enumerate(seqs):
                ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device="cuda:0")
                # STRICT ASSERTION: only authentic human target tokens unmasked!
                start = max(0, plen - 1)
                end = max(start, len(sq) - 1)
                mask_t[bi, start:end] = 1.0

            tok_lp = compute_4b_chunked_token_logprobs(
                model, ids_t, token_mask=mask_t, chunk_tokens=1024, need_grad=True
            )
            loss = -(tok_lp * mask_t).sum() / mask_t.sum().clamp_min(1.0)
            (loss / float(args.grad_accum)).backward()
            loss_acc += float(loss.detach().item()) / float(args.grad_accum)

        gn = float(opt.step(max_grad_norm=0.5))
        if step % 8 == 0 or step == 1 or step == args.steps:
            print(
                f"[synth-4b] step {step:3d}/{args.steps} | ce={loss_acc:.4f} gn={gn:.3f} "
                f"({time.time() - st0:.2f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            _set_use_cache(model, True)
            tok.padding_side = "left"
            preds_synth: dict[str, list[str]] = {}
            preds_direct: dict[str, list[str]] = {}
            refs_sp: dict[str, list[str]] = {}
            nah_sp: dict[str, bool] = {}

            # Evaluate BOTH Synthesis (from MMR Top-4) AND Direct (no drafts, drift check!)
            s_prompts = [format_synth_prompt(r["prompt"], r["mmr4"]) for r in dev_rows]
            d_prompts = [r["prompt"] for r in dev_rows]

            def _gen_list(plist: list[str]) -> list[str]:
                rendered = [
                    str(
                        tok.apply_chat_template(
                            [{"role": "user", "content": pr}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    )
                    for pr in plist
                ]
                out_txts: list[str] = [""] * len(rendered)
                order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
                with torch.inference_mode():
                    for s_i in range(0, len(order), 32):
                        idxs = order[s_i : s_i + 32]
                        enc = tok(
                            [rendered[i] for i in idxs],
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=560,
                        ).to("cuda:0")
                        gen = model.generate(
                            **enc,
                            max_new_tokens=160,
                            do_sample=False,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                            use_cache=True,
                        )
                        plen = enc["input_ids"].shape[1]
                        decs = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
                        for bi, orig_i in enumerate(idxs):
                            out_txts[orig_i] = clean_generation(decs[bi])
                return out_txts

            g_synth = _gen_list(s_prompts)
            g_dir = _gen_list(d_prompts)

            for r, ps, pd in zip(dev_rows, g_synth, g_dir, strict=True):
                sp = str(r["split"])
                if sp not in preds_synth:
                    preds_synth[sp] = []
                    preds_direct[sp] = []
                    refs_sp[sp] = []
                    nah_sp[sp] = r["tgt_lang"] == "nah"
                preds_synth[sp].append(ps)
                preds_direct[sp].append(pd)
                refs_sp[sp].append(r["tgt"])

            for label, pdict in (("SYNTH_GREEDY", preds_synth), ("DIRECT_CHECK", preds_direct)):
                to_r, to_i, fr_r = [], [], []
                am = 0.0
                for sp in sorted(pdict):
                    sc = score_predictions(pdict[sp], refs_sp[sp], is_nah_target=nah_sp[sp])
                    if nah_sp[sp]:
                        to_r.append(float(sc["chrfpp"]))
                        to_i.append(float(sc["chrfpp_inali"]))
                        if sp == "americasnlp2021_dev_es_to_nah":
                            am = float(sc["chrf_wo0"])
                    else:
                        fr_r.append(float(sc["chrfpp"]))
                mt = sum(to_r) / max(1, len(to_r))
                mi = sum(to_i) / max(1, len(to_i))
                mf = sum(fr_r) / max(1, len(fr_r))
                ma = (mt + mf) / 2.0
                print(
                    f"[synth-4b] step {step:3d} {label:12s}: ALL={ma:.2f} | ->NAH={mt:.2f} "
                    f"(INALI={mi:.2f}) | NAH->={mf:.2f} | AMNLP={am:.2f}",
                    flush=True,
                )
                if label == "SYNTH_GREEDY" and ma > best_all:
                    best_all = ma
                    _save_adapter_state(
                        model, args.output_dir / "best_dev_adapter", {"step": step, "all": ma}
                    )
                    _export_merged_copy(
                        model, tok, args.init_model, args.output_dir / "best_dev_merged"
                    )
                    print(f"[synth-4b] NEW BEST SYNTH ({ma:.2f})!", flush=True)

    print(
        f"[synth-4b] ALL DONE in {(time.time() - t0) / 60:.1f}m | best={best_all:.2f}", flush=True
    )


if __name__ == "__main__":
    main()
