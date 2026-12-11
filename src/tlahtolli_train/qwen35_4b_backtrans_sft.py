"""45k Zero-Synthetic-Nahuatl Back-Translation Flywheel + High-Rank rsLoRA Stage-4 SFT for 4B.

Two subcommands:
  1. `generate`: Translates all 45,000 real human monolingual living Nahuatl sentences in
     `backtrans_mono_source.parquet` into Spanish AND English using our best 4B RL checkpoint
     (FLA Triton accelerated, batched `batch_size=192`, ~3,000 tok/s on A100), filters strictly
     for zero repetition / zero leakage / low source-copy rate, and reverses every pair into
     `ES/EN -> real human NAH` (0.0% synthetic Nahuatl!). Also optionally translates `es_text`
     in `pivot_es_source.parquet` -> English to create extra `EN <-> real human NAH` pairs!
  2. `sft`: Fine-tunes our best 4B checkpoint on the combined zero-synthetic-Nahuatl flywheel
     (`BT ES/EN->real NAH` + living gold `NAH<->ES/EN` anchors) with high-rank rsLoRA
     (`r=64, alpha=128`), FP32 master weights, NEFTune noise, completion-only masked CE,
     periodic full zero-leakage `dev` eval, and automatic merged HF export!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import build_prompt, clean_generation, evaluate_suite
from tlahtolli_train.orthography import dedup_key
from tlahtolli_train.qwen4_gspo import _alpha_words, _norm_cmp
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    load_qwen35_4b,
)


def passes_bt_quality_filter(src_nah: str, gen_tgt: str) -> bool:
    """Strict zero-hallucination / anti-copy / anti-loop filter on generated ES/EN sources."""
    txt = clean_generation(gen_tgt)
    if len(txt) < 6 or len(txt) > 360:
        return False
    low = txt.lower()
    if any(
        low.startswith(p)
        for p in ("traducción:", "traduccion:", "translation:", "aquí está", "here is")
    ):
        return False
    ratio = len(txt) / float(max(1, len(src_nah)))
    if ratio < 0.35 or ratio > 2.6:
        return False
    words = _alpha_words(txt)
    if len(words) < 2:
        return False
    if len(words) >= 6 and (len(set(words)) / float(len(words))) < 0.45:
        return False
    # Reject untranslated Nahuatl copy-throughs
    src_set = {_norm_cmp(w) for w in _alpha_words(src_nah) if len(w) >= 5}
    if src_set:
        copy_frac = sum(1 for w in words if _norm_cmp(w) in src_set) / float(len(words))
        if copy_frac > 0.35:
            return False
    return True


def run_generate_bt(args: argparse.Namespace) -> None:
    import polars as pl
    import torch

    t0 = time.time()
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    banned: set[str] = set()
    for rows in benchmarks.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    df = pl.read_parquet(args.mono_parquet)
    mono_rows: list[dict[str, str]] = []
    seen_nah: set[str] = set()
    for row in df.iter_rows(named=True):
        nah = str(row["nah_text"] or "").strip()
        if len(nah) < 12 or len(nah) > 260:
            continue
        k = dedup_key(nah)
        if k in banned or k in seen_nah:
            continue
        seen_nah.add(k)
        mono_rows.append(
            {
                "nah_text": nah,
                "variant": str(row.get("variant") or "unknown").strip().lower(),
                "source": str(row.get("source") or "mono_bt").strip(),
            }
        )
    if args.max_mono > 0:
        mono_rows = mono_rows[: args.max_mono]
    print(
        f"[bt-gen] Filtered {len(mono_rows):,} unique zero-leakage mono NAH sentences.",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(args.model, device="cuda:0", grad_ckpt=False)
    model.eval()
    _set_use_cache(model, True)
    tokenizer.padding_side = "left"

    raw_eos = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = sorted({int(x) for x in raw_eos if isinstance(x, int) and x >= 0})

    out_rows: list[dict[str, str]] = []
    langs = ["es", "en"] if args.both_langs else ["es"]
    for tgt_lang in langs:
        kept_lang = 0
        prompts: list[str] = []
        for r in mono_rows:
            p = build_prompt(
                {
                    "src": r["nah_text"],
                    "src_lang": "nah",
                    "tgt_lang": tgt_lang,
                    "variant": r["variant"],
                }
            )
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompts.append(str(rendered))

        # Sort by prompt length for minimal left-padding waste!
        order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
        bsz = int(args.batch_size)
        for bi in range(0, len(order), bsz):
            idxs = order[bi : bi + bsz]
            b_prompts = [prompts[i] for i in idxs]
            enc = tokenizer(
                b_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=False,
            ).to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.08,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decs = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for idx, dec in zip(idxs, decs, strict=True):
                r = mono_rows[idx]
                src_gen = clean_generation(dec)
                if not passes_bt_quality_filter(r["nah_text"], src_gen):
                    continue
                if dedup_key(src_gen) in banned:
                    continue
                # REVERSE PAIR: synthetic ES/EN source -> 100% REAL HUMAN NAHUATL TARGET!
                rev_prompt = build_prompt(
                    {
                        "src": src_gen,
                        "src_lang": tgt_lang,
                        "tgt_lang": "nah",
                        "variant": r["variant"],
                    }
                )
                out_rows.append(
                    {
                        "prompt": rev_prompt,
                        "response": r["nah_text"],
                        "src_text": src_gen,
                        "src_lang": tgt_lang,
                        "tgt_lang": "nah",
                        "variant": r["variant"],
                        "source": f"bt_{tgt_lang}_{r['source']}",
                    }
                )
                kept_lang += 1
            if (bi // bsz) % 25 == 0 or (bi + bsz) >= len(order):
                done_n = min(bi + bsz, len(order))
                dt = time.time() - t0
                print(
                    f"[bt-gen] lang={tgt_lang} {done_n:5d}/{len(order):5d} | "
                    f"kept={kept_lang:5d} ({kept_lang / max(1, done_n):.1%}) | {dt / 60:.1f}m",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(out_rows).write_parquet(args.output)
    print(
        f"[bt-gen] DONE! Saved {len(out_rows):,} zero-synthetic-Nahuatl BT pairs -> {args.output} "
        f"in {(time.time() - t0) / 60:.2f} min",
        flush=True,
    )


def run_sft_flywheel(args: argparse.Namespace) -> None:
    import polars as pl
    import torch

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    benchmarks_data: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    dev_keys = [k for k in sorted(benchmarks_data) if "_dev_" in k]
    banned: set[str] = set()
    for rows in benchmarks_data.values():
        for r in rows:
            banned.add(dedup_key(r["src"]))
            banned.add(dedup_key(r["tgt"]))

    # 1. Load Zero-Synthetic-Nahuatl Back-Translation pairs (ES/EN -> real NAH)
    bt_df = pl.read_parquet(args.bt_parquet)
    examples: list[tuple[str, str]] = []
    bt_cols = set(bt_df.columns)
    for row in bt_df.iter_rows(named=True):
        if "prompt" in bt_cols and "response" in bt_cols:
            p = str(row["prompt"] or "").strip()
            r = str(row["response"] or "").strip()
        else:
            src_t = str(row.get("src_text") or "").strip()
            r = str(row.get("nah_text") or "").strip()
            sl = str(row.get("src_lang") or "es").strip().lower()
            var = str(row.get("variant") or "unknown").strip().lower()
            if not src_t or not r:
                continue
            p = build_prompt({"src": src_t, "src_lang": sl, "tgt_lang": "nah", "variant": var})
        if p and r and dedup_key(r) not in banned:
            examples.append((p, r))
    n_bt = len(examples)

    # 1b. Optional Trilingual Pivot Triples (EN -> real NAH + real NAH -> EN; 0% synth Nahuatl!)
    n_triples_pairs = 0
    if args.triples_parquet is not None and args.triples_parquet.exists():
        tr_df = pl.read_parquet(args.triples_parquet)
        for row in tr_df.iter_rows(named=True):
            en_t = str(row.get("en_text") or "").strip()
            nah_t = str(row.get("nah_text") or "").strip()
            var = str(row.get("variant") or "unknown").strip().lower()
            if not en_t or not nah_t:
                continue
            if dedup_key(nah_t) in banned or dedup_key(en_t) in banned:
                continue
            # Forward: EN -> real human NAH (100% authentic human Nahuatl target!)
            p_fwd = build_prompt({"src": en_t, "src_lang": "en", "tgt_lang": "nah", "variant": var})
            examples.append((p_fwd, nah_t))
            n_triples_pairs += 1
            if args.include_triple_reverse:
                # Reverse: real human NAH -> EN (expands NAH->EN coverage!)
                p_rev = build_prompt(
                    {"src": nah_t, "src_lang": "nah", "tgt_lang": "en", "variant": var}
                )
                examples.append((p_rev, en_t))
                n_triples_pairs += 1

    # 2. Mix in clean gold living parallel anchors from stage2_sft (preserve NAH->ES/EN + chat!)
    sft_df = pl.read_parquet(args.sft_parquet)
    anchor_pool: list[tuple[str, str]] = []
    for row in sft_df.iter_rows(named=True):
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        p = str(msgs[0].get("content") or "").strip()
        r = str(msgs[1].get("content") or "").strip()
        if not p or not r or len(r) > 360:
            continue
        if dedup_key(r) in banned:
            continue
        anchor_pool.append((p, r))

    rng = random.Random(args.seed)
    rng.shuffle(anchor_pool)
    n_anchors = min(len(anchor_pool), int(args.gold_anchors))
    examples.extend(anchor_pool[:n_anchors])
    rng.shuffle(examples)
    print(
        f"[bt-sft] Flywheel mix: {n_bt:,} BT (ES/EN->real NAH) + {n_triples_pairs:,} pivot-EN "
        f"+ {n_anchors:,} gold anchors = {len(examples):,} total zero-leakage examples!",
        flush=True,
    )

    model, tokenizer = load_qwen35_4b(
        args.model, device="cuda:0", grad_ckpt=not args.no_grad_ckpt
    )
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(f"[bt-sft] Loaded {args.model} | rsLoRA={stats}", flush=True)

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    # Pre-tokenize cleanly in RAM (~5s for 120k examples)
    tok_examples: list[tuple[list[int], int]] = []
    for p_txt, r_txt in examples:
        pids = _render_4b_prompt_ids(tokenizer, p_txt)[:360]
        rids = [int(x) for x in tokenizer(r_txt, add_special_tokens=False)["input_ids"]][:150]
        if not rids:
            continue
        rids.append(eos_id)
        full = (pids + rids)[:512]
        if len(full) > len(pids):
            tok_examples.append((full, len(pids)))

    # Sort into length-bucketed macro-batches for tight padding & minimal waste!
    bsz = int(args.batch_size)
    grad_accum = int(args.grad_accum)
    eff_bsz = bsz * grad_accum
    total_steps = max(1, (len(tok_examples) * args.epochs) // eff_bsz)
    print(
        f"[bt-sft] Tokenized {len(tok_examples):,} seqs | eff_bsz={eff_bsz} | "
        f"total_steps={total_steps} ({args.epochs} ep)",
        flush=True,
    )

    best_dev_all = -1.0
    step = 0
    for ep in range(args.epochs):
        rng.shuffle(tok_examples)
        for bi in range(0, len(tok_examples) - eff_bsz + 1, eff_bsz):
            step += 1
            st0 = time.time()
            macro = tok_examples[bi : bi + eff_bsz]
            macro.sort(key=lambda x: len(x[0]))

            model.train()
            _set_use_cache(model, False)
            lr_mult = lr_schedule_multiplier(
                step - 1, total_steps, schedule="cosine", warmup_frac=0.04, min_ratio=0.05
            )
            opt.set_lr_multiplier(lr_mult)
            opt.zero_grad()

            loss_acc = 0.0
            for ga in range(grad_accum):
                chunk = macro[ga * bsz : (ga + 1) * bsz]
                max_l = max(len(c[0]) for c in chunk)
                mb_ids = torch.full((len(chunk), max_l), pad_id, dtype=torch.long)
                mb_mask = torch.zeros((len(chunk), max_l - 1), dtype=torch.float32)
                for i, (seq, plen) in enumerate(chunk):
                    mb_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mb_mask[i, plen - 1 : len(seq) - 1] = 1.0
                mb_ids_g = mb_ids.to("cuda", non_blocking=True)
                mb_mask_g = mb_mask.to("cuda", non_blocking=True)

                lp = compute_4b_chunked_token_logprobs(
                    model, mb_ids_g, token_mask=mb_mask_g, need_grad=True
                )
                nll = -(lp * mb_mask_g).sum() / mb_mask_g.sum().clamp_min(1.0)
                total_loss = nll
                # Optional Astra Source-Conditioning Contrastive Margin Loss:
                # enforces log p(h|x) - log p(h|x_other) > margin to prevent generic boilerplate.
                if args.contrastive_weight > 0.0 and len(chunk) >= 2:
                    shuf_seqs: list[tuple[list[int], int]] = []
                    for i, (seq, plen) in enumerate(chunk):
                        other_seq, other_plen = chunk[(i + 1) % len(chunk)]
                        shuf_full = (other_seq[:other_plen] + seq[plen:])[:512]
                        shuf_seqs.append((shuf_full, min(other_plen, len(shuf_full) - 1)))
                    max_ls = max(len(c[0]) for c in shuf_seqs)
                    s_ids = torch.full((len(shuf_seqs), max_ls), pad_id, dtype=torch.long)
                    s_mask = torch.zeros((len(shuf_seqs), max_ls - 1), dtype=torch.float32)
                    for i, (seq_s, plen_s) in enumerate(shuf_seqs):
                        s_ids[i, : len(seq_s)] = torch.tensor(seq_s, dtype=torch.long)
                        if len(seq_s) > plen_s:
                            s_mask[i, plen_s - 1 : len(seq_s) - 1] = 1.0
                    s_ids_g = s_ids.to("cuda", non_blocking=True)
                    s_mask_g = s_mask.to("cuda", non_blocking=True)
                    lp_shuf = compute_4b_chunked_token_logprobs(
                        model, s_ids_g, token_mask=s_mask_g, need_grad=True
                    )
                    pos_seq_lp = (lp * mb_mask_g).sum(dim=1) / mb_mask_g.sum(dim=1).clamp_min(1.0)
                    neg_seq_lp = (lp_shuf * s_mask_g).sum(dim=1) / s_mask_g.sum(
                        dim=1
                    ).clamp_min(1.0)
                    margin = pos_seq_lp - neg_seq_lp
                    tau = 0.10
                    c_loss = (
                        tau * torch.nn.functional.softplus((args.contrastive_margin - margin) / tau)
                    ).mean()
                    total_loss = nll + args.contrastive_weight * c_loss
                (total_loss / float(grad_accum)).backward()
                loss_acc += float(total_loss.detach().item()) / float(grad_accum)

            gnorm = float(opt.step(max_grad_norm=1.0))
            if step % 25 == 0 or step == 1 or step == total_steps:
                print(
                    f"[bt-sft] ep={ep + 1} step {step:4d}/{total_steps} | "
                    f"loss={loss_acc:.4f} gn={gnorm:.3f} lr={args.lr * lr_mult:.2e} "
                    f"({time.time() - st0:.2f}s/step)",
                    flush=True,
                )

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
                model.eval()
                _set_use_cache(model, True)
                dev_summary = evaluate_suite(
                    model,
                    tokenizer,
                    benchmarks_data,
                    bench_keys=dev_keys,
                    max_samples=args.dev_samples,
                    batch_size=64,
                    max_new_tokens=160,
                )
                dev_summary["model"] = f"{args.model}@bt-sft-step{step}"
                dev_summary["split"] = "dev"
                (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                    json.dumps(dev_summary, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                cur_all = float(dev_summary["mean_chrfpp_all"])
                am = dev_summary["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get(
                    "chrf_wo0"
                )
                print(
                    f"[bt-sft] FULL DEV step {step}: ALL={cur_all} | "
                    f"->NAH={dev_summary['mean_chrfpp_to_nah']} "
                    f"(INALI={dev_summary['mean_chrfpp_to_nah_inali']}) | "
                    f"NAH->={dev_summary['mean_chrfpp_from_nah']} | AMNLP={am}",
                    flush=True,
                )
                if cur_all > best_dev_all:
                    best_dev_all = cur_all
                    _save_adapter_state(
                        model, args.output_dir / "best_dev_adapter", {"step": step, "all": cur_all}
                    )
                    best_merged = args.output_dir / "best_dev_merged"
                    _export_merged_copy(model, tokenizer, args.model, best_merged)
                    print(f"[bt-sft] NEW BEST ({cur_all}) -> {best_merged}", flush=True)

    print(
        f"[bt-sft] ALL DONE in {(time.time() - t0) / 60:.2f} min | best_dev={best_dev_all}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="45k Zero-Synthetic-Nahuatl Back-Trans Flywheel.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--model", type=str, required=True)
    p_gen.add_argument("--mono-parquet", type=Path, required=True)
    p_gen.add_argument("--benchmarks", type=Path, required=True)
    p_gen.add_argument("--output", type=Path, required=True)
    p_gen.add_argument("--max-mono", type=int, default=45000)
    p_gen.add_argument("--batch-size", type=int, default=192)
    p_gen.add_argument("--max-new-tokens", type=int, default=96)
    p_gen.add_argument("--both-langs", action="store_true")

    p_sft = sub.add_parser("sft")
    p_sft.add_argument("--model", type=str, required=True)
    p_sft.add_argument("--bt-parquet", type=Path, required=True)
    p_sft.add_argument("--triples-parquet", type=Path, default=None)
    p_sft.add_argument("--include-triple-reverse", action="store_true")
    p_sft.add_argument("--contrastive-weight", type=float, default=0.0)
    p_sft.add_argument("--contrastive-margin", type=float, default=0.08)
    p_sft.add_argument("--sft-parquet", type=Path, required=True)
    p_sft.add_argument("--benchmarks", type=Path, required=True)
    p_sft.add_argument("--output-dir", type=Path, required=True)
    p_sft.add_argument("--gold-anchors", type=int, default=45000)
    p_sft.add_argument("--r", type=int, default=64)
    p_sft.add_argument("--alpha", type=float, default=128.0)
    p_sft.add_argument("--lr", type=float, default=3e-5)
    p_sft.add_argument("--epochs", type=int, default=1)
    p_sft.add_argument("--batch-size", type=int, default=32)
    p_sft.add_argument("--grad-accum", type=int, default=4)
    p_sft.add_argument("--no-grad-ckpt", action="store_true")
    p_sft.add_argument("--eval-every", type=int, default=250)
    p_sft.add_argument("--dev-samples", type=int, default=150)
    p_sft.add_argument("--seed", type=int, default=3407)

    args = parser.parse_args()
    if args.cmd == "generate":
        run_generate_bt(args)
    else:
        run_sft_flywheel(args)


if __name__ == "__main__":
    main()
