"""GLM-5.2 / Qwen4 Frontier Super-Batch vLLM + F.grouped_mm GSPO RL Orchestrator.

Zero-OOM, zero-dependency-clash, embarrassingly parallel MoE RL engine for 1× B300:
  - Phase A (`vLLM 0.35.0` subprocess in `/root/vllm-venv`):
      Blasts out a super-batch of `512` prompts × `G=8` = `4,096` rollouts (either direct
      `reasoning_effort="off"` OR `Tlahtolli-R1` `<think>` morphological reasoning `"low"`)
      + full zero-leakage `dev` eval (`2,100` sentences) + qualitative traces in ~45-60s!
      Hot-loads the live `r_dense=64` PEFT rsLoRA adapter (`~480 MB`, 0.2s) with zero 103GB merge.
  - Phase B (PyTorch `2.15+cu132` trainer subprocess):
      Scores verifiable rewards (`chrF++` + `INALI` + accent-insensitive anti-copy + dialect purity
      + `<think>`-aware format), runs DAPO dynamic filtering + Dr.GRPO advantages, computes exact
      `π_old` and zero-memory exact `π_ref` (`disable_qwen4_rslora`), runs ~32 mini-batch GSPO
      sequence-clipped updates (`eps_low=0.015, eps_high=0.025`, Schulman k3 KL, persistent FP32
      AdamW state), and exports updated `latest_peft/` + `latest_delta/` for the next vLLM round!
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import clean_generation
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    disable_qwen4_rslora,
    load_qwen4_delta_checkpoint,
    load_qwen4_text_lm,
    merge_qwen4_moe_rslora,
    save_qwen4_delta_checkpoint,
)
from tlahtolli_train.qwen4_gspo import (
    build_zero_leakage_rl_pool,
    compute_chunked_token_logprobs,
    compute_dr_grpo_advantages,
    compute_gspo_sequence_loss,
    compute_translation_reward,
)

VLLM_TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def export_peft_rslora_for_vllm(
    model: Any,
    out_dir: Path,
    *,
    r_dense: int,
    alpha_dense: float,
) -> dict[str, Any]:
    """Export all `LinearRsLoRA` weights in standard HF PEFT (`use_rslora=True`) format for vLLM."""
    import torch
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    n_modules = 0
    for name, mod in model.named_modules():
        if getattr(mod, "_tlahtolli_rslora_kind", "") == "linear":
            prefix = f"base_model.model.{name}"
            tensors[f"{prefix}.lora_A.weight"] = (
                mod.lora_A.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            )
            tensors[f"{prefix}.lora_B.weight"] = (
                mod.lora_B.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            )
            n_modules += 1

    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": None,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": int(r_dense),
        "lora_alpha": float(alpha_dense),
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "use_rslora": True,
        "target_modules": VLLM_TARGET_MODULES,
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"peft_modules": n_modules, "num_tensors": len(tensors), "out_dir": str(out_dir)}


def score_r1_rollout(
    raw_text: str,
    *,
    src_text: str,
    reference: str,
    src_lang: str,
    tgt_lang: str,
    variant: str,
    reasoning_effort: str,
) -> dict[str, float]:
    """Verifiable reward supporting both direct (`off`) and `<think>...</think>` R1 (`low`) mode."""
    if reasoning_effort == "low":
        # In R1 mode, Qwen4's prompt ends with `<think>\n`, so the completion should emit
        # concise morphological reasoning followed by `</think>\n<translation>`.
        has_close = "</think>" in raw_text
        if not has_close:
            # Unclosed thinking (ran out of tokens without producing a final translation) -> 0!
            return {"total": 0.0, "chrfpp": 0.0, "bridge": 0.0, "purity": 0.0, "format": 0.0}
        think_part, answer_part = raw_text.split("</think>", 1)
        clean_ans = clean_generation(answer_part)
        if not clean_ans:
            return {"total": 0.0, "chrfpp": 0.0, "bridge": 0.0, "purity": 0.0, "format": 0.0}
        # Grade ONLY the final translation after </think>, with a small concise-think bonus!
        base = compute_translation_reward(
            clean_ans,
            src_text=src_text,
            reference=reference,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            variant=variant,
        )
        think_words = len(think_part.split())
        if think_words > 180:
            base["total"] = max(0.0, base["total"] - 0.08)
        return base

    return compute_translation_reward(
        raw_text,
        src_text=src_text,
        reference=reference,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        variant=variant,
    )


def cmd_train_round(args: argparse.Namespace) -> None:
    """Phase B worker: run mini-batch GSPO gradient updates on a vLLM-generated super-batch."""
    import torch

    t0 = time.time()
    torch.manual_seed(args.seed + args.round_idx)
    torch.cuda.manual_seed_all(args.seed + args.round_idx)

    rows: list[dict[str, Any]] = [
        json.loads(ln)
        for ln in args.rollouts_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not rows:
        msg = f"No rollouts found in {args.rollouts_jsonl}"
        raise RuntimeError(msg)

    reward_dicts = [
        score_r1_rollout(
            str(r["raw_text"]),
            src_text=str(r["src_text"]),
            reference=str(r["reference"]),
            src_lang=str(r["src_lang"]),
            tgt_lang=str(r["tgt_lang"]),
            variant=str(r["variant"]),
            reasoning_effort=args.reasoning_effort,
        )
        for r in rows
    ]
    rewards = [d["total"] for d in reward_dicts]
    mean_r = sum(rewards) / float(len(rewards))
    mean_chrf = sum(d["chrfpp"] for d in reward_dicts) / float(len(reward_dicts))
    mean_purity = sum(d["purity"] for d in reward_dicts) / float(len(reward_dicts))

    advantages, keep_mask = compute_dr_grpo_advantages(
        rewards, args.group_size, min_reward_std=args.min_reward_std
    )
    kept_indices = [i for i, k in enumerate(keep_mask) if k]
    kept_frac = len(kept_indices) / float(len(keep_mask))
    print(
        f"[superbatch-train] Round {args.round_idx}/{args.num_rounds} | "
        f"rollouts={len(rows):,} kept={len(kept_indices):,} ({kept_frac:.0%}) | "
        f"R={mean_r:.4f} chrF={mean_chrf:.3f} pur={mean_purity:.3f}",
        flush=True,
    )
    if not kept_indices:
        return

    # Load frozen merged base + vLLM-compatible dense rsLoRA (r_expert=0, routers frozen!)
    model, tokenizer, mem = load_qwen4_text_lm(
        args.model,
        device="cuda:0",
        gradient_checkpointing=True,
        ple_on_gpu=args.ple_on_gpu,
    )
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

    latest_delta_dir = args.output_dir / "latest_delta"
    if (latest_delta_dir / "qwen4_delta.safetensors").exists():
        load_qwen4_delta_checkpoint(model, latest_delta_dir)
        print(f"[superbatch-train] Resumed delta from {latest_delta_dir}", flush=True)
    else:
        print(f"[superbatch-train] Fresh dense RL rsLoRA: {rl_stats} | {mem}", flush=True)

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )
    opt_state_path = args.output_dir / "opt_state.pt"
    if opt_state_path.exists():
        saved_opt: dict[str, Any] = torch.load(
            opt_state_path, map_location="cuda", weights_only=True
        )
        for inner_opt, sd in zip(opt.optimizers, saved_opt["optimizers"], strict=True):
            inner_opt.load_state_dict(sd)
        for (_, master_p), m_data in zip(opt.master_pairs, saved_opt["masters"], strict=True):
            master_p.data.copy_(m_data.to(device=master_p.device, dtype=master_p.dtype))

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    # Pack kept sequences sorted by length for minimal right-padding waste!
    kept_records: list[tuple[list[int], int, float]] = []
    for idx in kept_indices:
        pids = [int(x) for x in rows[idx]["prompt_ids"]]
        cids = [int(x) for x in rows[idx]["comp_ids"]]
        if not cids:
            continue
        full = (pids + cids)[:640]
        if len(full) <= len(pids):
            continue
        kept_records.append((full, len(pids), advantages[idx]))
    kept_records.sort(key=lambda x: len(x[0]))

    # Partition into mini-batches of `train_batch_seqs` (each processed in microbatches)
    model.train()
    model.config.use_cache = False
    n_total = len(kept_records)
    n_batches = max(1, math.ceil(n_total / float(args.train_batch_seqs)))

    # Precompute exact π_old and zero-memory exact π_ref per mini-batch before updating!
    batches_prepared: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = []
    for b_idx in range(n_batches):
        sl = kept_records[b_idx * args.train_batch_seqs : (b_idx + 1) * args.train_batch_seqs]
        max_l = max(len(s[0]) for s in sl)
        ids_t = torch.full((len(sl), max_l), pad_id, dtype=torch.long)
        mask_t = torch.zeros((len(sl), max_l - 1), dtype=torch.float32)
        adv_t = torch.tensor([s[2] for s in sl], dtype=torch.float32)
        for i, (seq, plen, _) in enumerate(sl):
            ids_t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask_t[i, plen - 1 : len(seq) - 1] = 1.0

        old_chunks: list[torch.Tensor] = []
        ref_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for ms in range(0, len(sl), args.microbatch_seqs):
                me = min(ms + args.microbatch_seqs, len(sl))
                mb_ids = ids_t[ms:me].to("cuda", non_blocking=True)
                old_chunks.append(
                    compute_chunked_token_logprobs(model, mb_ids, need_grad=False).cpu()
                )
            with disable_qwen4_rslora(model):
                for ms in range(0, len(sl), args.microbatch_seqs):
                    me = min(ms + args.microbatch_seqs, len(sl))
                    mb_ids = ids_t[ms:me].to("cuda", non_blocking=True)
                    ref_chunks.append(
                        compute_chunked_token_logprobs(model, mb_ids, need_grad=False).cpu()
                    )
        batches_prepared.append(
            (ids_t, mask_t, torch.cat(old_chunks, dim=0), torch.cat(ref_chunks, dim=0), adv_t)
        )

    # Shuffle mini-batch order for SGD decorrelation while keeping length-tight mini-batches!
    order = torch.randperm(len(batches_prepared)).tolist()
    total_global_steps = max(1, args.num_rounds * len(batches_prepared))
    base_global_step = (args.round_idx - 1) * len(batches_prepared)

    kl_sum = 0.0
    clip_sum = 0.0
    gnorm_sum = 0.0
    for step_in_round, b_idx in enumerate(order):
        ids_t, mask_t, old_t, ref_t, adv_t = batches_prepared[b_idx]
        gstep = base_global_step + step_in_round
        lr_mult = lr_schedule_multiplier(
            gstep, total_global_steps, schedule="cosine", warmup_frac=0.05, min_ratio=0.1
        )
        opt.set_lr_multiplier(lr_mult)
        opt.zero_grad()

        b_n = int(ids_t.shape[0])
        b_kl = 0.0
        b_clip = 0.0
        for ms in range(0, b_n, args.microbatch_seqs):
            me = min(ms + args.microbatch_seqs, b_n)
            w = float(me - ms) / float(b_n)
            mb_ids = ids_t[ms:me].to("cuda", non_blocking=True)
            mb_mask = mask_t[ms:me].to("cuda", non_blocking=True)
            mb_old = old_t[ms:me].to("cuda", non_blocking=True)
            mb_ref = ref_t[ms:me].to("cuda", non_blocking=True)
            mb_adv = adv_t[ms:me].to("cuda", non_blocking=True)

            cur_lp = compute_chunked_token_logprobs(model, mb_ids, need_grad=True)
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
            (loss * w).backward()
            b_kl += st["kl_mean"] * w
            b_clip += st["clip_frac"] * w

        gnorm = opt.step(max_grad_norm=1.0)
        kl_sum += b_kl
        clip_sum += b_clip
        if math.isfinite(gnorm):
            gnorm_sum += gnorm

    n_upd = max(1, len(order))
    mean_kl = kl_sum / float(n_upd)
    mean_clip = clip_sum / float(n_upd)
    mean_gnorm = gnorm_sum / float(n_upd)

    meta = {
        "round": args.round_idx,
        "updates_in_round": n_upd,
        "reward_mean": round(mean_r, 5),
        "chrfpp_mean": round(mean_chrf, 5),
        "purity_mean": round(mean_purity, 5),
        "kept_frac": round(kept_frac, 4),
        "kl_mean": round(mean_kl, 5),
        "clip_frac": round(mean_clip, 5),
        "grad_norm_mean": round(mean_gnorm, 4),
        "reasoning_effort": args.reasoning_effort,
    }
    save_qwen4_delta_checkpoint(model, latest_delta_dir, rl_cfg, meta)
    save_qwen4_delta_checkpoint(
        model, args.output_dir / f"round_{args.round_idx:03d}_delta", rl_cfg, meta
    )
    torch.save(
        {
            "optimizers": [o.state_dict() for o in opt.optimizers],
            "masters": [mp.detach().cpu() for _, mp in opt.master_pairs],
        },
        opt_state_path,
    )

    if args.merge_for_vllm:
        import shutil

        mt0 = time.time()
        live_dir = args.output_dir / "live_merged"
        live_dir.mkdir(parents=True, exist_ok=True)
        for old_f in live_dir.glob("*.safetensors*"):
            old_f.unlink()
        merge_qwen4_moe_rslora(model)
        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = False
        model.save_pretrained(live_dir, safe_serialization=True)
        tokenizer.save_pretrained(live_dir)
        base_dir = Path(args.model)
        if base_dir.is_dir():
            for py_f in base_dir.glob("*.py"):
                dst = live_dir / py_f.name
                if not dst.exists():
                    shutil.copy2(py_f, dst)
        export_msg = f"merged live_merged/ in {time.time() - mt0:.1f}s"
    else:
        export_peft_rslora_for_vllm(
            model,
            args.output_dir / "latest_peft",
            r_dense=args.rl_r_dense,
            alpha_dense=args.rl_alpha_dense,
        )
        export_msg = "exported latest_peft/"

    log_path = args.output_dir / "superbatch_metrics.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "train_round", **meta}) + "\n")

    print(
        f"[superbatch-train] Round {args.round_idx} DONE in {time.time() - t0:.1f}s | "
        f"updates={n_upd} kl={mean_kl:.4f} clip={mean_clip:.2%} gnorm={mean_gnorm:.3f} | "
        f"{export_msg}",
        flush=True,
    )


def cmd_orchestrate(args: argparse.Namespace) -> None:
    """Top-level GLM-5.2 Super-Batch orchestrator alternating vLLM rollouts & PyTorch GSPO."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pool = build_zero_leakage_rl_pool(
        args.sft_parquet,
        args.extra_sft_parquet,
        args.benchmarks,
        max_prompts=args.max_prompts,
        seed=args.seed,
    )
    if not pool:
        msg = "Empty RL prompt pool!"
        raise RuntimeError(msg)
    print(f"[superbatch] Curated {len(pool):,} zero-leakage living prompts.", flush=True)

    import shutil

    best_dev_all = -1.0
    cursor = 0
    for r_idx in range(1, args.num_rounds + 1):
        rt0 = time.time()
        round_prompts = [pool[(cursor + j) % len(pool)] for j in range(args.prompts_per_round)]
        cursor += args.prompts_per_round

        prompts_jsonl = args.output_dir / f"round_{r_idx:03d}_prompts.jsonl"
        rollouts_jsonl = args.output_dir / f"round_{r_idx:03d}_rollouts.jsonl"
        with prompts_jsonl.open("w", encoding="utf-8") as fh:
            for it in round_prompts:
                fh.write(
                    json.dumps(
                        {
                            "prompt_text": it.prompt_text,
                            "src_text": it.src_text,
                            "reference": it.reference,
                            "src_lang": it.src_lang,
                            "tgt_lang": it.tgt_lang,
                            "variant": it.variant,
                            "source_name": it.source_name,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        live_merged = args.output_dir / "live_merged"
        peft_dir = args.output_dir / "latest_peft"
        use_merged = args.merge_for_vllm and (live_merged / "config.json").exists()
        active_model = str(live_merged) if use_merged else args.model
        lora_args = (
            []
            if args.merge_for_vllm
            else (
                ["--lora-dir", str(peft_dir)] if (peft_dir / "adapter_config.json").exists() else []
            )
        )

        # Phase A (+ bundled Phase C dev eval of previous round when `--merge-for-vllm` is active!)
        prev_r = r_idx - 1
        bundle_eval = (
            args.merge_for_vllm
            and prev_r >= 1
            and args.eval_every > 0
            and (prev_r % args.eval_every == 0)
        )
        if bundle_eval:
            prev_dev_out = args.output_dir / f"round_{prev_r:03d}_dev.json"
            prev_traces_out = args.output_dir / f"round_{prev_r:03d}_traces.json"
            roll_cmd = [
                str(args.vllm_python),
                "-u",
                "-m",
                "tlahtolli_train.vllm_qwen4_rollout",
                "rollout-and-eval",
                "--model",
                active_model,
                "--prompts-jsonl",
                str(prompts_jsonl),
                "--out-jsonl",
                str(rollouts_jsonl),
                "--group-size",
                str(args.group_size),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--eval-max-new-tokens",
                str(max(160, args.max_new_tokens)),
                "--temperature",
                str(args.temperature),
                "--top-p",
                str(args.top_p),
                "--reasoning-effort",
                args.reasoning_effort,
                "--benchmarks",
                str(args.benchmarks),
                "--dev-out",
                str(prev_dev_out),
                "--traces-out",
                str(prev_traces_out),
                "--dev-samples",
                str(args.dev_samples),
            ]
            print(
                f"[superbatch] === Round {r_idx}/{args.num_rounds}: "
                f"Phase A+C (vLLM eval R{prev_r} + rollout R{r_idx}) ===",
                flush=True,
            )
            subprocess.run(roll_cmd, check=True)
            dev_summary = json.loads(prev_dev_out.read_text(encoding="utf-8"))
            cur_all = float(dev_summary["mean_chrfpp_all"])
            if cur_all > best_dev_all:
                best_dev_all = cur_all
                best_delta = args.output_dir / "best_dev_delta"
                if best_delta.exists():
                    shutil.rmtree(best_delta)
                shutil.copytree(args.output_dir / f"round_{prev_r:03d}_delta", best_delta)
                print(
                    f"[superbatch] NEW BEST FULL DEV R{prev_r} ({cur_all}) -> {best_delta}",
                    flush=True,
                )
        else:
            roll_cmd = [
                str(args.vllm_python),
                "-u",
                "-m",
                "tlahtolli_train.vllm_qwen4_rollout",
                "rollout",
                "--model",
                active_model,
                "--prompts-jsonl",
                str(prompts_jsonl),
                "--out-jsonl",
                str(rollouts_jsonl),
                "--group-size",
                str(args.group_size),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--temperature",
                str(args.temperature),
                "--top-p",
                str(args.top_p),
                "--reasoning-effort",
                args.reasoning_effort,
                *lora_args,
            ]
            print(
                f"[superbatch] === Round {r_idx}/{args.num_rounds}: Phase A (vLLM rollout) ===",
                flush=True,
            )
            subprocess.run(roll_cmd, check=True)

        # Phase B: PyTorch F.grouped_mm Mini-Batch GSPO Updates
        train_cmd = [
            sys.executable,
            "-u",
            "-m",
            "tlahtolli_train.qwen4_superbatch_gspo",
            "train-round",
            "--model",
            args.model,
            "--rollouts-jsonl",
            str(rollouts_jsonl),
            "--output-dir",
            str(args.output_dir),
            "--round-idx",
            str(r_idx),
            "--num-rounds",
            str(args.num_rounds),
            "--group-size",
            str(args.group_size),
            "--train-batch-seqs",
            str(args.train_batch_seqs),
            "--microbatch-seqs",
            str(args.microbatch_seqs),
            "--rl-r-dense",
            str(args.rl_r_dense),
            "--rl-alpha-dense",
            str(args.rl_alpha_dense),
            "--rl-r-expert",
            str(args.rl_r_expert),
            "--rl-alpha-expert",
            str(args.rl_alpha_expert),
            "--lr",
            str(args.lr),
            "--eps-low",
            str(args.eps_low),
            "--eps-high",
            str(args.eps_high),
            "--beta-kl",
            str(args.beta_kl),
            "--min-reward-std",
            str(args.min_reward_std),
            "--reasoning-effort",
            args.reasoning_effort,
            "--seed",
            str(args.seed),
            *(["--ple-on-gpu"] if args.ple_on_gpu else []),
            *(["--merge-for-vllm"] if args.merge_for_vllm else []),
        ]
        print(
            f"[superbatch] === Round {r_idx}/{args.num_rounds}: Phase B (GSPO train) ===",
            flush=True,
        )
        subprocess.run(train_cmd, check=True)

        # Phase C: Standalone eval on final round (or every eval_every rounds when not bundled)
        need_post_eval = args.eval_every > 0 and (
            (not args.merge_for_vllm and (r_idx % args.eval_every == 0 or r_idx == args.num_rounds))
            or (args.merge_for_vllm and r_idx == args.num_rounds)
        )
        if need_post_eval:
            dev_out = args.output_dir / f"round_{r_idx:03d}_dev.json"
            traces_out = args.output_dir / f"round_{r_idx:03d}_traces.json"
            eval_model = str(live_merged) if args.merge_for_vllm else args.model
            eval_lora = [] if args.merge_for_vllm else ["--lora-dir", str(peft_dir)]
            eval_cmd = [
                str(args.vllm_python),
                "-u",
                "-m",
                "tlahtolli_train.vllm_qwen4_rollout",
                "eval",
                "--model",
                eval_model,
                *eval_lora,
                "--benchmarks",
                str(args.benchmarks),
                "--traces-out",
                str(traces_out),
                "--dev-out",
                str(dev_out),
                "--dev-samples",
                str(args.dev_samples),
                "--max-new-tokens",
                str(max(160, args.max_new_tokens)),
                "--reasoning-effort",
                args.reasoning_effort,
            ]
            print(f"[superbatch] === Round {r_idx}: Phase C (vLLM full dev eval) ===", flush=True)
            subprocess.run(eval_cmd, check=True)
            dev_summary = json.loads(dev_out.read_text(encoding="utf-8"))
            cur_all = float(dev_summary["mean_chrfpp_all"])
            if cur_all > best_dev_all:
                best_dev_all = cur_all
                if args.merge_for_vllm:
                    best_delta = args.output_dir / "best_dev_delta"
                    if best_delta.exists():
                        shutil.rmtree(best_delta)
                    shutil.copytree(args.output_dir / f"round_{r_idx:03d}_delta", best_delta)
                    print(
                        f"[superbatch] NEW BEST FULL DEV R{r_idx} ({cur_all}) -> {best_delta}",
                        flush=True,
                    )
                else:
                    best_peft = args.output_dir / "best_dev_peft"
                    if best_peft.exists():
                        shutil.rmtree(best_peft)
                    shutil.copytree(args.output_dir / "latest_peft", best_peft)
                    print(
                        f"[superbatch] NEW BEST FULL DEV ({cur_all}) -> {best_peft}",
                        flush=True,
                    )

        print(
            f"[superbatch] Round {r_idx}/{args.num_rounds} total elapsed: "
            f"{(time.time() - rt0) / 60.0:.2f} min",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Super-Batch vLLM + GSPO MoE RL Orchestrator.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train-round")
    p_tr.add_argument("--model", type=str, required=True)
    p_tr.add_argument("--rollouts-jsonl", type=Path, required=True)
    p_tr.add_argument("--output-dir", type=Path, required=True)
    p_tr.add_argument("--round-idx", type=int, required=True)
    p_tr.add_argument("--num-rounds", type=int, required=True)
    p_tr.add_argument("--group-size", type=int, default=8)
    p_tr.add_argument("--train-batch-seqs", type=int, default=128)
    p_tr.add_argument("--microbatch-seqs", type=int, default=16)
    p_tr.add_argument("--rl-r-dense", type=int, default=64)
    p_tr.add_argument("--rl-alpha-dense", type=float, default=128.0)
    p_tr.add_argument("--rl-r-expert", type=int, default=0)
    p_tr.add_argument("--rl-alpha-expert", type=float, default=0.0)
    p_tr.add_argument("--lr", type=float, default=1.5e-5)
    p_tr.add_argument("--eps-low", type=float, default=0.015)
    p_tr.add_argument("--eps-high", type=float, default=0.025)
    p_tr.add_argument("--beta-kl", type=float, default=0.02)
    p_tr.add_argument("--min-reward-std", type=float, default=0.01)
    p_tr.add_argument("--reasoning-effort", choices=["off", "low"], default="off")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--ple-on-gpu", action="store_true")
    p_tr.add_argument("--merge-for-vllm", action="store_true")

    p_or = sub.add_parser("run")
    p_or.add_argument("--model", type=str, required=True)
    p_or.add_argument("--vllm-python", type=Path, default=Path("/root/vllm-venv/bin/python"))
    p_or.add_argument("--sft-parquet", type=Path, required=True)
    p_or.add_argument("--extra-sft-parquet", type=Path, default=None)
    p_or.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    p_or.add_argument("--output-dir", type=Path, required=True)
    p_or.add_argument("--num-rounds", type=int, default=12)
    p_or.add_argument("--prompts-per-round", type=int, default=512)
    p_or.add_argument("--group-size", type=int, default=8)
    p_or.add_argument("--train-batch-seqs", type=int, default=128)
    p_or.add_argument("--microbatch-seqs", type=int, default=16)
    p_or.add_argument("--rl-r-dense", type=int, default=64)
    p_or.add_argument("--rl-alpha-dense", type=float, default=128.0)
    p_or.add_argument("--rl-r-expert", type=int, default=0)
    p_or.add_argument("--rl-alpha-expert", type=float, default=0.0)
    p_or.add_argument("--max-prompts", type=int, default=12000)
    p_or.add_argument("--max-new-tokens", type=int, default=96)
    p_or.add_argument("--temperature", type=float, default=0.85)
    p_or.add_argument("--top-p", type=float, default=0.95)
    p_or.add_argument("--lr", type=float, default=1.5e-5)
    p_or.add_argument("--eps-low", type=float, default=0.015)
    p_or.add_argument("--eps-high", type=float, default=0.025)
    p_or.add_argument("--beta-kl", type=float, default=0.02)
    p_or.add_argument("--min-reward-std", type=float, default=0.01)
    p_or.add_argument("--eval-every", type=int, default=2)
    p_or.add_argument("--dev-samples", type=int, default=150)
    p_or.add_argument("--reasoning-effort", choices=["off", "low"], default="off")
    p_or.add_argument("--seed", type=int, default=42)
    p_or.add_argument("--ple-on-gpu", action="store_true")
    p_or.add_argument("--merge-for-vllm", action="store_true")

    args = parser.parse_args()
    if args.cmd == "train-round":
        cmd_train_round(args)
    elif args.cmd == "run":
        cmd_orchestrate(args)


if __name__ == "__main__":
    main()
