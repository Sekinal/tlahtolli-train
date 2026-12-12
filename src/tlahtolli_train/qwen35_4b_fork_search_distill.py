"""Wave-2 Wild Moonshot: AlphaZero Counterfactual Fork-Search Value Distillation for Qwen3.5-4B.

Validated by our `G_FORK_128` diagnostic:
  - Forward (`RL6A S60`): `G_fork = +3.809 chrF++` (53.1% of sentences improve >+0.5 from 1 token!)
  - Reverse (`RL6B S50`): `G_fork = +4.783 chrF++` (49.2% of sentences improve >+0.5 from 1 token!)
  (Both crushed Astra's `>3.0` "Prioritize Aggressively" threshold!)

Exact Algorithm (Astra Section C1-C5, 100% ZERO synthetic Nahuatl SFT targets!):
  Phase 1 — Distributed / Fast vLLM Fork Discovery & Action-Value Table Construction:
    1. On `N` authentic zero-leakage living pairs `(x, h)` (from `stage2_sft` + `pivot_es_source`,
       balanced across `->NAH` and `NAH->`), generate the student's greedy translation with top-10
       per-token logprobs via `vLLM 0.30.0`.
    2. Identify up to `max_forks=2` high-uncertainty early decision positions `t` (logit gap <= 1.5,
       spaced >= 3 tokens apart) and collect the top `A=4` candidate actions `a in A_t` (including
       the student's greedy choice!).
    3. Force each prefix `h_t + [a]` through BOTH the Student AND an independent Specialist (e.g.
       `RL7_TRI S90` + `RL6A_FWD S90` + `BT_RL4S80`) in ONE batched `vLLM` pass (~15s for 12,000
       completions!), scoring each completed translation against authentic human reference `h`:
         `Q(a) = 0.60 * Q_student(a) + 0.40 * Q_specialist(a)` (standardized per fork!).
    4. Filter to consequential forks with `max(Q) - min(Q) >= min_gap` (so every training decision
       genuinely matters!).

  Phase 2 — Exact Action-Value Decision Distillation (NO synthetic Nahuatl SFT!):
    At each consequential fork `(h_t, A_t, Q)`, restrict the student's next-token distribution to
    the explored action set `A_t`:
      `p_theta(a | h_t) = softmax(z_theta(a | h_t) / tau)`
    and minimize:
      `L_search = -sum_{a in A_t} p_theta(a | h_t) * sg(Q_norm(a)) + beta * KL(pi_theta || pi_0)`
    (full-vocab KL at position `t` against frozen base `disable_4b_rslora`, preventing off-support
    logit drift!), mixed with `20%` authentic human replay CE on `stage2_sft`!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from tlahtolli_train.b300_engine import build_frontier_optimizers, lr_schedule_multiplier
from tlahtolli_train.eval_chrf import clean_generation, evaluate_suite
from tlahtolli_train.qwen4_gspo import build_zero_leakage_rl_pool
from tlahtolli_train.qwen35_4b_gspo import (
    _export_merged_copy,
    _render_4b_prompt_ids,
    _save_adapter_state,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)


@dataclass(frozen=True, slots=True)
class ForkValueItem:
    prefix_ids: list[int]
    action_ids: list[int]
    q_values: list[float]  # raw chrF++ [0..100] per action


def _load_authentic_sources(
    sft_parquet: Path,
    benchmarks_path: Path,
    *,
    n_sources: int,
    direction_mode: str,
    seed: int,
) -> list[dict[str, str]]:
    pool = build_zero_leakage_rl_pool(sft_parquet, None, benchmarks_path, seed=seed)
    to_nah = [
        {"prompt": it.prompt_text, "reference": it.reference, "dir": "to_nah"}
        for it in pool
        if it.tgt_lang == "nah" and 12 <= len(it.reference) <= 240
    ]
    from_nah = [
        {"prompt": it.prompt_text, "reference": it.reference, "dir": "from_nah"}
        for it in pool
        if it.src_lang == "nah" and 12 <= len(it.reference) <= 240
    ]
    rng = random.Random(seed)
    rng.shuffle(to_nah)
    rng.shuffle(from_nah)
    if direction_mode == "to_nah":
        return to_nah[:n_sources]
    if direction_mode == "from_nah":
        return from_nah[:n_sources]
    half = n_sources // 2
    out = to_nah[:half] + from_nah[: n_sources - half]
    rng.shuffle(out)
    return out


def build_fork_value_table_vllm(
    student_model: str,
    specialist_model: str | None,
    sources: list[dict[str, str]],
    *,
    max_forks: int = 2,
    actions_per_fork: int = 4,
    max_gap: float = 1.6,
    min_value_gap: float = 3.0,
) -> list[ForkValueItem]:
    """Phase 1: Discover consequential early forks & estimate cross-specialist Q(a) via vLLM."""
    import sacrebleu
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(student_model)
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

    prompt_id_lists: list[list[int]] = []
    for s in sources:
        rendered = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": s["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        prompt_id_lists.append(
            [int(x) for x in tokenizer(rendered, add_special_tokens=False)["input_ids"]][:360]
        )

    # 1. Student greedy pass + fork discovery + student forced continuations
    llm = LLM(
        model=student_model,
        dtype="bfloat16",
        max_model_len=640,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        language_model_only=True,
    )
    base_outs = llm.generate(
        [{"prompt_token_ids": p} for p in prompt_id_lists],
        SamplingParams(temperature=0.0, max_tokens=140, logprobs=max(12, actions_per_fork * 3)),
        use_tqdm=False,
    )

    # Collect forks: (row_id, prefix_ids, action_ids_list, base_score)
    raw_forks: list[tuple[int, list[int], list[int], float]] = []
    alt_jobs: list[tuple[int, int, list[int]]] = []  # (fork_idx, act_slot, full_prefix_plus_action)

    for i, res in enumerate(base_outs):
        out = res.outputs[0]
        tokens = [int(t) for t in out.token_ids]
        base_txt = _dec(tokens)
        base_sc = float(
            sacrebleu.sentence_chrf(base_txt, [sources[i]["reference"]], word_order=2).score
        )

        options: list[tuple[float, int, int, list[int]]] = []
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
                act_list = [chosen, *[a for a, _ in alts[: actions_per_fork - 1]]]
                options.append((alts[0][1], t, chosen, act_list))

        sel_pos: list[int] = []
        for _, t, _chosen, act_list in sorted(options):
            if any(abs(t - p) < 3 for p in sel_pos):
                continue
            sel_pos.append(t)
            prefix = list(prompt_id_lists[i]) + tokens[:t]
            f_idx = len(raw_forks)
            raw_forks.append((i, prefix, act_list, base_sc))
            alt_jobs.extend(
                (f_idx, slot_i, [*prefix, act_list[slot_i]]) for slot_i in range(1, len(act_list))
            )
            if len(sel_pos) >= max_forks:
                break

    # Rollout all forced-action continuations with Student!
    q_student: list[list[float]] = [
        [base_sc] + [0.0] * (len(acts) - 1) for (_r, _p, acts, base_sc) in raw_forks
    ]
    if alt_jobs:
        st_outs = llm.generate(
            [{"prompt_token_ids": req_p} for (_, _, req_p) in alt_jobs],
            SamplingParams(temperature=0.0, max_tokens=140),
            use_tqdm=False,
        )
        for (f_idx, slot_i, _req_p), res in zip(alt_jobs, st_outs, strict=True):
            row_id, prefix, acts, _ = raw_forks[f_idx]
            gen_pref = prefix[len(prompt_id_lists[row_id]) :]
            full_toks = gen_pref + [acts[slot_i]] + [int(t) for t in res.outputs[0].token_ids]
            txt = _dec(full_toks)
            q_student[f_idx][slot_i] = float(
                sacrebleu.sentence_chrf(txt, [sources[row_id]["reference"]], word_order=2).score
            )
    del llm
    torch.cuda.empty_cache()

    # 2. Optional Cross-Specialist Forced Continuations (reduces single-policy bias!)
    q_spec: list[list[float]] | None = None
    if specialist_model:
        all_spec_jobs: list[tuple[int, int, list[int]]] = []
        for f_idx, (_r, prefix, acts, _b) in enumerate(raw_forks):
            for slot_i, act in enumerate(acts):
                all_spec_jobs.append((f_idx, slot_i, [*prefix, act]))
        llm_s = LLM(
            model=specialist_model,
            dtype="bfloat16",
            max_model_len=640,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            language_model_only=True,
        )
        sp_outs = llm_s.generate(
            [{"prompt_token_ids": req_p} for (_, _, req_p) in all_spec_jobs],
            SamplingParams(temperature=0.0, max_tokens=140),
            use_tqdm=False,
        )
        q_spec = [[0.0] * len(acts) for (_r, _p, acts, _b) in raw_forks]
        for (f_idx, slot_i, _req_p), res in zip(all_spec_jobs, sp_outs, strict=True):
            row_id, prefix, acts, _ = raw_forks[f_idx]
            gen_pref = prefix[len(prompt_id_lists[row_id]) :]
            full_toks = gen_pref + [acts[slot_i]] + [int(t) for t in res.outputs[0].token_ids]
            txt = _dec(full_toks)
            q_spec[f_idx][slot_i] = float(
                sacrebleu.sentence_chrf(txt, [sources[row_id]["reference"]], word_order=2).score
            )
        del llm_s
        torch.cuda.empty_cache()

    # Combine Q(a) = 0.60 * Q_student + 0.40 * Q_specialist and filter consequential forks!
    items: list[ForkValueItem] = []
    for f_idx, (_r, prefix, acts, _b) in enumerate(raw_forks):
        qs = q_student[f_idx]
        if q_spec is not None:
            q_comb = [0.60 * qs[k] + 0.40 * q_spec[f_idx][k] for k in range(len(acts))]
        else:
            q_comb = qs
        spread = max(q_comb) - min(q_comb)
        if spread >= min_value_gap:
            items.append(ForkValueItem(prefix, acts, q_comb))

    print(
        f"[fork-distill] Phase 1 DONE in {time.time() - t0:.1f}s | "
        f"raw_forks={len(raw_forks):,} -> consequential={len(items):,} (gap>={min_value_gap})",
        flush=True,
    )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wave-2 AlphaZero Counterfactual Fork-Search Value Distillation"
    )
    parser.add_argument("--phase", choices=["search", "train", "both"], default="both")
    parser.add_argument("--fork-table-json", type=Path, default=None)
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--specialist-model", default=None)
    parser.add_argument("--sft-parquet", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--direction-mode", choices=["both", "to_nah", "from_nah"], default="to_nah"
    )
    parser.add_argument("--n-sources", type=int, default=1600)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--tau", type=float, default=0.7)
    parser.add_argument("--beta-kl", type=float, default=0.03)
    parser.add_argument("--r", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=64.0)
    parser.add_argument("--lr", type=float, default=3.0e-6)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--seed", type=int, default=4201)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    table_path = args.fork_table_json or (args.output_dir / "fork_table.json")
    sources = _load_authentic_sources(
        args.sft_parquet,
        args.benchmarks,
        n_sources=args.n_sources,
        direction_mode=args.direction_mode,
        seed=args.seed,
    )
    print(
        f"[fork-distill] Loaded {len(sources):,} authentic sources ({args.direction_mode})",
        flush=True,
    )

    if args.phase in ("search", "both"):
        # Phase 1: Build exact action-value table with vLLM 0.30.0 and save cleanly to disk!
        fork_items = build_fork_value_table_vllm(
            args.student_model,
            args.specialist_model,
            sources,
            max_forks=2,
            actions_per_fork=4,
            max_gap=1.6,
            min_value_gap=3.0,
        )
        table_path.write_text(
            json.dumps(
                [
                    {"prefix_ids": f.prefix_ids, "action_ids": f.action_ids, "q_values": f.q_values}
                    for f in fork_items
                ]
            ),
            encoding="utf-8",
        )
        print(f"[fork-distill] Saved {len(fork_items):,} forks -> {table_path}", flush=True)
        if args.phase == "search":
            return
    else:
        raw_t = json.loads(table_path.read_text(encoding="utf-8"))
        fork_items = [
            ForkValueItem(r["prefix_ids"], r["action_ids"], r["q_values"]) for r in raw_t
        ]
        print(f"[fork-distill] Loaded {len(fork_items):,} cached forks <- {table_path}", flush=True)

    if len(fork_items) < 32:
        raise RuntimeError(f"Too few consequential forks ({len(fork_items)})")

    # Phase 2: Load trainable student (rsLoRA + grad ckpt) and optimize expected action value!
    model, tokenizer = load_qwen35_4b(args.student_model, device="cuda:0", grad_ckpt=True)
    stats = apply_4b_rslora(model, r=args.r, alpha=args.alpha)
    print(f"[fork-distill] Loaded Student | rsLoRA={stats}", flush=True)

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
    lm_head = model.get_output_embeddings()
    lm_body = getattr(model, "model", model)
    if hasattr(lm_body, "language_model"):
        lm_body = lm_body.language_model

    # Pre-tokenize 20% authentic human replay pool (0% synthetic Nahuatl!)
    replay_toks: list[tuple[list[int], int]] = []
    for s in sources[:512]:
        pids = _render_4b_prompt_ids(tokenizer, s["prompt"])[:340]
        rids = [int(x) for x in tokenizer(s["reference"], add_special_tokens=False)["input_ids"]][
            :120
        ]
        rids.append(eos_id)
        replay_toks.append((pids + rids, len(pids)))

    benchmarks_data: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    dev_keys = [k for k in sorted(benchmarks_data) if "_dev_" in k]

    rng = random.Random(args.seed)
    rng.shuffle(fork_items)
    cur = 0
    rep_cur = 0
    best_metric = -1.0

    for step in range(1, args.steps + 1):
        st0 = time.time()
        model.train()
        _set_use_cache(model, False)
        lr_mult = lr_schedule_multiplier(
            step - 1, args.steps, schedule="cosine", warmup_frac=0.08, min_ratio=0.10
        )
        opt.set_lr_multiplier(lr_mult)
        opt.zero_grad()

        val_loss_acc = 0.0
        kl_acc = 0.0
        for _ in range(args.grad_accum):
            batch = [fork_items[(cur + j) % len(fork_items)] for j in range(args.batch_size)]
            cur += args.batch_size
            max_l = max(len(b.prefix_ids) for b in batch)
            in_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
            in_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
            for i, b in enumerate(batch):
                ln = len(b.prefix_ids)
                # Left-pad so last position `-1` is ALWAYS the exact fork decision state h_t!
                in_ids[i, max_l - ln :] = torch.tensor(b.prefix_ids, dtype=torch.long)
                in_mask[i, max_l - ln :] = 1
            in_ids_g = in_ids.to("cuda", non_blocking=True)
            in_mask_g = in_mask.to("cuda", non_blocking=True)

            # Frozen reference logits at the fork decision position h_t ONLY (`[B, V]`!)
            with torch.inference_mode(), disable_4b_rslora(model):
                ref_h = lm_body(
                    input_ids=in_ids_g, attention_mask=in_mask_g, use_cache=False, return_dict=True
                ).last_hidden_state[:, -1, :]
                ref_logp = F.log_softmax(lm_head(ref_h).float(), dim=-1)

            # Trainable student logits at the exact fork decision position h_t (`[B, V]`!)
            cur_h = lm_body(
                input_ids=in_ids_g, attention_mask=in_mask_g, use_cache=False, return_dict=True
            ).last_hidden_state[:, -1, :]
            cur_logits = lm_head(cur_h).float()
            cur_logp = F.log_softmax(cur_logits, dim=-1)

            # Exact restricted-action expected value loss + exact full-vocab KL(pi_theta || pi_0)!
            batch_search_losses: list[torch.Tensor] = []
            for i, b in enumerate(batch):
                act_idx = torch.tensor(b.action_ids, dtype=torch.long, device="cuda")
                q_t = torch.tensor(b.q_values, dtype=torch.float32, device="cuda") / 100.0
                # Center Q values per fork so positive = better than fork mean
                q_adv = (q_t - q_t.mean()) / q_t.std().clamp_min(0.02)
                p_a = F.softmax(cur_logits[i, act_idx] / args.tau, dim=-1)
                batch_search_losses.append(-(p_a * q_adv).sum())

            loss_search = torch.stack(batch_search_losses).mean()
            # Full-vocab forward KL: sum p_theta * (log p_theta - log p_ref)
            kl_pos = (cur_logp.exp() * (cur_logp - ref_logp)).sum(dim=-1).mean()
            loss_step = loss_search + args.beta_kl * kl_pos

            # 20% authentic human replay CE (keeps fluency & calibration rock-solid!)
            r_batch = [replay_toks[(rep_cur + j) % len(replay_toks)] for j in range(4)]
            rep_cur += 4
            rmax = max(len(c[0]) for c in r_batch)
            r_ids = torch.full((len(r_batch), rmax), pad_id, dtype=torch.long)
            r_mask = torch.zeros((len(r_batch), rmax - 1), dtype=torch.float32)
            for i, (seq, plen) in enumerate(r_batch):
                r_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                r_mask[i, plen - 1 : len(seq) - 1] = 1.0
            r_mask_g = r_mask.to("cuda", non_blocking=True)
            r_lp = compute_4b_chunked_token_logprobs(
                model, r_ids.to("cuda", non_blocking=True), token_mask=r_mask_g, need_grad=True
            )
            r_nll = -(r_lp * r_mask_g).sum() / r_mask_g.sum().clamp_min(1.0)
            total_l = loss_step + 0.20 * r_nll
            (total_l / float(args.grad_accum)).backward()

            val_loss_acc += float(loss_search.detach().item()) / float(args.grad_accum)
            kl_acc += float(kl_pos.detach().item()) / float(args.grad_accum)

        gn = float(opt.step(max_grad_norm=0.5))
        if step % 10 == 0 or step == 1 or step == args.steps:
            print(
                f"[fork-distill] step {step:3d}/{args.steps} | L_search={val_loss_acc:+.4f} "
                f"kl={kl_acc:.4f} gn={gn:.3f} ({time.time() - st0:.1f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            _set_use_cache(model, True)
            dev_sum = evaluate_suite(
                model,
                tokenizer,
                benchmarks_data,
                bench_keys=dev_keys,
                max_samples=args.dev_samples,
                batch_size=64,
                max_new_tokens=160,
            )
            cur_all = float(dev_sum["mean_chrfpp_all"])
            cur_to = float(dev_sum["mean_chrfpp_to_nah"])
            cur_fr = float(dev_sum["mean_chrfpp_from_nah"])
            metric = (
                cur_to
                if args.direction_mode == "to_nah"
                else (cur_fr if args.direction_mode == "from_nah" else cur_all)
            )
            am = dev_sum["benchmarks"].get("americasnlp2021_dev_es_to_nah", {}).get("chrf_wo0")
            print(
                f"[fork-distill] FULL DEV step {step}: ALL={cur_all} | "
                f"->NAH={cur_to} (INALI={dev_sum['mean_chrfpp_to_nah_inali']}) | "
                f"NAH->={cur_fr} | AMNLP={am}",
                flush=True,
            )
            (args.output_dir / f"step_{step:04d}_dev.json").write_text(
                json.dumps(dev_sum, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if metric > best_metric:
                best_metric = metric
                _save_adapter_state(
                    model, args.output_dir / "best_dev_adapter", {"step": step, "metric": metric}
                )
                _export_merged_copy(
                    model, tokenizer, args.student_model, args.output_dir / "best_dev_merged"
                )
                print(
                    f"[fork-distill] NEW BEST ({args.direction_mode}={metric})!",
                    flush=True,
                )

    print(
        f"[fork-distill] ALL DONE in {(time.time() - t0) / 60:.1f}m | best={best_metric}",
        flush=True,
    )


if __name__ == "__main__":
    main()
