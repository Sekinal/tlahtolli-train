"""Wave-4 Moonshot B: Gen-2 ExIt (Soft Listwise KL + Student-Greedy Margin Distillation).

Co-designed with gpt-6.3-astra (Section 3.2):
  - **ZERO SYNTHETIC NAHUATL SFT TARGETS!** Drafts are used strictly as relative preference
    candidates ranked by our frozen `35.66` / `34.94` `SEL32_OOF` super-teacher — NEVER as SFT
    hard targets!
  - **Exact Objective (`0.70 L_list + 0.30 L_margin`, anchored by 30% Authentic Human Replay CE):**
      For each prompt `x`, take up to `M=6` deduplicated valid candidates (always including the
      student's own greedy output `y_g` plus the top-ranked diverse `SEL32_OOF` survivors).
      Standardize `SEL32_OOF` scores within `x`: `s_z[i] = (S_i - mean) / max(std, 0.05)`.
      Teacher distribution: `q = softmax(s_z / tau)`.
      Length-normalized implicit log-ratio (matched to standard `beta=0.10` scale via `L_scale=25`):
        `r_i = 25.0 * mean_t (log pi_theta(y_{i,t}|x, y_{i,<t}) - log pi_ref(y_{i,t}|x, y_{i,<t}))`
      1. Soft Listwise KL: `L_list = KL(q || softmax(beta * r))`
      2. Student-Greedy Margin: `L_margin = softplus(margin - beta * (r_win - r_g))` when
         `s_z[win] - s_z[g] > gap_thresh`
      3. Authentic Human Replay Anchor: `L_human_ce` on 100% authentic human targets ONLY!
  - Supports `--direction-mode {both, to_nah, from_nah}` to run Monolithic (`B1`), Forward (`B2`),
    and Reverse (`B3`) champions in parallel across GPUs 4, 5, 6!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from tlahtolli_train.b300_engine import build_frontier_optimizers
from tlahtolli_train.eval_chrf import evaluate_suite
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


def _select_exit_candidates(
    row: dict[str, Any],
    *,
    greedy_tag: str,
    max_cands: int = 6,
) -> tuple[list[str], list[float], int] | None:
    """Pick up to `max_cands` unique valid candidates, preserving the student greedy anchor."""
    cands: list[str] = row["candidates"]
    sel_s: list[float] = row["sel_scores"]
    valid: list[bool] = row.get("valid") or [True] * len(cands)
    sources: list[str] = row.get("sources") or [""] * len(cands)

    # Identify student greedy text (prefer matching greedy_tag, fallback to row["greedy"])
    g_txt = ""
    if greedy_tag:
        for c, src_t in zip(cands, sources, strict=True):
            if src_t.startswith(f"{greedy_tag}:greedy") and c.strip():
                g_txt = c.strip()
                break
    if not g_txt:
        g_txt = str(row.get("greedy") or (cands[0] if cands else "")).strip()

    uniq: dict[str, float] = {}
    for c, s, v in zip(cands, sel_s, valid, strict=True):
        cc = c.strip()
        if not cc or not v:
            continue
        if cc not in uniq or s > uniq[cc]:
            uniq[cc] = float(s)

    if len(uniq) < 2:
        return None

    ranked = sorted(uniq.items(), key=lambda x: x[1], reverse=True)
    # Keep top (max_cands - 1) plus bottom-ish / greedy for sharp contrast!
    picked = ranked[:max_cands]
    picked_map = {t for t, _ in picked}
    if g_txt in uniq and g_txt not in picked_map:
        picked = [*picked[:-1], (g_txt, uniq[g_txt])]

    texts = [t for t, _ in picked]
    scores = [s for _, s in picked]
    g_idx = texts.index(g_txt) if g_txt in texts else 0
    return texts, scores, g_idx


def _compute_seq_mean_lps(
    model: Any,
    seqs: list[tuple[list[int], int]],
    *,
    pad_id: int,
    need_grad: bool,
) -> torch.Tensor:
    """Compute exact per-sequence mean completion log-prob via chunked active-token projection."""
    max_l = max(len(s[0]) for s in seqs)
    bsz = len(seqs)
    ids_t = torch.full((bsz, max_l), pad_id, dtype=torch.long, device="cuda:0")
    mask_t = torch.zeros((bsz, max_l - 1), dtype=torch.float32, device="cuda:0")
    for bi, (sq, plen) in enumerate(seqs):
        ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device="cuda:0")
        # Position t predicts token t+1; completion starts at plen -> predict index plen-1
        start = max(0, plen - 1)
        end = max(start, len(sq) - 1)
        mask_t[bi, start:end] = 1.0

    ctx = torch.enable_grad() if need_grad else torch.inference_mode()
    with ctx:
        tok_lp = compute_4b_chunked_token_logprobs(
            model, ids_t, token_mask=mask_t, chunk_tokens=1024, need_grad=need_grad
        )
        counts = mask_t.sum(dim=1).clamp_min(1.0)
        return (tok_lp * mask_t).sum(dim=1) / counts


def _eval_dev_splits(
    model: Any,
    tok: Any,
    benchmarks: dict[str, list[dict[str, str]]],
    direction_mode: str,
) -> tuple[float, dict[str, Any]]:
    """Evaluate zero-leakage dev splits matching `direction_mode`."""
    all_dev = [k for k in sorted(benchmarks) if "_dev_" in k]
    to_nah_suf = ("_to_nah", "_to_nhe", "_to_azz", "_to_nlv")
    from_nah_suf = ("_to_es", "_to_en")
    if direction_mode == "to_nah":
        splits = [k for k in all_dev if k.endswith(to_nah_suf)]
    elif direction_mode == "from_nah":
        splits = [k for k in all_dev if k.endswith(from_nah_suf)]
    else:
        splits = all_dev

    res = evaluate_suite(
        model,
        tok,
        benchmarks,
        bench_keys=splits,
        max_samples=150,
        batch_size=32,
        max_new_tokens=160,
    )
    per_split: dict[str, Any] = res["benchmarks"]
    to_r, to_i, fr_r = [], [], []
    am = 0.0
    for sp in splits:
        if sp not in per_split:
            continue
        sc = per_split[sp]
        if sp.endswith(to_nah_suf):
            to_r.append(float(sc["chrfpp"]))
            to_i.append(float(sc["chrfpp_inali"]))
            if sp == "americasnlp2021_dev_es_to_nah":
                am = float(sc["chrf_wo0"])
        else:
            fr_r.append(float(sc["chrfpp"]))
    mt = sum(to_r) / max(1, len(to_r)) if to_r else 0.0
    mi = sum(to_i) / max(1, len(to_i)) if to_i else 0.0
    mf = sum(fr_r) / max(1, len(fr_r)) if fr_r else 0.0
    if direction_mode == "to_nah":
        primary = mt
    elif direction_mode == "from_nah":
        primary = mf
    else:
        primary = (mt + mf) / 2.0
    summary = {
        "primary": round(primary, 2),
        "to_nah": round(mt, 2),
        "to_nah_inali": round(mi, 2),
        "from_nah": round(mf, 2),
        "amnlp_chrf": round(am, 2),
        "splits": per_split,
    }
    return primary, summary


def main() -> None:
    p = argparse.ArgumentParser(description="Wave-4 Moonshot B: Gen-2 ExIt Preference Distillation")
    p.add_argument("--init-model", required=True)
    p.add_argument("--scored-bank-jsonl", type=Path, required=True)
    p.add_argument("--extra-bank-jsonl", type=Path, default=None)
    p.add_argument("--benchmarks", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--direction-mode", choices=["both", "to_nah", "from_nah"], default="both")
    p.add_argument("--greedy-tag", default="rl11_mono")
    p.add_argument("--rslora-r", type=int, default=32)
    p.add_argument("--rslora-alpha", type=float, default=64.0)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--prompts-per-step", type=int, default=32)
    p.add_argument("--max-cands", type=int, default=6)
    p.add_argument("--lr", type=float, default=7.0e-7)
    p.add_argument("--beta", type=float, default=0.10)
    p.add_argument("--tau", type=float, default=0.60)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--gap-thresh", type=float, default=0.50)
    p.add_argument("--replay-weight", type=float, default=0.30)
    p.add_argument("--length-scale", type=float, default=25.0)
    p.add_argument("--eval-every", type=int, default=24)
    p.add_argument("--seed", type=int, default=4301)
    args = p.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    for path in (args.scored_bank_jsonl, args.extra_bank_jsonl):
        if path is not None and path.exists():
            raw_rows.extend(
                json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )

    def _dir_ok(r: dict[str, Any]) -> bool:
        is_nah = r["tgt_lang"] == "nah"
        if args.direction_mode == "to_nah":
            return is_nah
        if args.direction_mode == "from_nah":
            return not is_nah
        return True

    exit_items: list[dict[str, Any]] = []
    human_replay: list[dict[str, Any]] = []
    for r in raw_rows:
        if not _dir_ok(r):
            continue
        if str(r.get("tgt") or "").strip():
            human_replay.append(r)
        picked = _select_exit_candidates(r, greedy_tag=args.greedy_tag, max_cands=args.max_cands)
        if picked is None:
            continue
        texts, scores, g_idx = picked
        mu = sum(scores) / len(scores)
        sd = max(0.05, math.sqrt(sum((s - mu) ** 2 for s in scores) / len(scores)))
        s_z = [(s - mu) / sd for s in scores]
        # Skip degenerate flat candidate sets with almost zero SEL spread
        if max(s_z) - min(s_z) < 0.35:
            continue
        exit_items.append(
            {
                "prompt": r["prompt"],
                "cands": texts,
                "s_z": s_z,
                "g_idx": g_idx,
                "win_idx": int(max(range(len(s_z)), key=lambda i: s_z[i])),
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(exit_items)
    rng.shuffle(human_replay)
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    print(
        f"[gen2-exit:{args.direction_mode}] Loaded {len(exit_items):,} preference groups + "
        f"{len(human_replay):,} authentic human replay pairs",
        flush=True,
    )

    model, tok = load_qwen35_4b(args.init_model, device="cuda:0", grad_ckpt=True)
    stats = apply_4b_rslora(model, r=args.rslora_r, alpha=args.rslora_alpha)
    print(f"[gen2-exit] Loaded {args.init_model} | rsLoRA={stats}", flush=True)

    opt, _ = build_frontier_optimizers(
        model,
        optimizer="adamw",
        lr=args.lr,
        embed_lr=args.lr,
        weight_decay=0.01,
        fp32_master_weights=True,
    )

    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id)
    best_primary = -1.0
    cur_e = 0
    cur_h = 0

    for step in range(1, args.steps + 1):
        st0 = time.time()
        model.train()
        _set_use_cache(model, False)

        warmup = max(1, int(0.08 * args.steps))
        if step <= warmup:
            mult = float(step) / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_multiplier(mult)
        opt.zero_grad()

        pref_loss_acc = 0.0
        list_loss_acc = 0.0
        marg_loss_acc = 0.0
        ce_loss_acc = 0.0
        win_acc = 0.0
        kl_mag = 0.0
        n_marg = 0

        # 1. Soft Listwise KL + Student-Greedy Margin Preference Distillation (1 prompt = M cands!)
        n_p = args.prompts_per_step
        for _ in range(n_p):
            item = exit_items[cur_e % len(exit_items)]
            cur_e += 1
            pids = _render_4b_prompt_ids(tok, item["prompt"])[:360]
            seqs: list[tuple[list[int], int]] = []
            for c_txt in item["cands"]:
                cids = [int(x) for x in tok(c_txt, add_special_tokens=False)["input_ids"]][:160]
                cids.append(eos_id)
                seqs.append((pids + cids, len(pids)))

            with disable_4b_rslora(model):
                ref_lp = _compute_seq_mean_lps(model, seqs, pad_id=pad_id, need_grad=False)
            pol_lp = _compute_seq_mean_lps(model, seqs, pad_id=pad_id, need_grad=True)

            # Length-normalized log-ratio scaled to standard sum-DPO units (~25 tokens)
            r_vec = (pol_lp - ref_lp).clamp(-2.5, 2.5) * float(args.length_scale)
            s_t = torch.tensor(item["s_z"], dtype=torch.float32, device="cuda:0")
            q_tgt = F.softmax(s_t / float(args.tau), dim=0)
            log_p = F.log_softmax(float(args.beta) * r_vec, dim=0)
            l_list = F.kl_div(log_p, q_tgt, reduction="sum")

            w_i = int(item["win_idx"])
            g_i = int(item["g_idx"])
            gap = float(item["s_z"][w_i] - item["s_z"][g_i])
            if gap > args.gap_thresh and w_i != g_i:
                l_marg = F.softplus(
                    torch.tensor(args.margin, device="cuda:0")
                    - float(args.beta) * (r_vec[w_i] - r_vec[g_i])
                )
                n_marg += 1
                marg_loss_acc += float(l_marg.detach().item())
            else:
                l_marg = torch.zeros((), dtype=torch.float32, device="cuda:0")

            l_pref = 0.70 * l_list + 0.30 * l_marg
            ((1.0 - args.replay_weight) * l_pref / float(n_p)).backward()

            pref_loss_acc += float(l_pref.detach().item()) / float(n_p)
            list_loss_acc += float(l_list.detach().item()) / float(n_p)
            kl_mag += float(r_vec.detach().abs().mean().item()) / float(n_p)
            if w_i != g_i:
                win_acc += float((r_vec[w_i] > r_vec[g_i]).detach().item()) / float(n_p)

        # 2. Authentic Human Replay Anchor (100% authentic human targets, ZERO synthetic Nahuatl!)
        if args.replay_weight > 0.0 and human_replay:
            n_h_batches = max(1, n_p // 4)
            for _ in range(n_h_batches):
                h_seqs: list[tuple[list[int], int]] = []
                for _b in range(4):
                    hrow = human_replay[cur_h % len(human_replay)]
                    cur_h += 1
                    hpids = _render_4b_prompt_ids(tok, hrow["prompt"])[:360]
                    htids = [
                        int(x) for x in tok(hrow["tgt"], add_special_tokens=False)["input_ids"]
                    ][:160]
                    htids.append(eos_id)
                    h_seqs.append((hpids + htids, len(hpids)))
                hlp = _compute_seq_mean_lps(model, h_seqs, pad_id=pad_id, need_grad=True)
                l_ce = -hlp.mean()
                (args.replay_weight * l_ce / float(n_h_batches)).backward()
                ce_loss_acc += float(l_ce.detach().item()) / float(n_h_batches)

        gn = float(opt.step(max_grad_norm=0.5))
        if step % 6 == 0 or step == 1 or step == args.steps:
            m_avg = marg_loss_acc / float(max(1, n_marg))
            print(
                f"[gen2-exit:{args.direction_mode}] step {step:3d}/{args.steps} | "
                f"pref={pref_loss_acc:.4f} (list={list_loss_acc:.4f} marg={m_avg:.3f}[{n_marg}]) "
                f"hce={ce_loss_acc:.4f} |r|={kl_mag:.3f} w>g={win_acc:.1%} gn={gn:.3f} "
                f"({time.time() - st0:.1f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            _set_use_cache(model, True)
            primary, summary = _eval_dev_splits(model, tok, benchmarks, args.direction_mode)
            (args.output_dir / f"eval_step_{step:04d}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"[gen2-exit:{args.direction_mode}] EVAL step {step:3d}: PRIMARY={primary:.2f} | "
                f"->NAH={summary['to_nah']:.2f} (INALI={summary['to_nah_inali']:.2f}) | "
                f"NAH->={summary['from_nah']:.2f} | AMNLP={summary['amnlp_chrf']:.2f}",
                flush=True,
            )
            if primary > best_primary:
                best_primary = primary
                _save_adapter_state(
                    model,
                    args.output_dir / "best_dev_adapter",
                    {"step": step, "primary": primary, "direction_mode": args.direction_mode},
                )
                _export_merged_copy(
                    model, tok, args.init_model, args.output_dir / "best_dev_merged"
                )
                print(
                    f"[gen2-exit:{args.direction_mode}] NEW BEST ({best_primary:.2f}) exported!",
                    flush=True,
                )

    print(
        f"[gen2-exit:{args.direction_mode}] ALL DONE in {(time.time() - t0) / 60:.1f}m | "
        f"best={best_primary:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
