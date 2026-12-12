"""RL13_REASONING_SELFPLAY. Pass --coldstart RUN/best_dev_merged --output-dir RL.

One optimizer update per on-policy rollout, with separate plan and answer
credit. RL11 remains an independent frozen opponent and RT model. Only the
new adapter is disabled to recover the merged cold-start reference.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from tlahtolli_train.orthography import to_inali_norm
from tlahtolli_train.qwen35_4b_gspo import (
    _get_text_backbone_and_head,
    _set_use_cache,
    apply_4b_rslora,
    compute_4b_chunked_token_logprobs,
    disable_4b_rslora,
    load_qwen35_4b,
)
from tlahtolli_train.qwen35_4b_think_coldstart import (
    CONTROL,
    DATA,
    Controller,
    Evaluation,
    Pair,
    Plan,
    Sequence,
    attach_policy,
    holdout,
    key,
    mixture,
    optimizer,
    parallel_pools,
    parser,
    plan_metrics,
    replay_step,
    tensors,
    valid_answer,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator

G, M = 4, 2
PROMPT_MIX = {"stage2": 9, "pivot": 4, "mono": 4, "living": 3}
BACKBONE = "Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview"


def artifact(repo: str, filename: str) -> str:
    """Resolve an explicit file, a local model directory or a Hub artifact."""
    path = Path(repo).expanduser()
    if path.is_file():
        return str(path)
    if path.is_dir():
        if not (path / filename).is_file():
            raise FileNotFoundError(path / filename)
        return str(path / filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo, filename=filename)


def load_scorer(backbone: str, repo: str, head_name: str, device: str) -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file

    model, tok = load_qwen35_4b(backbone, device=device, grad_ckpt=False)
    apply_4b_rslora(model, r=32, alpha=64.0)
    state = load_file(artifact(repo, "adapter_4b.safetensors"), device="cpu")
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if not expected or set(state) != expected:
        raise ValueError(f"Incompatible adapter at {repo}, check backbone and rank")
    model.load_state_dict(state, strict=False)
    model.eval().requires_grad_(False)
    body, _ = _get_text_backbone_and_head(model)
    dim = int(model.get_input_embeddings().weight.shape[1])
    head = nn.Sequential(
        nn.LayerNorm(dim), nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 1)
    )
    head.load_state_dict(
        torch.load(artifact(repo, head_name), weights_only=True, map_location="cpu")
    )
    return body, head.to(device).eval().requires_grad_(False), tok


def human_utility(text: str, p: Pair) -> float:
    import sacrebleu

    raw = sacrebleu.sentence_chrf(text, [p.tgt], word_order=2).score / 100
    if p.tgt_lang != "nah":
        return raw
    normalized = sacrebleu.sentence_chrf(to_inali_norm(text), [to_inali_norm(p.tgt)], word_order=2)
    return 0.8 * raw + 0.2 * normalized.score / 100


def utility(h: float | None, q: float, j: float, t: float, e: float) -> float:
    if h is not None:
        return 0.55 * h + 0.20 * q + 0.15 * j + 0.10 * t
    return 0.35 * t + 0.30 * q + 0.20 * j + 0.15 * e


def efficiency_penalty(plan: Plan) -> float:
    return 0.015 * max(0, plan.length - 32) / 32 + 0.05 * int(plan.forced)


class Rewards:
    def __init__(self, args: argparse.Namespace, original: Controller):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.original = original
        self.device = str(args.reward_device or args.device)
        self.qe = load_scorer(args.qe_backbone, args.qe_weights, "qe_head.pt", self.device)
        self.judge = load_scorer(
            args.judge_backbone or args.qe_backbone, args.judge_weights, "best_head.pt", self.device
        )
        self.tok = AutoTokenizer.from_pretrained(args.embedder)
        self.embed = AutoModel.from_pretrained(args.embedder, dtype=torch.bfloat16).to(self.device)
        self.embed.eval().requires_grad_(False)
        self.cache: dict[Pair, str] = {}

    def opponent(self, p: Pair) -> str:
        if p not in self.cache:
            prefix = self.original.direct(p.prompt())
            self.cache[p] = self.original.answers([prefix])[0][1]
        return self.cache[p]

    def score(self, p: Pair, candidates: list[str]) -> tuple[list[float], float]:
        """Score the greedy baseline in the same batch with identical calibration."""
        from tlahtolli_train.qwen35_4b_rl11_qe import (
            _win_rate,
            score_qe_on_device,
            score_rt_ll,
        )
        from tlahtolli_train.tlahtolli_embed import encode_texts
        from tlahtolli_train.tlahtolli_judge_4b import format_judge_text, score_judge_batch
        from tlahtolli_train.tlahtolli_qe_4b import format_qe4b_text

        y0 = self.opponent(p)
        if any(CONTROL.search(t) for t in [p.src, p.tgt, y0, *candidates]):
            raise ValueError("Evaluator input contains protocol tokens")
        texts = [*candidates, y0]
        langs = (p.src_lang, p.tgt_lang, p.variant)
        qe_inputs = [format_qe4b_text(p.src, t, *langs) for t in texts]
        raw = score_qe_on_device(*self.qe, qe_inputs, device=self.device)
        q = _win_rate(raw, raw[-1:], min_tau=0.35)
        rt = score_rt_ll(
            self.original.model,
            self.original.tok,
            p.src,
            texts,
            *langs,
            device=self.original.device,
        )
        t_rt = _win_rate(rt, rt[-1:], min_tau=0.15)
        pairs = [
            format_judge_text(p.src, a, b, *langs) for t in texts for a, b in ((t, y0), (y0, t))
        ]
        # score_judge_batch pins inputs to cuda:0. The device-aware last-token
        # scorer has the identical pooling/head protocol on other devices.
        if self.device == "cuda:0":
            logits = score_judge_batch(*self.judge, pairs).tolist()
        else:
            logits = score_qe_on_device(*self.judge, pairs, device=self.device, max_length=640)
        embed = [0.0] * len(texts)
        if not p.tgt:
            vectors = encode_texts(
                self.embed,
                self.tok,
                [p.src, *texts],
                prefix="query: ",
                pool="mean",
                device=self.device,
            )
            embed = (vectors[1:] @ vectors[0]).clamp(0, 1).tolist()
        out: list[float] = []
        for i, text in enumerate(texts):
            if not valid_answer(p, text):
                out.append(-1.0)
                continue
            d = 0.5 * (logits[2 * i] - logits[2 * i + 1])
            j = 1 / (1 + math.exp(-max(-25.0, min(25.0, d))))
            h = human_utility(text, p) if p.tgt else None
            out.append(utility(h, q[i], j, t_rt[i], embed[i]))
        return out[:-1], out[-1]


def factored_advantages(rewards: Any, r0: Any) -> tuple[Any, Any]:
    """[B,G,M], [B] -> [B,G] and [B,G,M]. No whitening or group clipping."""
    if rewards.ndim != 3 or min(rewards.shape[1:]) < 2 or r0.numel() != rewards.shape[0]:
        raise ValueError("Expected rewards [B,G>=2,M>=2] and one R0 per source")
    means = rewards.mean(-1)
    plan_loo = (means.sum(1, keepdim=True) - means) / (rewards.size(1) - 1)
    answer_loo = (rewards.sum(2, keepdim=True) - rewards) / (rewards.size(2) - 1)
    return 0.7 * (means - plan_loo) + 0.3 * (means - r0.reshape(-1, 1)), rewards - answer_loo


@dataclass
class Rollout:
    sequences: list[Sequence]
    plans: list[Plan]
    rewards: list[float]
    baseline: float


def rollout(actor: Controller, p: Pair, scorer: Rewards) -> Rollout:
    prompt = actor.open(p.prompt())
    plans = actor.plans([prompt] * G, temperature=0.85)
    # Each prefix is sampled once. Both continuations see the exact same IDs.
    prefixes = [prompt + z.tokens + actor.separator for z in plans for _ in range(M)]
    answers = actor.answers(prefixes, temperature=0.70)
    scores, r0 = scorer.score(p, [text for _, text in answers])
    rows: list[Sequence] = []
    for i, (prefix, (ids, _)) in enumerate(zip(prefixes, answers, strict=True)):
        z = plans[i // M]
        # Only the first sibling carries plan gradients. Forced closure and
        # separator tokens are context, never sampled actions (including KL).
        sampled = z.sampled if i % M == 0 else 0
        rows.append(
            Sequence(
                prefix + ids,
                (len(prompt), len(prompt) + sampled),
                (len(prefix), len(prefix) + len(ids)),
            )
        )
        scores[i] -= efficiency_penalty(z)
    return Rollout(rows, plans, scores, r0)


def policy_step(
    actor: Controller, groups: list[Rollout], opt: Any, micro: int, beta: float
) -> dict[str, float]:
    import torch

    rewards = torch.tensor([g.rewards for g in groups], device=actor.device).reshape(-1, G, M)
    r0 = torch.tensor([g.baseline for g in groups], device=actor.device)
    ap, ay = factored_advantages(rewards, r0)
    plan_adv = ap.flatten().repeat_interleave(M).unsqueeze(1)
    ans_adv = ay.reshape(-1, 1)
    rows = [s for g in groups for s in g.sequences]
    nz, ny = map(sum, zip(*(r.counts() for r in rows), strict=True))
    if nz == 0 or ny == 0 or not torch.isfinite(rewards).all():
        raise ValueError("Missing sampled actions or non-finite reward")
    actor.model.train()
    _set_use_cache(actor.model, False)
    opt.zero_grad()
    kl_sum = 0.0
    objective = 0.0
    for i in range(0, len(rows), micro):
        ids, z, y = tensors(rows[i : i + micro], actor.pad, actor.device)
        active = z + y
        with torch.no_grad(), disable_4b_rslora(actor.model):
            ref = compute_4b_chunked_token_logprobs(
                actor.model, ids, token_mask=active, need_grad=False
            )
        lp = compute_4b_chunked_token_logprobs(actor.model, ids, token_mask=active)
        # RL11's single-epoch on-policy CISPO: theta == theta_old until step(),
        # so the detached clipped importance ratio is identically one.
        plan_loss = -(plan_adv[i : i + micro] * lp * z).sum() / nz
        answer_loss = -(ans_adv[i : i + micro] * lp * y).sum() / ny
        log_ratio = (ref - lp).clamp(-10, 10)
        kl = ((log_ratio.expm1() - log_ratio) * active).sum() / (nz + ny)
        loss = 0.65 * plan_loss + 0.35 * answer_loss + beta * kl
        loss.backward()
        kl_sum += float(kl.detach())
        objective += float(loss.detach())
    norm = float(opt.step(max_grad_norm=0.5))
    if not math.isfinite(norm):
        raise FloatingPointError("Non-finite policy gradient")
    return {
        "loss": objective,
        "kl": kl_sum,
        "grad_norm": norm,
        "reward": float(rewards.mean()),
        "baseline": float(r0.mean()),
        "invalid_rate": float((rewards <= -1).float().mean()),
        **plan_metrics([p for g in groups for p in g.plans]),
    }


def mono_prompts(path: Path, banned: set[str], rng: random.Random) -> list[Pair]:
    seen = banned.copy()
    result: list[Pair] = []
    for r in pl.read_parquet(path).iter_rows(named=True):
        src = (r.get("nah_text") or r.get("text") or "").strip()
        variant = r.get("variant") or "unknown"
        if (
            not 20 <= len(src) <= 220
            or CONTROL.search(src)
            or variant in ("nci", "ppl")
            or r.get("domain") == "religious"
            or not key(src)
            or key(src) in seen
        ):
            continue
        seen.add(key(src))
        result.append(Pair(src, "", "nah", "es" if rng.random() < 0.65 else "en", variant))
    return result


def batches(args: argparse.Namespace, banned: set[str]) -> Iterator[tuple[bool, list[Pair]]]:
    rng = random.Random(args.seed)
    pools = parallel_pools(args, banned)
    known = banned.union(k for rows in pools.values() for p in rows for k in p.dedup_keys())
    pools["mono"] = mono_prompts(args.mono_parquet, known, rng)
    for rows in pools.values():
        rng.shuffle(rows)
    print("Unseen mono", len(pools["mono"]), flush=True)
    total = (args.steps - args.steps // 5) * args.prompts_per_step
    schedule = mixture(PROMPT_MIX, total, rng)
    for step in range(1, args.steps + 1):
        replay = step % 5 == 0
        names = (
            ["stage2"] * args.replay_batch_size
            if replay
            else [next(schedule) for _ in range(args.prompts_per_step)]
        )
        batch: list[Pair] = []
        for name in names:
            if not pools[name]:
                raise ValueError(f"Exhausted {name} pool")
            batch.append(pools[name].pop())
        yield replay, batch


def main() -> None:
    p = parser(rl=True)
    p.add_argument("--coldstart", required=True, help="Merged best_dev_merged path or Hub ID")
    p.add_argument("--qe-backbone", default=BACKBONE)
    p.add_argument("--judge-backbone", help="Defaults to --qe-backbone")
    p.add_argument("--qe-weights", default="Thermostatic/tlahtolli-qe-4b-preview")
    p.add_argument("--judge-weights", default="Thermostatic/tlahtolli-judge-4b-preview")
    p.add_argument("--embedder", default="Thermostatic/tlahtolli-embed-e5-large-preview")
    p.add_argument("--reward-device", help="Optional separate device for frozen scorers and RL11")
    p.add_argument("--mono-parquet", type=Path, default=DATA / "backtrans_mono_source.parquet")
    p.add_argument("--beta-kl", type=float, default=0.035)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--replay-batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=10)
    args = p.parse_args()
    import torch

    torch.manual_seed(args.seed)
    banned, dev, sentinel = holdout(args)
    model, tok = load_qwen35_4b(args.coldstart, device=args.device, grad_ckpt=True)
    attach_policy(model)
    actor = Controller(model, tok, args)
    original = Controller(
        *load_qwen35_4b(
            args.original_model, device=args.reward_device or args.device, grad_ckpt=False
        ),
        args,
    )
    original.model.eval().requires_grad_(False)
    evaluation = Evaluation(args, actor, original, dev, sentinel)
    scorer = Rewards(args, original)
    opt = optimizer(model, args.lr)
    for step, (replay, items) in enumerate(batches(args, banned), 1):
        if replay:
            rows = [actor.supervised(pair, "direct", args.plan_style) for pair in items]
            loss = replay_step(actor, rows, opt, args.micro_batch)
            print(f"RL13 {step} human replay loss={loss:.5f}", flush=True)
        else:
            groups = [rollout(actor, pair, scorer) for pair in items]
            stats = policy_step(actor, groups, opt, args.micro_batch, args.beta_kl)
            print("RL13_REASONING_SELFPLAY", step, stats, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            evaluation.run(step, base=args.coldstart, always_dev=True)


if __name__ == "__main__":
    main()
