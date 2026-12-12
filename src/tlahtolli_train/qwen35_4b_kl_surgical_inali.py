"""KL-Anchored Surgical Dialect-Orthography Adaptation (KL-SDOA).

Shifts the default unhinted (nhe) prior to authentic modern INALI and strengthens
long EN/ES->nlv INALI translation WITHOUT RL->SFT catastrophic forgetting:

1. Authentic human INALI nhe targets (0% synthetic Nahuatl):
   0.5 * CE(y_human | x_default) + 0.5 * KL(p_ref(. | x_inali, y_human) || p_theta(. | x_default))
2. Authentic human INALI nlv targets (ES & EN source-only BT, 0% synthetic Nahuatl):
   0.5 * CE(y_human | x) + 0.5 * KL(p_ref(. | x, y_human) || p_theta(. | x, y_human))
3. Anchor strata (azz, unknown, NAH->ES/EN):
   1.0 * KL(p_ref(. | x, y_human) || p_theta(. | x, y_human))

Frozen reference logits p_ref come from toggling rsLoRA adapters off
(`adapter_enabled = False`) under torch.no_grad() — ZERO extra model VRAM!
"""

from __future__ import annotations

import argparse
import contextlib
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import torch
from torch.nn import functional as F

from tlahtolli_train import v5_balanced_en_nlv as v5
from tlahtolli_train.qwen35_4b_gspo import _render_4b_prompt_ids

if TYPE_CHECKING:
    from collections.abc import Generator

    from torch import Tensor

type Ids = list[int]


@dataclass(frozen=True)
class KLItem:
    student_prompt: Ids
    teacher_prompt: Ids
    target: Ids
    ce_weight: float
    kl_weight: float


@contextlib.contextmanager
def adapters_disabled(model: Any) -> Generator[None]:
    """Temporarily disable all rsLoRA adapters to query exact frozen base policy p_ref."""
    mods: list[tuple[Any, bool]] = []
    for mod in model.modules():
        if hasattr(mod, "adapter_enabled"):
            mods.append((mod, bool(mod.adapter_enabled)))
            mod.adapter_enabled = False
    try:
        yield
    finally:
        for mod, prev in mods:
            mod.adapter_enabled = prev


def _lm_hidden(model: Any, input_ids: Tensor) -> tuple[Tensor, Tensor]:
    """Return last hidden states [B, T, H] and lm_head weight [V, H]."""
    inner = getattr(model, "model", model)
    body = getattr(inner, "language_model", inner)
    out = body(input_ids=input_ids, use_cache=False, return_dict=True)
    hidden: Tensor = out.last_hidden_state
    head = model.get_output_embeddings()
    if head is None or not hasattr(head, "weight"):
        raise RuntimeError("Model missing output embeddings weight")
    return hidden, head.weight


def _extract_target_hidden(
    hidden: Tensor,
    prompt_lens: list[int],
    target_lens: list[int],
) -> tuple[Tensor, Tensor]:
    """Gather causal next-token hidden states for target positions only."""
    chunks: list[Tensor] = []
    counts: list[int] = []
    for i, (plen, tlen) in enumerate(zip(prompt_lens, target_lens, strict=True)):
        # Predicting token at index (plen + j) uses hidden state at (plen + j - 1).
        chunks.append(hidden[i, plen - 1 : plen + tlen - 1])
        counts.append(tlen)
    return torch.cat(chunks, dim=0), torch.tensor(counts, device=hidden.device)


def _pad_sequences(seqs: list[Ids], device: torch.device) -> Tensor:
    width = max(len(s) for s in seqs)
    if width > 1024:
        raise ValueError(f"Sequence width {width} exceeds 1024")
    return torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=device)


def kl_sdoa_loss(
    model: Any,
    batch: list[KLItem],
    *,
    chunk_tokens: int = 64,
    temperature: float = 1.0,
) -> Tensor:
    """Exact chunked CE + forward KL(p_ref || p_theta) using zero-VRAM adapter toggle."""
    device = model.device
    s_seqs = [it.student_prompt + it.target for it in batch]
    t_seqs = [it.teacher_prompt + it.target for it in batch]
    s_plens = [len(it.student_prompt) for it in batch]
    t_plens = [len(it.teacher_prompt) for it in batch]
    tlens = [len(it.target) for it in batch]

    s_ids = _pad_sequences(s_seqs, device)
    t_ids = _pad_sequences(t_seqs, device)
    targets = torch.tensor([tok for it in batch for tok in it.target], device=device)

    with torch.no_grad(), adapters_disabled(model):
        t_hidden_full, head_w_ref = _lm_hidden(model, t_ids)
        t_hidden, _ = _extract_target_hidden(t_hidden_full, t_plens, tlens)
        t_hidden = t_hidden.detach()
        head_w_ref = head_w_ref.detach()

    s_hidden_full, head_w = _lm_hidden(model, s_ids)
    s_hidden, counts = _extract_target_hidden(s_hidden_full, s_plens, tlens)

    n_tok = int(targets.numel())
    tok_ce = torch.empty(n_tok, device=device, dtype=torch.float32)
    tok_kl = torch.empty(n_tok, device=device, dtype=torch.float32)

    inv_temp = 1.0 / temperature
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        s_logits = F.linear(s_hidden[start:end], head_w).float()
        tok_ce[start:end] = F.cross_entropy(s_logits, targets[start:end], reduction="none")
        with torch.no_grad():
            t_logits = F.linear(t_hidden[start:end], head_w_ref).float() * inv_temp
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_prob = t_logp.exp()
        s_logp = F.log_softmax(s_logits * inv_temp, dim=-1)
        # Forward KL: sum_v p_ref(v) * (log p_ref(v) - log p_theta(v)), scaled by T^2.
        tok_kl[start:end] = (t_prob * (t_logp - s_logp)).sum(dim=-1) * (temperature * temperature)

    losses: list[Tensor] = []
    offset = 0
    for it, cnt in zip(batch, counts.tolist(), strict=True):
        mean_ce = tok_ce[offset : offset + cnt].mean()
        mean_kl = tok_kl[offset : offset + cnt].mean()
        offset += cnt
        losses.append(it.ce_weight * mean_ce + it.kl_weight * mean_kl)
    return torch.stack(losses).mean()


def _inali_prompt(default_prompt: str, *, is_en: bool) -> str:
    tag = "inali orthography" if is_en else "ortografía: inali"
    if "(nhe))" in default_prompt:
        return default_prompt.replace("(nhe))", f"(nhe), {tag})", 1)
    return default_prompt


def build_items(
    rows: list[v5.Row],
    tok: Any,
    *,
    nhe_upsample: int,
    nlv_cap: int,
    anchor_cap: int,
    nhe_ce_weight: float = 0.5,
    nhe_kl_weight: float = 0.5,
    nlv_ce_weight: float = 0.35,
    anchor_kl_weight: float = 1.0,
    seed: int = 42,
) -> list[KLItem]:
    """Partition verified human mix_v5 rows into pure INALI nhe, INALI nlv, and KL anchors."""
    rng = random.Random(seed)
    nhe_inali_items: list[KLItem] = []
    nlv_inali_items: list[KLItem] = []
    anchor_items: list[KLItem] = []

    seen_nhe: set[tuple[str, str]] = set()
    for row in rows:
        user_msg: str = row["messages"][0]["content"]
        tgt_text: str = row["messages"][1]["content"]
        variant: str = row["variant"]
        task: str = row["task"]
        if row.get("target_is_synthetic", False):
            raise ValueError("Refusing synthetic Nahuatl target in KL-SDOA")
        is_forward = task != "mt_gold_from_nah"
        is_en = user_msg.startswith("Translate")

        if variant == "nhe" and is_forward:
            # STRICTLY pure authentic INALI nhe on unhinted default prompt!
            # Skip all ack/sep/traditional/tagged rows so default (nhe) is 100% pure INALI.
            if "ortografía:" in user_msg or "orthography" in user_msg:
                continue
            if not v5.inali(tgt_text):
                continue
            key_pair = (user_msg, tgt_text)
            if key_pair in seen_nhe:
                continue
            seen_nhe.add(key_pair)
            t_prompt = _inali_prompt(user_msg, is_en=is_en)
            item = KLItem(
                student_prompt=_render_4b_prompt_ids(tok, user_msg),
                teacher_prompt=_render_4b_prompt_ids(tok, t_prompt),
                target=v5.answer_ids(tok, tgt_text),
                ce_weight=nhe_ce_weight,
                kl_weight=nhe_kl_weight,
            )
            nhe_inali_items.append(item)
        elif variant == "nlv" and is_forward and v5.inali(tgt_text):
            p_ids = _render_4b_prompt_ids(tok, user_msg)
            nlv_inali_items.append(
                KLItem(
                    student_prompt=p_ids,
                    teacher_prompt=p_ids,
                    target=v5.answer_ids(tok, tgt_text),
                    ce_weight=nlv_ce_weight,
                    kl_weight=1.0 - nlv_ce_weight,
                )
            )
        else:
            # Anchor azz, unknown, and ALL NAH->ES/EN strictly via KL(p_ref || p_theta)!
            p_ids = _render_4b_prompt_ids(tok, user_msg)
            anchor_items.append(
                KLItem(
                    student_prompt=p_ids,
                    teacher_prompt=p_ids,
                    target=v5.answer_ids(tok, tgt_text),
                    ce_weight=0.0,
                    kl_weight=anchor_kl_weight,
                )
            )

    if not nhe_inali_items:
        raise ValueError("No pure authentic INALI nhe rows found!")

    rng.shuffle(nlv_inali_items)
    rng.shuffle(anchor_items)
    nlv_sel = nlv_inali_items[:nlv_cap] if nlv_cap > 0 else []
    anc_sel = anchor_items[:anchor_cap] if anchor_cap > 0 else []

    out: list[KLItem] = []
    for _ in range(nhe_upsample):
        out.extend(nhe_inali_items)
    out.extend(nlv_sel)
    out.extend(anc_sel)
    rng.shuffle(out)
    print(
        "KL-SDOA dataset:",
        Counter(
            {
                "nhe_inali_unique": len(nhe_inali_items),
                "nhe_inali_upsampled": len(nhe_inali_items) * nhe_upsample,
                "nlv_inali": len(nlv_sel),
                "kl_anchors": len(anc_sel),
                "total": len(out),
            }
        ),
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    v5.common(parser)
    parser.add_argument(
        "--mono", type=Path, default=Path("data/mix_v3/backtrans_mono_source.parquet")
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--disentangle-nhe-ortho", action="store_true")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--nhe-upsample", type=int, default=6)
    parser.add_argument("--nlv-cap", type=int, default=800)
    parser.add_argument("--anchor-cap", type=int, default=2000)
    parser.add_argument("--nhe-ce-weight", type=float, default=0.5)
    parser.add_argument("--nhe-kl-weight", type=float, default=0.5)
    parser.add_argument("--nlv-ce-weight", type=float, default=0.35)
    parser.add_argument("--anchor-kl-weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    v5.training(parser, fork=False)
    args = parser.parse_args()

    guard, gold = v5.inputs(args)
    rows = list(
        v5.validate_sft(
            pl.read_parquet(args.data).iter_rows(named=True),
            gold,
            set(v5.read_pool(args, guard, gold)),
            guard,
            disentangle_nhe_ortho=bool(args.disentangle_nhe_ortho),
        )
    )
    model, tok = v5.student(args, args.rank)
    items = build_items(
        rows,
        tok,
        nhe_upsample=args.nhe_upsample,
        nlv_cap=args.nlv_cap,
        anchor_cap=args.anchor_cap,
        nhe_ce_weight=args.nhe_ce_weight,
        nhe_kl_weight=args.nhe_kl_weight,
        nlv_ce_weight=args.nlv_ce_weight,
        anchor_kl_weight=args.anchor_kl_weight,
        seed=args.seed,
    )
    v5.fit(
        args,
        model,
        tok,
        items,
        lambda m, b: kl_sdoa_loss(m, b, temperature=args.temperature),
    )


if __name__ == "__main__":
    main()
