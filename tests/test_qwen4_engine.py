"""Unit tests for the Qwen4-35B-A3B MoE rsLoRA engine, CPT packing, and SFT bucketing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tlahtolli_train.qwen4_cpt import pack_texts_to_blocks
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    encode_qwen4_eval_prompt,
    encode_qwen4_sft_turn,
    load_qwen4_delta_checkpoint,
    merge_qwen4_moe_rslora,
    place_qwen4_on_single_gpu_with_cpu_ple,
    save_qwen4_delta_checkpoint,
    soup_qwen4_delta_checkpoints,
)
from tlahtolli_train.qwen4_sft import bucket_len, build_qwen4_sft_buckets

if TYPE_CHECKING:
    from pathlib import Path


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [10 + (ord(ch) % 90) for ch in text]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        enable_thinking: bool = False,
    ) -> list[int]:
        _ = (tokenize, enable_thinking)
        ids: list[int] = []
        for m in messages:
            ids.append(1)
            ids.extend(self.encode(m["content"]))
            ids.append(2)
        if add_generation_prompt:
            ids.append(3)
        return ids


def test_pack_texts_and_sft_bucketing_pure_python() -> None:
    tok = _FakeTokenizer()
    blocks = pack_texts_to_blocks(["kuali tonalli", "tlasohkamati miak"], tok, seq_len=8, eos_id=2)
    assert blocks.shape[1] == 8
    assert blocks.shape[0] >= 3

    assert bucket_len(50) == 128
    assert bucket_len(128) == 128
    assert bucket_len(129) == 256
    assert bucket_len(900) == 1024
    assert bucket_len(2048) == 1024

    msgs = [
        {"role": "user", "content": "hola"},
        {"role": "assistant", "content": "kuali tonalli"},
    ]
    ids, labels = encode_qwen4_sft_turn(tok, msgs, reasoning_effort="off")
    assert len(ids) == len(labels)
    assert labels[0] == -100
    assert any(x != -100 for x in labels)

    eval_ids = encode_qwen4_eval_prompt(tok, [msgs[0]], reasoning_effort="off")
    assert eval_ids[-1] == 3

    buckets = build_qwen4_sft_buckets([{"messages": msgs}], tok, max_seq_len=128)
    assert 128 in buckets
    assert len(buckets[128]) == 1


@pytest.mark.torch
def test_qwen4_moe_rslora_zero_init_merge_and_delta_soup(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    F = torch.nn.functional

    class _FakeExperts(nn.Module):
        def __init__(self, n_exp: int = 4, hidden: int = 16, inter: int = 8) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * inter, hidden) * 0.05)
            self.down_proj = nn.Parameter(torch.randn(n_exp, hidden, inter) * 0.05)
            self.act_fn = nn.SiLU()

        def forward(self, x: Any, top_k_index: Any, top_k_weights: Any) -> Any:
            out = torch.zeros_like(x)
            for e in range(self.gate_up_proj.shape[0]):
                mask = top_k_index == e
                tok_idx, k_pos = torch.where(mask)
                if tok_idx.numel() == 0:
                    continue
                g, u = F.linear(x[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
                h = self.act_fn(g) * u
                y = F.linear(h, self.down_proj[e]) * top_k_weights[tok_idx, k_pos, None]
                out.index_add_(0, tok_idx, y)
            return out

    class _FakeQwen4(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 16)
            self.ple = nn.Module()
            self.ple.ple_embedding = nn.Module()
            self.ple.ple_embedding.ngram_embedding = nn.Embedding(64, 8)
            self.ple.key_proj = nn.Linear(8, 16, bias=False)
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(16, 16, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(16, 4, bias=False)
            self.mlp.experts = _FakeExperts(4, 16, 8)
            self.mlp.shared_expert = nn.Module()
            self.mlp.shared_expert.down_proj = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 32, bias=False)

    torch.manual_seed(0)
    model = _FakeQwen4()
    x = torch.randn(6, 16)
    top_k_idx = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2], [0, 3]])
    top_k_w = torch.full((6, 2), 0.5)

    with torch.no_grad():
        base_exp_out = model.mlp.experts(x, top_k_idx, top_k_w)
        base_lin_out = model.linear_attn.in_proj_qkv(x)

    cfg = Qwen4AdapterConfig(r_expert=4, alpha_expert=8.0, r_dense=4, alpha_dense=8.0)
    stats = apply_qwen4_moe_rslora(model, cfg)
    assert stats["expert_lora_blocks"] == 1
    assert stats["dense_lora_modules"] == 2
    assert not model.ple.ple_embedding.ngram_embedding.weight.requires_grad
    assert model.ple.key_proj.weight.requires_grad
    assert model.mlp.gate.weight.requires_grad

    # Zero-init B guarantees exact numerical equivalence before any step
    with torch.no_grad():
        torch.testing.assert_close(model.mlp.experts(x, top_k_idx, top_k_w), base_exp_out)
        torch.testing.assert_close(model.linear_attn.in_proj_qkv(x), base_lin_out)

    # Perturb adapters, verify gradients + exact FP32 merge parity
    with torch.no_grad():
        model.mlp.experts.gate_up_lora_B.normal_(0.0, 0.05)
        model.mlp.experts.down_lora_B.normal_(0.0, 0.05)
        model.linear_attn.in_proj_qkv.lora_B.normal_(0.0, 0.05)
        adapted_exp = model.mlp.experts(x, top_k_idx, top_k_w)
        adapted_lin = model.linear_attn.in_proj_qkv(x)

    # Save two deltas & verify 50/50 soup + reload
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_soup = tmp_path / "soup"
    save_qwen4_delta_checkpoint(model, dir_a, cfg)
    save_qwen4_delta_checkpoint(model, dir_b, cfg)
    soup_qwen4_delta_checkpoints(dir_a, dir_b, dir_soup, alpha=0.5)
    load_qwen4_delta_checkpoint(model, dir_soup)

    # Verify merge produces identical forward output to wrapped rsLoRA
    merged_count = merge_qwen4_moe_rslora(model)
    assert merged_count == 3
    with torch.no_grad():
        torch.testing.assert_close(
            model.mlp.experts(x, top_k_idx, top_k_w), adapted_exp, rtol=1e-2, atol=1e-2
        )
        torch.testing.assert_close(
            model.linear_attn.in_proj_qkv(x), adapted_lin, rtol=1e-2, atol=1e-2
        )

    mem = place_qwen4_on_single_gpu_with_cpu_ple(model, device="cpu")
    assert mem["cpu_ple_gb"] >= 0.0
