# tlahtolli-train

Training, data-mixing, speed optimization, RL (GRPO), and zero-leakage evaluation pipeline for **Nahuatl & Pipil LLMs** trained on the **Tlahtolli v2.1** corpus (`Qwen3.5-4B` and `Qwen4-35B-A3B`).

## Pipeline Overview

1. **Data Mix (`tlahtolli_train.mix`)**:
   - Cross-source exact deduplication (`parallel_gold > parallel_silver > cpt_mono > lexical_morph`)
   - Row-level true secular vs. religious classification (catching unlabeled Bible/JW rows inside `FinePDFs`, `FineWeb-2`, `Fishfood`, etc.)
   - Variant temperature sampling ($p_v \propto N_v^{1/T}$, $T = 2.5$) across all 30 Nahuan variants + Pipil (`ppl`)
   - Hard runtime zero-leakage filter against `AmericasNLP 2021` + `Meta BOUQuET` holdouts
2. **Stage 1 — Continued Pretraining (`stage1_cpt.py`)**:
   - `bf16` High-Rank rsLoRA targeting all text projections (including Gated DeltaNet `linear_attn` projections) + unfrozen embeddings with differential LR
   - Religious content capped at ≤25% (prioritizing living-variant parallel + rare variants), +15% Spanish/English replay
   - H200 zero-loss optimizations: `--grad-ckpt none`, `adamw_torch_fused`, `packing=True`, persistent Arrow cache
3. **Stage 2 — Secular Annealing & Multi-Task SFT (`stage2_sft.py`)**:
   - Religious content capped at ≤3% (tail variants only)
   - Bidirectional MT (`es↔nah`, `en↔nah`) with variant & orthography tags (30% tag dropout), secular continuations, lexical Q&A, deterministic orthography conversion (`Traditional/ACK/SEP ↔ INALI/SEP`), +18% ES/EN general chat replay
   - Trained strictly on assistant response tokens (`train_on_responses_only`) using Qwen's native non-thinking template
4. **Stage 3 — GRPO RL (Planned for `Qwen4-35B-A3B`)**:
   - Verifiable rewards: `chrF++` on gold pairs, INALI/SEP orthography compliance, zero-Spanish-leakage, length ratio, and round-trip consistency via co-located vLLM rollouts on H200
5. **Zero-Leakage Benchmarks (`eval_chrf.py`)**:
   - AmericasNLP 2021 `dev` (`es↔nah`) + Meta BOUQuET `dev` & `test` (`nhe`, `azz`, `nlv` × `es`/`en`), reporting raw `chrF++`, INALI-normalized `chrF++`, and `BLEU`.
