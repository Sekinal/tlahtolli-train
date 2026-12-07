# Tlahtolli-Train Experiment Log

Systematic, zero-leakage experimentation log for **Nahuatl & Pipil LLMs** trained on **Tlahtolli v2.1** (`1,475,274` total records / `39.1M` Nahuatl words across `30/30` Nahuan ISO 639-3 variants + Pipil `ppl`).

> **Zero-Leakage Guarantee:** Every training bundle enforces exact normalized key exclusion against all `AmericasNLP 2021` (`dev`) and `Meta BOUQuET` (`dev` + `test`) splits (`497` subtle web-crawl overlaps stripped automatically in `mix.py`). `Meta BOUQuET test` is never used for checkpoint or hyperparameter selection.

---

## Master Zero-Leakage Scoreboard (`chrF++` / `INALI-chrF++`)

### 1. Zero-Leakage `dev` (`n=150`/split, 14 splits)

| Experiment / Model | Params / Method | All 14 | `NAH → ES` (4) | `NAH → EN` (3) | `ES → NAH` raw / INALI (4) | `EN → NAH` raw / INALI (3) | Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 0:** `unsloth/Qwen3.5-4B` (zero-shot) | 4B dense | `12.58` | `17.30` | `17.49` | `7.61 / 9.07` | `7.97 / 9.11` | — |
| **Baseline 1:** `Thermostatic/neuraltranslate-27b-mt-nah-es-v1.2` | 27B Gemma-3 (Axolotl 10 ep) | — | `26.91` | — | `11.92 / 12.50` | — | `$0.45` eval |
| **Exp 001 — Stage 1:** `Qwen3.5-4B` CPT LoRA (`v1` mix) | `bf16` rsLoRA `r=64` + emb, 1.0 ep (`72.7M` tok) | `28.18` | `35.61` | `23.83` | `27.09 / 30.42` | `24.09 / 25.62` | `~$5.50` |
| **Exp 001 — Stage 2:** `Qwen3.5-4B` CPT + SFT LoRA (`v1` mix) | + `bf16` rsLoRA `r=32`, 1.5 ep (best @ 0.66–1.0 ep) | **`31.49`** | **`38.04`** | **`34.66`** | **`27.25 / 30.05`** | **`25.24 / 26.89`** | `$10.99` tot |
| **Exp 002 — Stage 1:** `Qwen3.5-4B` **Full `bf16` CPT** (`v2` mix) | `full_finetuning=True` (vision frozen), 1.5 ep (`~109M` tok) | *planned* | — | — | — | — | — |
| **Exp 002 — Stage 2:** `Qwen3.5-4B` **Clean `v2` SFT + ES→EN Pivot** | 1.0 ep, clean MT, +15k human-NAH `en↔nah` | *planned* | — | — | — | — | — |
| **Exp 003 — Stage 3:** `Qwen3.5-4B` **Verifiable-Reward GRPO/GSPO RL** | `chrF++` + INALI + anti-loop + lang-ID rewards | *planned* | — | — | — | — | — |

### 2. Untouched `Meta BOUQuET test` (`n=300`/split, 12 splits = `3,600` sentences)

| Model | All 12 | `azz→es` | `nlv→es` | `nhe→es` | `azz→en` | `nlv→en` | `nhe→en` | `es→azz` (raw/INALI) | `es→nlv` (raw/INALI) | `es→nhe` (raw/INALI) | `en→{azz,nlv,nhe}` raw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NeuralTranslate-27B v1.2` | — | `29.47` | `28.48` | `24.29` | — | — | — | — | — | — | — |
| **Exp 001 (`Qwen3.5-4B` LoRA v1)** | **`30.87`** | **`40.80`** | **`37.68`** | **`36.21`** | **`33.77`** | **`33.64`** | **`32.30`** | `29.36 / 30.30` | `29.43 / 30.33` | `25.16 / 30.70` | `27.06 / 26.16 / 18.83` |

---

## Detailed Experiment Notes & Error Analysis

### Exp 001 — `Qwen3.5-4B` Two-Stage `bf16` rsLoRA (`v1` Mix)
- **Hardware:** `1×H200 140GB` (`cosmic-raven-05`, `$3.80/h`).
- **Speed Optimization Discovered:**
  - `Qwen3.5-4B` has 24/32 Gated DeltaNet (`linear_attn`) layers + 8/32 `full_attention` layers.
  - PyTorch `2.12` Inductor hits `CantSplit` inside `gradient_checkpointing` recompute graphs; setting `--grad-ckpt none` + `adamw_torch_fused` + `packing=True` + `batch_size=8, grad_accum=4` (`65,536` tok/step) eliminated the bug AND ran at **`18,725 tok/s` (`3.50 s/step`, `695 W`, `97 GiB`)** in Stage 1 and **`21,140 tok/s` (`3.10 s/step`, `91 GiB`)** in Stage 2 (**`14.5×` faster** than L4).
- **Validation Curves:**
  - Stage 1 (`val_cpt`, 0 train overlap): `secular_mono` PPL `96.83 → 8.66`, `secular_parallel` `144.27 → 5.88`, `lexical_morph` `492.71 → 7.58`, `religious_parallel` `101.90 → 4.10`; overall `eval_loss` dropped monotonically through Step `1,110` (`2.291 → 2.137 → 2.026 → 1.952 → 1.924 → 1.922`).
  - Stage 2 (`val_sft`): `1.849` (pre-SFT) → `1.596` (Step 250) → `1.581` (Step 500) → **`1.567` (Step 750, `1.0` epoch)** → `1.606` (Step 1000, epoch 1.33). **Conclusion: peak SFT is cleanly at `1.0` epoch.**
- **Result vs. `NeuralTranslate-27B v1.2`:** Even at 4B LoRA, Exp 001 beat the 27B Gemma-3 model by **`+11.13` `chrF++`** on `dev` `NAH → ES` (`+10.82` on untouched `test`, >`2×` BLEU) and **`+17.55` INALI `chrF++`** (`2.4×`) on `ES → NAH`.
- **Error Analysis from Saved Traces ([`evals/stage2_sft_dev.json`](evals/stage2_sft_dev.json)):**
  1. **Spoken-transcript leakage & repetition loops on `en → azz`:** Raw `openslr92` speech transcripts (`i:n, i:n tamal, i:n tamaltsí:n`, `tamaj tamaj tamaj...`) polluted Stage-2 `azz` MT generation.
  2. **Software-UI localization bias in `nhe`:** Mozilla/TranslateWiki UI strings caused `Tepaktli ika mokixtis axkwalli tetonilistli:` → *"Para que salga un mensaje de error:"* / *"Invalid reason for loading:"*.
  3. **Classical `nci` dominance in Stage 2:** `77,426` `nci` examples vs. living dialects pulled `es → azz` slightly down (`31.27 → 28.58`).
  4. **`EN ↔ NAH` parallel starvation:** 93% of `v2.1` parallel pairs are `es ↔ nah`, leaving `en → nhe` at `18.83` (`22.24` INALI) vs `es → nhe` at `30.70` INALI.
  5. **LoRA capacity ceiling in CPT:** `r=64` LoRA left Gated DeltaNet `conv1d`, `A_log`, `dt_bias`, and `RMSNorm` frozen, and `val_cpt` was still falling at `1.0` epoch.

---

## Roadmap: Exp 002 → Exp 003 (Pushing `Qwen3.5-4B` to Its True Ceiling)

### Exp 002 — Full `bf16` CPT + Clean `v2` Mix + Lossless `ES→EN` Pivot + 1.0-Epoch SFT
1. **Mix v2 fixes (`tlahtolli_train.mix`):**
   - Exclude raw `openslr92` spoken-hesitation transcripts (`:` vowel-length colons / `...` / filler stutters) from Stage-2 MT (retain in Stage-1 CPT).
   - Cap software UI localization sources (`mozilla`, `translatewiki`, `pontoon`, `gnome`, `kde`, `cldr`) to `≤500` rows in Stage 2.
   - Cap Classical `nci` in Stage-2 MT to `22,000` rows and apply variant temperature balancing across modern living dialects (`nhe`, `nhw`, `azz`, `nlv`, `ngu`, `ncx`, `ncj`, `nch`, `nhi`, `ppl`, `ncl`, `nhg`, `nsu`).
   - Add **lossless `ES → EN` pivot augmentation** (`pivot_es_to_en.py`): translate only the *Spanish* side of `15,000` clean living-variant human `es ↔ nah` gold pairs into English using base `Qwen3.5-4B` (**zero synthetic Nahuatl!**) → adds `30,000` clean bidirectional `en ↔ {nhe, azz, nlv, nhw, ngu, ncx, ppl}` SFT turns.
2. **Stage 1 — Full `bf16` CPT (`full_finetuning=True`, vision frozen):**
   - Trains 100% of language parameters (~`3.7B`, including Gated DeltaNet `conv1d`, `A_log`, `dt_bias`, `RMSNorm`, and tied `248k` embeddings) at `LR = 3e-5` cosine, `1.5` epochs (`~109M` packed tokens) with `15%` ES/EN replay.
3. **Stage 2 — Clean `v2` Secular Annealing SFT (`1.0` epoch exact peak):**
   - Full `bf16` (`LR = 1.5e-5` cosine, `train_on_responses_only`) on the cleaned `v2` mix + `30k` pivoted `en ↔ nah` turns + `18%` ES/EN chat replay.

### Exp 003 — Stage 3 Verifiable-Reward GRPO / GSPO RL
- Online RL on `12,000` held-in clean living-variant parallel prompts (`es→nah`, `en→nah`, `nah→es`, `nah→en`) using Unsloth + `vLLM` rollouts (`G = 8` completions/prompt) with 4 deterministic rewards:
  - `0.45` sentence-level `chrF++` against human reference
  - `0.25` INALI-normalized `chrF++` (rewards valid morphology/meaning even across spelling variants)
  - `0.15` anti-repetition / n-gram diversity reward (kills loops dead)
  - `0.15` target-language purity & length-ratio reward (penalizes Spanish leakage in Nahuatl outputs and truncation)
- **Persistence Protocol:** All runs mount a persistent Lium volume (`tlahtolli-qwen35`) and verify local/Hub checksums before any pod removal.
