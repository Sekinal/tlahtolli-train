# Tlahtolli-Train Experiment Log

Systematic, zero-leakage experimentation log for **Nahuatl & Pipil LLMs** trained on **Tlahtolli v2.1** (`1,475,274` total records / `39.1M` Nahuatl words across `30/30` Nahuan ISO 639-3 variants + Pipil `ppl`).

> **Zero-Leakage Guarantee:** Every training bundle enforces exact normalized key exclusion against all `AmericasNLP 2021` (`dev`) and `Meta BOUQuET` (`dev` + `test`) splits (`497` subtle web-crawl overlaps stripped automatically in `mix.py`). `Meta BOUQuET test` (`n=300`/split, `3,600` sentences) is **never** used for checkpoint or hyperparameter selection — evaluated strictly once on the winning `dev` checkpoint.

---

## Master Zero-Leakage Scoreboard (`chrF++` / `INALI-chrF++`)

### 1. Zero-Leakage `dev` (`n=150`/split, 14 splits = `2,100` sentences)

| Experiment / Model | Params / Method | All 14 | `NAH → ES` (4) | `NAH → EN` (3) | `ES → NAH` raw / INALI (4) | `EN → NAH` raw / INALI (3) | Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 0:** `unsloth/Qwen3.5-4B` (zero-shot) | 4B dense | `12.58` | `17.30` | `17.49` | `7.61 / 9.07` | `7.97 / 9.11` | — |
| **Baseline 1:** `Thermostatic/neuraltranslate-27b-mt-nah-es-v1.2` | 27B Gemma-3 (Axolotl 10 ep) | — | `26.91` | — | `11.92 / 12.50` | — | `$0.45` eval |
| **Exp 001 — Stage 1:** `Qwen3.5-4B` CPT LoRA (`v1` mix) | `bf16` rsLoRA `r=64` + emb, 1.0 ep (`72.7M` tok) | `28.18` | `35.61` | `23.83` | `27.09 / 30.42` | `24.09 / 25.62` | `~$5.50` |
| **Exp 001 — Stage 2:** `Qwen3.5-4B` CPT + SFT LoRA (`v1` mix) | + `bf16` rsLoRA `r=32`, 1.0 ep | `31.49` | `38.04` | `34.66` | `27.25 / 30.05` | **`25.24`** `/ 26.89` | `$10.99` tot |
| **Exp 002 — Stage 1:** Full-Param CPT (`Muon lr=1.5e-4`, 15% rep) | MXFP8 + FP32 master, 1.5 ep WSD (`108.7M` tok) | `25.80` | `31.67` | `30.30` | `22.43 / 25.54` | `17.98 / 19.71` | *(ablation)* |
| **Exp 002 — Branch A:** SFT v3 (`Muon lr=4e-5`) off Stable Trunk | Zero-bleed buckets + CE + NEFTune 5.0 | `28.38` | `33.76` | `32.98` | `25.38 / 27.93` | `20.58 / 23.07` | *(ablation)* |
| **Exp 002 — WiSE-FT 80/20:** `0.80 × BranchA + 0.20 × Base` | Diagnostic weight anchor (0 extra steps!) | `30.31` | `36.92` | `35.36` | `26.32 / 29.18` | `21.76 / 24.35` | `$0.00` |
| **Exp 002-v2 — Stage 1:** **Anchored Full-Param CPT** (`AdamW 3e-5`) | MXFP8 + FP32 master, **25% ES/EN rep**, 1.0 ep (`78.9M` tok) | `25.66` | `28.63` | `26.45` | `24.46 / 27.49` | `22.49 / 25.11` | `~$3.95` |
| **Exp 002-v2 — SFT Branch 1:** Full-Param SFT v3 (`AdamW 1.5e-5`) | Superfiltered 214k + 40k EN↔NAH pivot + 12% rep | `30.93` | `36.95` | `36.41` | `26.91 / 29.74` | `22.76 / 25.29` | `~$2.45` |
| **Exp 002-v2 — SFT Branch 2:** Full-Param SFT v3 (`Muon 3.5e-5`) | Same superfiltered SFT v3, Muon + seed `7777` | `31.04` | `37.44` | `35.70` | `26.67 / 30.19` | `23.65 / 26.28` | `~$3.00` |
| **Exp 002-v2 — WINNER:** **50/50 Model Soup (`Branch 1 + Branch 2`)** | `0.50 × AdamW + 0.50 × Muon` (fp32 soup -> bf16) | **`32.16`** | **`38.84`** | **`37.23`** | **`27.27 / 30.68`** | `24.73 /` **`27.39`** | **`~$9.40`** *(v2 run)* |

### 2. Untouched `Meta BOUQuET test` (`n=300`/split, 12 splits = `3,600` sentences)

| Model | All 12 | `azz→es` | `nlv→es` | `nhe→es` | `azz→en` | `nlv→en` | `nhe→en` | `es→azz` (raw/INALI) | `es→nlv` (raw/INALI) | `es→nhe` (raw/INALI) | `en→{azz,nlv,nhe}` raw (INALI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NeuralTranslate-27B v1.2` (27B) | — | `29.47` | `28.48` | `24.29` | — | — | — | — | — | — | — |
| `Exp 001 (Qwen3.5-4B LoRA v1)` | `30.87` | `40.80` | **`37.68`** | `36.21` | `33.77` | `33.64` | `32.30` | `29.36 / 30.30` | `29.43 / 30.33` | **`25.16`** `/ 30.70` | `27.06 /` **`26.16`** `/ 18.83` |
| **`Exp 002-v2 Model Soup 50/50`** | **`32.12`** | **`41.60`** | `37.32` | **`37.14`** | **`35.81`** | **`35.71`** | **`34.53`** | **`33.69 / 34.53`** | **`29.69 / 30.53`** | `24.99 /` **`31.92`** | **`27.53`** `/ 25.81 /` **`21.63`** (`28.58 / 26.83 / 27.61`) |

**Untouched `test` headline gains (`Exp 002-v2 Model Soup 50/50` vs. `Exp 001` & `NeuralTranslate-27B`):**
- **All 12 splits:** **`32.12`** vs. `30.87` (**`+1.25` `chrF++`** across `3,600` untouched sentences!)
- **`→ NAH` INALI average:** **`30.00`** (`ES→NAH = 32.33`, `EN→NAH = 27.67`) — first model to hit `30.00` INALI `chrF++` on untouched `Meta BOUQuET test`!
- **`ES → azz`:** **`33.69` raw / `34.53` INALI (`BLEU 9.95`)** — **`+4.33` `chrF++`** over Exp 001 (`29.36`)!
- **`EN → nhe`:** **`21.63` raw / `27.61` INALI** — **`+2.80` raw / `+5.37` INALI** over Exp 001 (`18.83 / 22.24`)!
- **`NAH → EN` (all 3 variants):** **`+2.04` to `+2.23` `chrF++`** across the board (`azz→en 35.81`, `nlv→en 35.71`, `nhe→en 34.53`, `BLEU 13.89–16.76`)!
- **`NAH → ES` vs. `NeuralTranslate-27B v1.2`:** **`+11.27` `chrF++` average advantage** (`+12.13` on `azz→es`, `+12.85` on `nhe→es`, `+8.84` on `nlv→es`) at **`6.5×` smaller parameter count** (`4.2B` vs. `27B`).

---

## Private HuggingFace Hub Artifacts (SHA256-Verified)

All overnight checkpoints and curated datasets are stored privately under `Thermostatic/` (`private=True`):
- **Winning SFT Champion (Model Soup 50/50):** `Thermostatic/qwen35-4b-tlahtolli-v21-exp002v2-sft-soup5050`
  - `model.safetensors`: `9,078,620,536` bytes, SHA256 `e9a62386b3602a7d14c844c06b90dccb86494f451a0900ee381146c8a87233d0`
  - Local verified copy: `checkpoints/exp002v2_sft_soup5050/`
- **Exp 002-v2 SFT Parent Branch 1 (`AdamW 1.5e-5`):** `Thermostatic/qwen35-4b-tlahtolli-v21-exp002v2-sft-branch1`
- **Exp 002-v2 SFT Parent Branch 2 (`Muon 3.5e-5`):** `Thermostatic/qwen35-4b-tlahtolli-v21-exp002v2-sft-branch2`
- **Exp 002-v2 Anchored Stage-1 CPT (`AdamW 3e-5`, 25% rep):** `Thermostatic/qwen35-4b-tlahtolli-v21-exp002v2-stage1`
- **Exp 002 Muon WSD Stage-1 CPT (`Muon 1.5e-4`, 15% rep):** `Thermostatic/qwen35-4b-tlahtolli-v21-exp002-stage1`
- **Curated SFT v3 + Lossless EN↔NAH Pivot Dataset:** `Thermostatic/tlahtolli-v21-sft-v3-curated`

---

## Detailed Experiment Notes & Scientific Discoveries

### Exp 002 vs. Exp 002-v2 — The Catastrophic-Forgetting Discovery & Model Soup Breakthrough

#### 1. Why High-LR Full-Param `Muon` (`1.5e-4`) Underperformed Despite Lower Nahuatl PPL (`5.63`)
- In **Exp 002** (`frontier_cpt.py` with `Muon lr=1.5e-4`, 15% ES/EN replay, 1.5 epochs = `108.7M` tokens, `825 TFLOPS` on `1× B200`), held-out Nahuatl perplexity dropped `16.3×` (`91.91 → 5.63`), **but** our live ES/EN retention probes caught massive catastrophic forgetting during the stable plateau:
  - `probe_en_ppl` exploded **`32.01 → 156.21` (`4.9×` worse!)** and `probe_es_ppl` rose **`32.38 → 95.94` (`3.0×` worse!)** at Step 1,000 (`stable_trunk`).
  - Even after Phase-1B recovery (`probe_en 72.33`, `probe_es 52.87`) and full Stage-2 SFT (`Branch A`), `dev` topped out at **`28.38`** with clear forgetting artifacts in traces (`"In the levant" → "In the Levites"`, `"En el Levante" → "Nopa levita"`).
- **Controlled WiSE-FT Diagnostic:** Blending `0.80 × BranchA + 0.20 × Base Qwen3.5-4B` (zero extra training!) jumped `dev` `chrF++` from **`28.38 → 30.31` (`+1.93` pts)** and `bouquet_dev_azz_to_es` from **`37.03 → 41.95` (`+4.92` pts)** — ironclad proof that pretrained ES/EN drift was the sole bottleneck.

#### 2. Anchored Full-Param `AdamW` CPT (`Exp 002-v2`) Eliminated Forgetting *and* Beat Muon on Every Bucket
- Switching Stage-1 CPT to **`AdamW` (`lr=3.0e-5`, `embed_lr=1.5e-5`, `FP32MasterOptimizer`, `25%` balanced ES/EN replay, `1.0` epoch cosine = `78.9M` tokens, `39.05 min` at `36,464 tok/s` / `920.1 TFLOPS`)** produced a textbook zero-forgetting CPT curve:
  - **Step 0 → Step 1,070 (`1.00 ep`):**
    - `nah_all_ppl`: `91.35 → 8.11 (250) → 6.71 (500) → 6.04 (750) → 5.73 (1000) →` **`5.71`** (`secular_parallel_ppl = 5.49`, `lexical_morph_ppl = 7.73`)
    - **`probe_es_ppl`:** `35.64 →` **`23.50`** (**improved `34%` over base!**)
    - **`probe_en_ppl`:** `40.10 →` **`29.32`** (**improved `27%` over base!**)
  - Right out of Stage 1 (zero SFT), `→NAH` INALI `chrF++` was already `26.47` (`+3.43` pts above Exp 002 Stage 1).

#### 3. Frontier Stage-2 SFT v3 + Perplexity Superfiltering + Lossless `ES→EN` Pivot
- **Lossless `ES→EN` Pivot (`pivot_es_to_en.py`):** Translated only the Spanish side of `20,000` clean living-variant human `es↔nah` pairs using base `Qwen3.5-4B` (**zero synthetic Nahuatl**) → **`39,908` bidirectional human-NAH `EN↔NAH` turns**.
- **Stage-1 CPT Perplexity Superfiltering (`superfilter_sft.py`):** Scored `205,026` candidate turns (`stage2_sft` + `39.9k` pivots, dropping `30,000` broken `mono_continuation` + `886` dirty/contaminated rows + capping `nci` MT to `<=6%`), stripped the worst `6%` highest-NLL misaligned outliers per task direction, harmonized `42,150` prompt headers to match `eval_chrf.py`, added `+11,817` explicitly-tagged INALI dual-view turns (`ortografía: inali`), boosted sparse living variants (`+15,603`), and deduplicated `5,830` exact clones → **`214,314` ultra-clean SFT v3 turns**.
- **Zero-Bleed Single-Turn Length-Bucketed Training (`frontier_sft.py`):**
  - Compiled `128 / 256 / 512 / 1024` buckets (1 turn/row, zero cross-turn GDN2 state bleed, SDPA-safe dummy rows, exact sequence-unit-weighted gradient accumulation, checkpointed chunked 248k-vocab loss, `FP32MasterOptimizer`, `NEFTune 5.0`, `12%` token-budgeted root-turn ES/EN chat replay).
  - **Branch 1 (`AdamW lr=1.5e-5`, `24.03 min`):** `secular_mt` val dropped monotonically `2.8661 → 1.5671`, hitting `dev` **`30.93`** (`NAH→EN = 36.41`).
  - **Branch 2 (`Muon lr=3.5e-5`, seed `7777`, `29.35 min`):** `secular_mt` val dropped `2.8661 → 1.6080`, hitting `dev` **`31.04`** (`→NAH INALI = 28.51`).
  - **50/50 Model Soup (`model_soup.py`, fp32 accumulation, tied-storage preserving):** **`dev = 32.16`** (**`+1.12` `chrF++` above BOTH parents simultaneously, beating both on 13/14 splits and all 4 direction averages!**) and untouched **`Meta BOUQuET test = 32.12` (`30.00` INALI `→NAH`)**!

#### 4. Qualitative Sample Traces (`evals/exp002v2_sft_soup5050_test.json`)
- **`es → azz` (`33.69` raw / `34.53` INALI, `BLEU 9.95`):**
  - *SRC:* `Todo lo que necesitas es pasta, carne picada, cebolla, leche, harina y, si quieres, un huevo.`
  - *REF:* `Nochi ten tikmonekiltia yej pasta, nakat tatetek, xonakat, leche, harina uan ta tikneki se piotet.`
  - *PRD:* `Nochi tein moneki, pasta, nakat tatejtektik, xonakat, leche, harina uan komo se kineki se piotet.` *(exact Sierra de Puebla `t`-dialect: `xonakat`, `piotet`, `tatejtektik`, zero `-tl` leakage!)*
- **`en → nhe` (`21.63` raw / `27.61` INALI — `+5.37` INALI over Exp 001):**
  - *SRC:* `All you will need is pasta, ground beef, onions, milk, flour, and an egg if you'd like.`
  - *PRD:* `Nochi tlen monequiz: pasta, nacatl cuechtic, xonacatl, chichihualayotl, textli, ce totoltetl tlan ticnequi.` *(fluent Huasteca Nahuatl with authentic lexicon `nacatl cuechtic`, `chichihualayotl`, `textli`; raw vs INALI gap of `+5.98` pts is pure Traditional→INALI spelling preference — prime target for Stage-3 RL!)*
- **`nhe → en` (`34.53` `chrF++`, `BLEU 16.16`):**
  - *SRC:* `Nochi tlen moneki eli pasta tlakwalli, nakatl tlen tehtekitok, xonakatl, lechi, harina wan, tlah tikneki se, tekistli.`
  - *PRD:* `Everything you need is pasta, meat, onion, milk, flour, and, if you want, eggs.`

---

### Exp 001 — `Qwen3.5-4B` Two-Stage `bf16` rsLoRA (`v1` Mix)
- **Hardware:** `1×H200 140GB` (`cosmic-raven-05`, `$3.80/h`, `$10.99` total).
- **Validation Curves:** Stage-1 `val_cpt` dropped `2.291 → 1.922`; Stage-2 `val_sft` peaked at `1.0` epoch (`1.567`), rising at `1.33` ep (`1.606`).
- **Result vs. `NeuralTranslate-27B v1.2`:** Beat 27B Gemma-3 by `+11.13` `chrF++` on `dev` `NAH→ES` (`+10.82` on `test`) and `+17.55` INALI `chrF++` on `ES→NAH`.

---

## Systems Engineering: Frontier Blackwell (`B200` / `B300`) Stack & Code Hardening

### 1. Single-GEMM Forward+Backward Precision Sweep (`sm_103a`)

| Precision + Compiler | `Qwen3.5-4B` MLP (`32768×2560×9216`) | `27B` MLP (`16384×5120×17408`) | Output `std` Parity |
| :--- | :---: | :---: | :---: |
| `bf16` eager | `1,484.7 TFLOPS` | `1,715.4 TFLOPS` | `0.578` |
| `bf16` + `torch.compile` | `1,630.7 TFLOPS` (`+10%`) | `1,805.5 TFLOPS` (`+5%`) | `0.578` |
| `float8 tensorwise` + compile | `1,745.0 TFLOPS` (`+18%`) | `2,116.5 TFLOPS` (`+23%`) | `0.577` |
| **`MXFP8` (`tcgen05` `1×32` `E8M0`)** | **`2,140.6 TFLOPS` (`+44%`)** | **`2,658.4 TFLOPS` (`+55%`)** | **`0.578` (exact)** |
| `NVFP4` (`RHT + 2D`) + compile | `1,711.4 TFLOPS` (`+15%`) | `2,651.0 TFLOPS` (`+55%`) | `0.585` |

### 2. End-to-End `Qwen3.5-4B` (`4.21B` Active) Training Stack Ladder

| Stack Configuration | Batch | Throughput | Est. End-to-End TFLOPS | Peak VRAM | Speedup vs H200 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| H200 Full `bf16` CPT (`adamw_torch_fused`) | `B=8 × 4` | `13,100 tok/s` | `331 TF` | `38.9 GiB` | `1.00×` |
| Raw B300 HF `bf16` eager | `B=8` | `19,628 tok/s` | `496 TF` | `199.4 GiB` | `1.50×` |
| `+ Liger FLCE + torch.compile + MXFP8 + FLA 0.6.1` (B300, no FP32 master) | `B=16` | `42,726 tok/s` | `1,079 TF` (`1.08 PFLOPS`) | `151.5 GiB` | `3.26×` |
| **`+ FP32 Master Weights + AdamW + MXFP8 + FLA 0.6.1` (B200 production)** | **`B=12 × 3`** | **`36,464 tok/s`** | **`920.1 TF`** | **`159.1 GiB`** | **`2.78×`** |

### 3. Multi-Round Adversarial Code Audits & Engineering Bar
- Completed **3 rounds of independent adversarial subagent audits** (ML Systems/Numerics, Data/SFT/Orthography Integrity, Type Safety/Lint Architecture) fixing **15+ P0/P1 issues**:
  - `FP32MasterOptimizer` eliminating bf16 sub-ULP underflow & dead weight decay + non-finite `grad_norm` guard
  - `torch.compiler.set_stance("force_eager")` eliminating Dynamo recompile-limit fallback OOM during variable-length validation
  - Right-padded + source-masked `eval_nll_buckets` (halved false Step-0 probe PPL `69.1 → 32.4`)
  - Checkpointed chunked 248k-vocab SFT loss + exact unit-weighted cross-bucket gradient accumulation + SDPA-safe dummy rows
  - `\n`-preserving `clean_turn_text`, Mexican `¿` preservation, FR/LA prompt guard, zero-collision tagged INALI dual-view, deduplicated 50/50 balanced `polish`, and `orthography.py` fixes (`CH`, `yejuantin→yehwantin`, `dedup_key` accents, `hora` preservation)
  - Tied-storage & `use_cache=True` preserving clean HF safetensors export (`8.5G`, `723` keys)
- **Static & Unit Quality Gate:** `basedpyright` (`typeCheckingMode = "strict"`, `failOnWarnings = true`) = **`0` errors, `0` warnings**; 22-rule `ruff` = **`0` errors**; `pytest` = **`24/24` passing** (including PyTorch FP32-master, safetensors-tying, and DFT/CE tests).

---

## Next Stage (Ready for Operator Launch): Exp 003 — Stage-3 Verifiable-Reward GRPO / GSPO RL
- **Starting checkpoint:** `Thermostatic/qwen35-4b-tlahtolli-v21-exp002v2-sft-soup5050` (`dev = 32.16`, untouched `test = 32.12`, `30.00` INALI `→NAH`).
- **Immediate RL upside identified from `test` traces:**
  1. `es→nhe` (`24.99` raw vs `31.92` INALI) and `en→nhe` (`21.63` raw vs `27.61` INALI) show `+6` to `+7` pts of pure orthography headroom (Traditional → INALI).
  2. Direct sentence-level `chrF++` (0.45) + INALI `chrF++` (0.25) + anti-repetition (0.15) + format/target-language purity (0.15) via `stage3_rl_grpo.py` (`GSPO` + `Dr.GRPO`) on `12,000` clean held-in living-variant prompts targets **`34–36+` `chrF++`** on untouched `Meta BOUQuET test`.
