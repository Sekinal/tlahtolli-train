# Qwen3.5-4B on Blackwell

**Status — opt-in, awaiting GPU measurements.** No production entry point, dependency manifest or lockfile changed. The local CPU run used PyTorch 2.12.0 and Transformers 5.2.0. The 3–8× range is a target for workloads dominated by fallback kernels, redundant prefill or padding. No SM120 or SM100 throughput, CUDA memory or live server result is claimed.

## What the warning means

[Qwen's configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) has 24 GatedDeltaNet (GDN) and 8 full-attention layers. [Transformers 5.2.0](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) checks four imports together for the warning, then binds each callable separately on each instance. Missing convolution alone triggers the warning even with FLA recurrence active. SDPA handles the eight full-attention layers. Inspect `fs.dispatch(model)` before changing anything.

* In this checkout `load_qwen35_4b` calls `b300_engine.patch_qwen35_frontier_kernels`. There is no local `_patch_fla_kernels`. The old helper assigns a module global after construction, misses cached instance attributes and leaves decode update untouched. Its norm replacement expects `variance_epsilon`, while FLA's fused norm exposes `eps`. Keep the constructor's norm.
* The [0.6.1 meta-package](https://pypi.org/pypi/flash-linear-attention/0.6.1/json) requires Transformers ≥5.6.2. The repo lock resolves 5.26.0. For the pinned trainer use [fla-core 0.6.1](https://pypi.org/project/fla-core/0.6.1/) alone in a clean environment. It ships `fla.ops.gated_delta_rule.{chunk_gated_delta_rule,fused_recurrent_gated_delta_rule}` and `fla.modules.causal_conv1d.{causal_conv1d,causal_conv1d_update}`. The missing-module log warrants checking the pod's installed wheel and import path.
* The shim transposes BCT to BTC for autograd Triton convolution, uses keyword weights for in-place updates and preserves strided histories. Strict patching checks all required bindings. With `require_triton=False`, unavailable operations use grouped PyTorch convolution or HF recurrence. No separate causal-conv1d extension or nvcc build is needed.

## Where work is saved

| Workload | Audit and intervention | What to measure |
|---|---|---|
| SFT, replay, RL | GSPO already selects active targets, but its 1,024-row checkpoint can span a whole microbatch. Use 64-row checkpointed linear CE for per-action losses or optional fused Liger for scalar SFT. | At 248,320 classes, one FP32 logits buffer drops from 970 to 60.625 MiB for 1,024 vs 64 rows. This 16× ratio applies to the buffer. Reprojection costs time. Measure total peak separately. |
| Coldstart, VariantID, Embed | These paths already pad to local maxima. Sort by token length within shuffled windows, cap rows and padded tokens, then shuffle batches. Keep paired positives, negatives, labels and advantages together. | Compare useful tokens to padded tokens. A 40-token mean in a 160-wide batch offers at most 4× less token work. Preserve global mask denominators and contrastive negative sets. |
| Packing | `pack = fs.PackedSequenceCollator(device="cuda:0")(rows, labels)`, then `h = pack.forward(model)`. Use `h[:, :-1]` and `pack.labels[:, 1:]`. | Segment starts are ignored. RoPE resets, a dense block-causal mask isolates SDPA, and both FLA kernels receive cumulative offsets. Disable layer checkpointing for packing. Dense masks cost quadratic space, so compare short packs to buckets. |
| Training step | Existing rank-stabilized LoRA uses two extra GEMMs then scale/add. Fuse the latter with B via addmm. Preserve adapter disabling and FP32 export. `BatchedMasterStep` reuses existing Muon and fused AdamW groups, batches FP32 copies and clipping. | Try checkpoint intervals 0, 4, 2 on 96 GB and start smaller on 5090. Test dynamic compilation separately. Only the AdamW substep supports capture. The finite-norm check synchronizes. |
| RL13, THINK_GATE_0, chrF and MBR | Existing RL13 repeats a prompt four times and each plan twice. Fork all four cache banks after one prompt, finish plans independently, then fork two answers. Identical MBR prompts share prefill within a batch. | G=4 and M=2 remove 4× and 2× repeated work in their respective stages. MBR@32 can prefill once. Forking copies state. Compare end-to-end tokens/s including copies and sampling. |
| QE, Judge, Embed and alignment | QE already sorts by character count but transfers scalar scores individually. Embed and chrF use input order. Sort tokenized rows once, restore order on device and transfer batched scores. | Keep last-token QE/Judge pooling, normalized embeddings, forward/reverse link order, truncation flags and audit thresholds. Flash SDPA is optional with fallback for unsupported masks. |

The local engine compacts finished rows and restores input order. It uses one-token cached steps because the pinned HF implementation resets GDN on multi-token continuations. It synchronizes for token decisions and does not refill free slots mid-batch. Use a serving scheduler for continuous admission. Sampling changes RNG consumption. Check greedy equality and compare sampled distributions and downstream rewards separately.

## One-line integration points after benchmarking

Import `from tlahtolli_train import frontier_stack as fs` in each consumer. These are substitutions at the indicated sites.

| Site | Hook |
|---|---|
| `qwen35_4b_gspo.py` after device placement, replacing the old patch try/except | `kinfo = fs.patch_gdn(model)` |
| `qwen35_4b_think_coldstart.py` body of Controller.generate | `return fs.controller_generate(self, prefixes, temperature, thinking=thinking)` |
| Coldstart and RL replay, replacing the imported logprob helper | `from tlahtolli_train.frontier_stack import token_logprobs as compute_4b_chunked_token_logprobs` |
| `qwen35_4b_think_rl.py` rollout, replacing plan through answer generation | `plans, prefixes, answers = fs.factored_samples(actor, prompt, G, M)` |
| `tlahtolli_variant_id.py` immediately after Qwen adapter attachment | `fs.tune_training(full_model, compile_layers=True, checkpoint_every=0 if args.no_grad_ckpt else 2)` |
| `v4_corpus_audit_and_align.py` add_cosines, replacing encode_texts and retaining the existing raw length check | `vectors = fs.score_texts(model, tok, texts, pool="last", batch_size=batch, max_length=128)` |
| `tlahtolli_align.py` replacing both directional QE calls | `sf, sr = fs.score_texts(lm, qtok, fwd_txts + rev_txts, head=hd, batch_size=batch_size, max_length=320).view(2, -1).tolist()` |

For Judge pass the paired strings and its own head with max length 640. For Embed retain the existing prefix before tokenization and the configured pooling mode. In `eval_chrf.py` pass unpadded Qwen3.5 prompt IDs to `fs.FastCompactingGenerator(model, pad=text_tok.pad_token_id, eos=text_tok.eos_token_id).generate(batch_ids, max_new_tokens)`. Decode the returned suffixes directly. Leave the Qwen4 multi-EOS branch intact.

## Hardware acceptance run

Use an isolated Linux trainer with the intended PyTorch 2.12+cu130 and its matching Triton already installed. Avoid syncing the repo GPU extra into this environment.

```sh
python3 -m pip install 'transformers==5.2.0' 'fla-core==0.6.1' einops
python3 -m pip check
PYTHONPATH=src python3 -m pytest tests/test_frontier_stack.py -ra
PYTHONPATH=src python3 -m tlahtolli_train.frontier_stack bench --model Qwen/Qwen3.5-4B --batch-size 4 --length 256 --decode 64 --fanout 4 --warmup 3 --repeats 10
```

Repeat per device with fanout 1 and 4, then 32 with a matching batch size if memory allows. On two PRO GPUs start with one actor and one scorer process on separate devices. Confirm capability, 24 patched layers and Triton update in JSON. CUDA runs synchronize each timed region and report absolute and incremental peak allocated bytes. The baseline uses installed HF dispatch, repeated prefill, uncompressed greedy decode, unsorted QE and dense SFT. Both variants use identical synthetic IDs, rank-16 adapters and a synthetic QE head of production shape. Decode excludes prompt prefill and starts from its greedy seed. Prefill counts logical request tokens. SFT counts shifted targets. OOM is reported per workload. Rerun on real length traces before rollout. Gate adoption on CUDA numerical tests, chrF++, forced-close rate, reward calibration and actual peak memory.

## Optional serving process

The [0.11 registry](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/models/registry.py) lacks Qwen3.5. [vLLM 0.19.1](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/model_executor/models/qwen3_5.py) implements hybrid state copying and LoRA-aware GDN projections and rejects Mamba cache mode `all`. Use [align mode](https://docs.vllm.ai/en/v0.19.1/cli/serve/) in a **separate**, trusted, loopback-only Linux environment with a compatible Blackwell wheel and driver. Serve the actor's exact base revision.

```sh
python3 -m pip install 'vllm==0.19.1'
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 4096 --enable-prefix-caching --mamba-cache-mode align \
  --enable-sleep-mode --enable-lora --max-lora-rank 64 --max-loras 2
```

1. Construct `bridge = fs.VLLMRolloutBridge(local, "Qwen/Qwen3.5-4B")` with the matching local engine. Use `bridge.generate` for standard stops. Custom thinking delimiters stay local. Aligned prefix caching may miss short prefixes.
2. Drain requests, call `bridge.sleep()` for [level 1 offload](https://docs.vllm.ai/en/latest/features/sleep_mode/), update the trainer, and call `fs.export_peft(actor.model, revision_dir, base_model)` on a fresh shared path. This folds rsLoRA scaling into B. The repo's raw adapter alone lacks PEFT metadata.
3. Call `bridge.wake()`, then `bridge.sync_lora(unique_name, revision_dir)` before admitting work. Check fixed prompts against the trainer, including GDN projections. Retire old revisions via `bridge.unload_lora(old_name)`. A failed sync raises and disables remote generation. HTTP generation failures fall back locally. Keep [runtime adapter endpoints](https://docs.vllm.ai/en/stable/features/lora/) private.
4. For changed base weights restart from the new merged checkpoint and discard stale caches. An [SGLang alternative](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) uses a drained worker with `/release_memory_occupation`, `/resume_memory_occupation` and `/update_weights_from_disk` for merged revisions. Validate hybrid cache invalidation and parity before resuming traffic.

