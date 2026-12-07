"""Single-load evaluation, qualitative trace showcase, and vanilla HF export for Qwen4-35B-A3B.

Loads `Qwen4MoeForCausalLM` once on GPU, merges the saved `qwen4_delta.safetensors` in exact FP32,
runs:
  1. Qualitative native-speaker + dialect + Bible-bias stress traces,
  2. Zero-leakage `dev` benchmark suite (`14` splits, `n=150`),
  3. Untouched `Meta BOUQuET test` suite (`12` splits, `n=300`), and
  4. Optional vanilla HuggingFace merged safetensors export (copying Qwen4 remote-code `.py` files
     so `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` works out of the box).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from tlahtolli_train.eval_chrf import clean_generation, evaluate_suite
from tlahtolli_train.qwen4_engine import (
    Qwen4AdapterConfig,
    apply_qwen4_moe_rslora,
    encode_qwen4_eval_prompt,
    load_qwen4_delta_checkpoint,
    load_qwen4_text_lm,
    merge_qwen4_moe_rslora,
)

QUALITATIVE_PROMPTS: list[dict[str, str]] = [
    {
        "id": "ryu_seoul_nhn_en",
        "label": "EN → Central Nahuatl (nhn) [User Human Ref]",
        "prompt": (
            "Translate from English to Nahuatl (Central Nahuatl (nhn)). "
            "Output only the translation.\n"
            "My name is Ryu. Yes that's right! I'm living around Seoul. I was born here."
        ),
        "human_ref": (
            "Ne'huatl notocah Liyo. Ca quemahca! Ne'huatl nichanti itech Seol. Nican onitlacat."
        ),
    },
    {
        "id": "ryu_seoul_nhn_es",
        "label": "ES → Central Nahuatl (nhn) [User Human Ref]",
        "prompt": (
            "Traduce del español al náhuatl (variante: náhuatl central (nhn)). "
            "Responde solo con la traducción.\n"
            "Me llamo Ryu. ¡Sí, es verdad! Vivo en Seúl. Nací aquí."
        ),
        "human_ref": (
            "Ne'huatl notocah Liyo. Ca quemahca! Ne'huatl nichanti itech Seol. Nican onitlacat."
        ),
    },
    {
        "id": "ryu_seoul_nhe_en",
        "label": "EN → Eastern Huasteca Nahuatl (nhe)",
        "prompt": (
            "Translate from English to Nahuatl (Eastern Huasteca Nahuatl (nhe)). "
            "Output only the translation.\n"
            "My name is Ryu. Yes that's right! I'm living around Seoul. I was born here."
        ),
        "human_ref": "",
    },
    {
        "id": "ryu_seoul_azz_es",
        "label": "ES → Highland Puebla Nahuatl (azz)",
        "prompt": (
            "Traduce del español al náhuatl (variante: náhuatl de la Sierra de Puebla (azz)). "
            "Responde solo con la traducción.\n"
            "Me llamo Ryu. ¡Sí, es verdad! Vivo en Seúl. Nací aquí."
        ),
        "human_ref": "",
    },
    {
        "id": "ketsalkoatl_to_es",
        "label": "NAH → ES [Bible-Bias Stress Test]",
        "prompt": (
            "Traduce del náhuatl al español. Responde solo con la traducción.\n"
            "Ketsalkoatl, ajakatlakatl, toltekayotlakatl uan tlamichtitlakatl"
        ),
        "human_ref": "Quetzalcóatl, señor/hombre del viento, artista/tolteca y pescador/sabio",
    },
    {
        "id": "ketsalkoatl_to_en",
        "label": "NAH → EN [Bible-Bias Stress Test]",
        "prompt": (
            "Translate from Nahuatl to English. Output only the translation.\n"
            "Ketsalkoatl, ajakatlakatl, toltekayotlakatl uan tlamichtitlakatl"
        ),
        "human_ref": "",
    },
    {
        "id": "human_nhn_back_en",
        "label": "Central Nahuatl (nhn) → EN [User Human Sentence]",
        "prompt": (
            "Translate from Nahuatl (Central Nahuatl) to English. Output only the translation.\n"
            "Ne'huatl notocah Liyo. Ca quemahca! Ne'huatl nichanti itech Seol. Nican onitlacat."
        ),
        "human_ref": "My name is Ryu. Yes that's right! I live around Seoul. I was born here.",
    },
    {
        "id": "everyday_nhe_es",
        "label": "ES → Eastern Huasteca (nhe) [Everyday Conversation]",
        "prompt": (
            "Traduce del español al náhuatl (variante: náhuatl de la Huasteca Oriental (nhe)). "
            "Responde solo con la traducción.\n"
            "Buenos días, ¿cómo amaneciste? Hoy hace mucho frío en el pueblo, vamos a tomar café."
        ),
        "human_ref": "",
    },
    {
        "id": "everyday_nlv_es",
        "label": "ES → Orizaba / Zongolica (nlv) [Everyday Conversation]",
        "prompt": (
            "Traduce del español al náhuatl (variante: náhuatl de Orizaba (nlv)). "
            "Responde solo con la traducción.\n"
            "Mañana temprano vamos al mercado a comprar tortillas, frijoles y chiles verdes."
        ),
        "human_ref": "",
    },
    {
        "id": "everyday_ppl_es",
        "label": "ES → Pipil / Nawat (ppl) [Everyday Conversation]",
        "prompt": (
            "Traduce del español al náhuat pipil (variante: náhuat pipil (ppl)). "
            "Responde solo con la traducción.\n"
            "Buenos días, mi abuela vive cerca del río y cocina tortillas muy ricas."
        ),
        "human_ref": "",
    },
]


def _qwen4_eos_ids(tokenizer: Any) -> list[int]:
    raw = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
        tokenizer.convert_tokens_to_ids("<|endoftext|>"),
    ]
    return sorted({int(x) for x in raw if isinstance(x, int) and x >= 0})


def run_qualitative_traces(
    model: Any,
    tokenizer: Any,
    *,
    max_new_tokens: int = 160,
) -> list[dict[str, str]]:
    import torch

    model.eval()
    eos_ids = _qwen4_eos_ids(tokenizer)
    traces: list[dict[str, str]] = []
    for item in QUALITATIVE_PROMPTS:
        msgs = [{"role": "user", "content": item["prompt"]}]
        ids = encode_qwen4_eval_prompt(tokenizer, msgs, reasoning_effort="off")
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        mask = torch.ones_like(inp)
        with torch.inference_mode():
            out = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        gen = tokenizer.decode(out[0, len(ids) :], skip_special_tokens=True)
        traces.append(
            {
                "id": item["id"],
                "label": item["label"],
                "prompt": item["prompt"],
                "human_ref": item["human_ref"],
                "prediction": clean_generation(gen),
                "raw_prediction": gen.strip(),
            }
        )
    return traces


def export_vanilla_qwen4_hf(
    model: Any,
    tokenizer: Any,
    *,
    base_snapshot_dir: Path,
    export_dir: Path,
    max_shard_size: str = "5GB",
) -> dict[str, Any]:
    """Save merged `Qwen4MoeForCausalLM` + Qwen4 remote-code `.py` / tokenizer files + SHA256."""
    export_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = False
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = False
    model.save_pretrained(
        export_dir,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )
    tokenizer.save_pretrained(export_dir)

    # Copy Qwen4 remote-code Python files and generation_config from base snapshot so
    # `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` works standalone.
    copied: list[str] = []
    for src_file in sorted(base_snapshot_dir.iterdir()):
        if not src_file.is_file():
            continue
        if src_file.suffix == ".py" or src_file.name in {
            "generation_config.json",
            "chat_template.jinja",
            "tokenizer.tiktoken",
        }:
            dst = export_dir / src_file.name
            shutil.copy2(src_file, dst)
            copied.append(src_file.name)

    # Ensure config.json points to Qwen4MoeForCausalLM (text-only) without stale VL wrapper issues.
    cfg_path = export_dir / "config.json"
    if cfg_path.exists():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data["architectures"] = ["Qwen4MoeForCausalLM"]
        auto_map = cfg_data.get("auto_map")
        if isinstance(auto_map, dict):
            auto_map["AutoModelForCausalLM"] = "modeling_qwen4.Qwen4MoeForCausalLM"
            auto_map["AutoConfig"] = "configuration_qwen4.Qwen4MoeConfig"
            auto_map.pop("AutoModelForImageTextToText", None)
        cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute SHA256 manifest for every exported file.
    sha_map: dict[str, dict[str, Any]] = {}
    for p in sorted(export_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS.json":
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        sha_map[p.name] = {"size_bytes": p.stat().st_size, "sha256": h.hexdigest()}
    (export_dir / "SHA256SUMS.json").write_text(
        json.dumps(sha_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "export_dir": str(export_dir),
        "num_files": len(sha_map),
        "total_gb": round(sum(v["size_bytes"] for v in sha_map.values()) / (1024**3), 2),
        "copied_remote_code": copied,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-load traces + dev/test eval + vanilla HF export for Qwen4-35B-A3B."
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--delta-dir", type=Path, required=True)
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=Path("/root/tlahtolli-train/data/mix_v3/eval_benchmarks.json"),
    )
    parser.add_argument("--traces-out", type=Path, required=True)
    parser.add_argument("--dev-out", type=Path, required=True)
    parser.add_argument("--test-out", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--dev-samples", type=int, default=150)
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--ple-on-gpu", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[release] Loading Qwen4 base: {args.model}", flush=True)
    model, tokenizer, mem = load_qwen4_text_lm(
        args.model,
        device="cuda:0",
        gradient_checkpointing=False,
        ple_on_gpu=args.ple_on_gpu,
    )
    print(f"[release] Placement: {mem}", flush=True)

    man = json.loads((args.delta_dir / "delta_manifest.json").read_text(encoding="utf-8"))
    adapter_cfg = Qwen4AdapterConfig(**man["adapter_config"])
    apply_qwen4_moe_rslora(model, adapter_cfg)
    load_qwen4_delta_checkpoint(model, args.delta_dir)
    n_merged = merge_qwen4_moe_rslora(model)
    model.config.use_cache = True
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    print(
        f"[release] Merged {n_merged} rsLoRA modules in FP32 ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # 1. Qualitative traces first (takes ~15s!)
    print("[release] Running qualitative trace suite...", flush=True)
    traces = run_qualitative_traces(model, tokenizer, max_new_tokens=args.max_new_tokens)
    args.traces_out.parent.mkdir(parents=True, exist_ok=True)
    args.traces_out.write_text(json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8")
    for tr in traces:
        print(f"  [TRACE {tr['id']}] {tr['prediction']}", flush=True)

    # 2. Zero-leakage dev suite (14 splits)
    benchmarks: dict[str, list[dict[str, str]]] = json.loads(
        args.benchmarks.read_text(encoding="utf-8")
    )
    dev_keys = [k for k in sorted(benchmarks) if "_dev_" in k]
    print(
        f"[release] Running dev suite ({len(dev_keys)} splits, n={args.dev_samples})...",
        flush=True,
    )
    dev_res = evaluate_suite(
        model,
        tokenizer,
        benchmarks,
        bench_keys=dev_keys,
        max_samples=args.dev_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    dev_res["model"] = args.model
    dev_res["delta_dir"] = str(args.delta_dir)
    dev_res["split"] = "dev"
    dev_res["max_samples"] = args.dev_samples
    args.dev_out.parent.mkdir(parents=True, exist_ok=True)
    args.dev_out.write_text(json.dumps(dev_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[release] DEV DONE in {dev_res['elapsed_sec']}s | "
        f"ALL={dev_res['mean_chrfpp_all']} | "
        f"->NAH={dev_res['mean_chrfpp_to_nah']} (INALI={dev_res['mean_chrfpp_to_nah_inali']}) | "
        f"NAH->={dev_res['mean_chrfpp_from_nah']}",
        flush=True,
    )

    # 3. Untouched Meta BOUQuET test suite (12 splits, n=300)
    test_keys = [k for k in sorted(benchmarks) if "_test_" in k]
    print(
        f"[release] Running untouched test ({len(test_keys)} splits, n={args.test_samples})...",
        flush=True,
    )
    test_res = evaluate_suite(
        model,
        tokenizer,
        benchmarks,
        bench_keys=test_keys,
        max_samples=args.test_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    test_res["model"] = args.model
    test_res["delta_dir"] = str(args.delta_dir)
    test_res["split"] = "test"
    test_res["max_samples"] = args.test_samples
    args.test_out.parent.mkdir(parents=True, exist_ok=True)
    args.test_out.write_text(json.dumps(test_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[release] TEST DONE in {test_res['elapsed_sec']}s | "
        f"ALL={test_res['mean_chrfpp_all']} | "
        f"->NAH={test_res['mean_chrfpp_to_nah']} (INALI={test_res['mean_chrfpp_to_nah_inali']}) | "
        f"NAH->={test_res['mean_chrfpp_from_nah']}",
        flush=True,
    )

    # 4. Optional vanilla HF export (while merged model is already in memory!)
    if args.export_dir is not None:
        print(
            f"[release] Exporting vanilla Qwen4MoeForCausalLM -> {args.export_dir}...",
            flush=True,
        )
        exp_info = export_vanilla_qwen4_hf(
            model,
            tokenizer,
            base_snapshot_dir=Path(args.model),
            export_dir=args.export_dir,
        )
        print(f"[release] EXPORT DONE: {exp_info}", flush=True)

    print(f"[release] ALL COMPLETE in {(time.time() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
