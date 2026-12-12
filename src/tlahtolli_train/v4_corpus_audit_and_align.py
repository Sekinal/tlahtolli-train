"""Score the local v4 harvest on one GPU per process.

Run each command separately, from the repo root on a node with shared storage:

    for i in {0..7}; do
      CUDA_VISIBLE_DEVICES=$i python -m tlahtolli_train.v4_corpus_audit_and_align \
        audit-existing --shard-id "$i" --num-shards 8 &
    done
    wait

Substitute align-books for the second pass. Copy the entire harvest, benchmark
and contrast key files to the node. Use a fresh output directory per run.
The last completed book shard publishes globally deduplicated accepted.jsonl
and review.jsonl. Acceptance is a screening decision, not a measured precision.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl

from tlahtolli_train.v4_pdf_extract import BENCH, CONTRAST, OUT, Row, digest, excluded, file_hash

EMBED = "Thermostatic/tlahtolli-embed-4b-preview"
QE = "Thermostatic/tlahtolli-qe-4b-preview"
BASE = "Thermostatic/neuraltranslate-nahuatl-qwen3.5-4b-preview"


def load_embed() -> tuple[Any, Any]:
    from tlahtolli_train.qwen35_4b_gspo import load_qwen35_4b

    model, tok = load_qwen35_4b(EMBED, device="cuda:0", grad_ckpt=False)
    body = getattr(model, "model", model)
    return getattr(body, "language_model", body), tok


def verify(links: list[Row], batch_size: int) -> list[Row]:
    if not links:
        return []
    import torch
    from huggingface_hub import hf_hub_download

    from tlahtolli_train.tlahtolli_align import verify_links_with_qe4b

    gc.collect()
    torch.cuda.empty_cache()
    adapter = Path(hf_hub_download(repo_id=QE, filename="adapter_4b.safetensors"))
    head = Path(hf_hub_download(repo_id=QE, filename="qe_head.pt"))
    scored = verify_links_with_qe4b(
        links,
        qe_backbone=BASE,
        qe_adapter=adapter.parent,
        qe_head=head,
        src_lang="es",
        tgt_lang="nah",
        variant="unknown",
        mixed_links=True,
        batch_size=batch_size,
    )
    for row in scored:
        if not all(math.isfinite(row[k]) for k in ("cosine", "qe_fwd", "qe_rev", "qe_bi")):
            raise ValueError("Nonfinite model output")
        row.pop("qe_prob", None)  # A ranking logit has no calibrated probability.
        row.pop("status", None)
    return scored


def add_cosines(links: list[Row], model: Any, tok: Any, batch: int) -> None:
    from tlahtolli_train.tlahtolli_embed import encode_texts

    for i in range(0, len(links), 512):
        chunk = links[i : i + 512]
        texts = [r[k] for k in ("src", "tgt") for r in chunk]
        ids = tok(texts, truncation=False, padding=False)["input_ids"]
        # DP uses 128 tokens. Never promote links based on incomplete inputs.
        vectors = encode_texts(model, tok, texts, pool="last", batch_size=batch, device="cuda:0")
        a, b = vectors.chunk(2)
        for j, (row, sim) in enumerate(zip(chunk, (a * b).sum(dim=1).tolist(), strict=True)):
            row["cosine"] = round(float(sim), 6)
            row["truncated"] = max(len(ids[j]), len(ids[j + len(chunk)])) > 128


def audit_status(row: Row, rare: bool) -> str:
    """No rows are deleted. Noisy flags require joint evidence plus a structural defect."""
    if (
        row["truncated"]
        or row["src_lang"] == "fr"
        or row["tgt_lang"] == "fr"
        or not row["src"].strip()
        or not row["tgt"].strip()
    ):
        return "borderline"
    low, high = sorted((row["qe_fwd"], row["qe_rev"]))
    copy = row["src"].casefold().strip() == row["tgt"].casefold().strip()
    if not copy and row["cosine"] >= 0.80 and low >= 0.35 and row["len_ratio"] >= 0.35:
        return "clean_gold"
    if (
        not rare
        and row["variant"] != "unknown"
        and row["origin"] == "train"
        and row["tier"] == "parallel_silver"
        and not row["human_verified"]
        and row["cosine"] < 0.30
        and high < -1.5
        and row["len_ratio"] < 0.18
    ):
        return "noisy_drop"
    return "borderline"


def embed_existing(frame: pl.DataFrame, batch: int) -> list[Row]:
    items: list[Row] = []
    for i, r in enumerate(frame.iter_rows(named=True)):
        a, b = r["src_text"], r["tgt_text"]
        items.append(
            {
                "src": a,
                "tgt": b,
                "src_lang": r["src_lang"],
                "tgt_lang": r["tgt_lang"],
                "variant": r["variant"],
                "tier": r["tier"],
                "origin": r["origin"],
                "human_verified": r["human_verified"],
                "row": i,
                "margin": 0.0,
                "len_ratio": min(len(a), len(b)) / max(1, len(a), len(b)),
            }
        )
    items.sort(key=lambda r: max(len(r["src"]), len(r["tgt"])))
    if items:
        add_cosines(items, *load_embed(), batch)
    return items


def audit(args: argparse.Namespace, source: Path, out: Path) -> None:
    all_pairs = pl.read_parquet(source).with_row_index("harvest_row")
    variants = Counter(all_pairs["variant"].to_list())
    frame = all_pairs.gather_every(args.num_shards, offset=args.shard_id)
    items = verify(embed_existing(frame, args.batch_size), args.batch_size)
    items.sort(key=lambda r: r["row"])
    labels = [audit_status(r, variants[r["variant"]] < 2000) for r in items]
    result = frame.with_columns(
        *[
            pl.Series(k, [r[k] for r in items], dtype=pl.Float64)
            for k in ("cosine", "qe_fwd", "qe_rev", "qe_bi", "len_ratio")
        ],
        pl.Series("truncated", [r["truncated"] for r in items], dtype=pl.Boolean),
        pl.Series("audit_status", labels, dtype=pl.String),
    )
    path = out / f"audited_{args.shard_id:02d}_of_{args.num_shards:02d}.parquet"
    result.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    print(path, len(result), Counter(labels), flush=True)


def assign_books(docs: list[Row], n: int) -> list[list[Row]]:
    """Greedy balancing by total input sentences, independent of worker start order."""
    shards: list[list[Row]] = [[] for _ in range(n)]
    costs = [0] * n

    def cost(doc: Row) -> int:
        return len(doc["es_sents"]) + len(doc["nah_sents"])

    for doc in sorted(docs, key=cost, reverse=True):
        idx = min(range(n), key=costs.__getitem__)
        shards[idx].append(doc)
        costs[idx] += cost(doc)
    return shards


def link_keys(row: Row) -> set[bytes]:
    """Protect joined text and individual sentences inside 1:2 and 2:1 links."""
    return {digest(s) for s in (row["src"], row["tgt"], *row["components"])}


def propose(docs: list[Row], blocked: set[bytes], batch: int, band: int) -> list[Row]:
    if not docs:
        return []
    from tlahtolli_train.tlahtolli_align import align_documents_dp

    model, tok = load_embed()
    proposals: list[Row] = []
    for d in docs:
        es, nah = d["es_sents"], d["nah_sents"]
        links = align_documents_dp(
            es,
            nah,
            model,
            tok,
            pool="last",
            batch_size=batch,
            band=max(band, math.ceil(len(nah) / len(es))),
            device="cuda:0",
        )
        print(f"{d['doc_id']} {len(es)} x {len(nah)} -> {len(links)} DP links", flush=True)
        for row in links:
            i, j = row["src_span"]
            k, end = row["tgt_span"]
            row.update(
                doc_id=d["doc_id"],
                variant=d["variant_hint"],
                src_lang="es",
                tgt_lang="nah",
                src_pages=d["es_pages"][i:j],
                tgt_pages=d["nah_pages"][k:end],
                components=es[i:j] + nah[k:end],
            )
            keys = link_keys(row)
            if not keys.isdisjoint(blocked) or digest(row["src"]) == digest(row["tgt"]):
                continue
            row["fingerprints"] = sorted(k.hex() for k in keys)
            proposals.append(row)
    add_cosines(proposals, model, tok, batch)
    return proposals


def book_status(row: Row, min_margin: float, min_cosine: float, min_qe: float) -> str:
    """Conservative provisional thresholds. Calibrate against reviewed book links."""
    if (
        not row["truncated"]
        and row["margin"] >= min_margin
        and row["cosine"] >= min_cosine
        and min(row["qe_fwd"], row["qe_rev"]) >= min_qe
        and row["len_ratio"] >= 0.50
        and min(len(row[k].split()) for k in ("src", "tgt")) >= 5
        and all(max(pg) - min(pg) <= 1 for pg in [row["src_pages"], row["tgt_pages"]])
    ):
        return "accepted"
    return "review"


def write_jsonl(path: Path, rows: list[Row]) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finalize(parts: list[Path], out: Path) -> None:
    """All shards publish atomically. Concurrent last finishers produce identical results."""
    if not all(p.is_file() for p in parts):
        print("Waiting for remaining shard files. Last worker will merge.", flush=True)
        return
    rows = [r for p in parts for r in read_jsonl(p)]
    rows.sort(
        key=lambda r: (
            r["status"] == "accepted",
            min(r["qe_fwd"], r["qe_rev"]),
            r["cosine"],
            r["margin"],
        ),
        reverse=True,
    )
    seen: set[str] = set()
    buckets: dict[str, list[Row]] = {"accepted": [], "review": []}
    for row in rows:
        keys = row.pop("fingerprints")
        if not seen.isdisjoint(keys):
            continue
        seen.update(keys)
        buckets[row["status"]].append(row)
    for label, items in buckets.items():
        items.sort(key=lambda r: (r["doc_id"], r["src_span"]))
        write_jsonl(out / f"{label}.jsonl", items)
        print(label, len(items), flush=True)
    print("Removed repeated links:", len(rows) - sum(map(len, buckets.values())), flush=True)


def books(args: argparse.Namespace, source: Path, out: Path) -> None:
    root: Path = args.harvest_dir
    idx = root / "v21_keys.parquet"
    meta = json.loads((root / "v21_keys.meta.json").read_text())
    if (
        file_hash(idx) != meta["sha256"]
        or meta["sha256"]
        != json.loads((root / "harvest_summary.json").read_text())["v21_keys_sha256"]
    ):
        raise ValueError("Corrupt v2.1 exclusion index")
    # Hashes prevent mixing stale proposals from different inputs or thresholds.
    run_id = hashlib.sha256(
        json.dumps(
            [
                file_hash(source),
                file_hash(Path(__file__)),
                meta,
                file_hash(args.benchmarks),
                file_hash(args.contrasts_key),
                args.band,
                args.min_margin,
                args.min_cosine,
                args.min_qe,
                args.num_shards,
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]
    stage = out / ".proposals" / run_id
    stage.mkdir(exist_ok=True, parents=True)
    parts = [stage / f"shard_{i:02d}.jsonl" for i in range(args.num_shards)]
    blocked = set(pl.read_parquet(idx)["key"].to_list())
    for keys in excluded(args.benchmarks, args.contrasts_key):
        blocked.update(keys)
    docs = assign_books(read_jsonl(source), args.num_shards)[args.shard_id]
    candidates = propose(docs, blocked, args.batch_size, args.band)
    scored = verify(candidates, args.batch_size)
    for row in scored:
        row["status"] = book_status(row, args.min_margin, args.min_cosine, args.min_qe)
    write_jsonl(parts[args.shard_id], scored)
    print(
        "Shard", args.shard_id, "verified", len(scored), "unique vs v2.1 and holdouts", flush=True
    )
    finalize(parts, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit-existing", "align-books"):
        p = commands.add_parser(name)
        p.add_argument("--shard-id", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--harvest-dir", type=Path, default=OUT)
        p.add_argument("--output-dir", type=Path)
        p.add_argument("--benchmarks", type=Path, default=BENCH)
        p.add_argument("--contrasts-key", type=Path, default=CONTRAST)
        if name == "align-books":
            p.add_argument("--band", type=int, default=64)
            p.add_argument("--min-margin", type=float, default=1.12)
            p.add_argument("--min-cosine", type=float, default=0.85)
            p.add_argument("--min-qe", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 <= args.shard_id < args.num_shards or args.batch_size < 1:
        parser.error("Require 0 <= shard-id < num-shards and batch-size > 0")
    if args.num_shards > 1 and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.shard_id)
    root: Path = args.harvest_dir
    out: Path = args.output_dir or root / args.command
    out.mkdir(exist_ok=True, parents=True)
    summary = json.loads((root / "harvest_summary.json").read_text())
    if (
        file_hash(args.benchmarks) != summary["benchmark_sha256"]
        or file_hash(args.contrasts_key) != summary["contrast_sha256"]
    ):
        parser.error("Exclusions changed. Regenerate the harvest before scoring.")
    existing = args.command == "audit-existing"
    source = root / ("v21_secular_parallel.parquet" if existing else "bilingual_docs_raw.jsonl")
    if file_hash(source) != summary["parallel" if existing else "books"]["sha256"]:
        parser.error("Harvest file does not match the manifest")
    if existing:
        audit(args, source, out)
    else:
        books(args, source, out)


if __name__ == "__main__":
    main()
