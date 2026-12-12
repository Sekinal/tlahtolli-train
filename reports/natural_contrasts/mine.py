# /// script
# requires-python = ">=3.11"
# dependencies = ["polars>=1.19", "ftfy==6.3.1", "sacrebleu==2.6.0"]
# ///
"""Run with uv run --no-project reports/natural_contrasts/mine.py.

Training-only diagnostics, never gold or a benchmark. No network data or eval files.
review.jsonl hides the reference, retrieval labels and scores. Use a separate
file for answers. Each record asks which rendering better preserves the Spanish
(A/B/both acceptable/neither/unsure), then why. For research, separately check
whether the original reference is valid, and check variety metadata and rights.
"""

import hashlib
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import polars as pl
import sacrebleu

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tlahtolli_train.orthography import to_inali_norm  # noqa: E402

TRAIN = ROOT / "data" / "mix_v3"
pivot = TRAIN / "pivot_es_source.parquet"
rows = pl.read_parquet(pivot).to_dicts()
mt = set()
for msgs, task in (
    pl.read_parquet(TRAIN / "stage2_sft.parquet").select("messages", "task").iter_rows()
):
    if "mt" in task:
        mt.add((msgs[0]["content"].partition("\n")[2].strip(), msgs[1]["content"].strip()))

groups = defaultdict(list)
frames = defaultdict(list)
overlap = Counter()
for i, r in enumerate(rows):
    s, n = r["es_text"].strip(), r["nah_text"].strip()
    v = r["variant"]
    groups[v, s].append(i)
    overlap[f"es_to_nah={int((s, n) in mt)},nah_to_es={int((n, s) in mt)}"] += 1
    w = s.casefold().split()
    if v != "unknown" and 5 <= len(w) <= 40:
        for j in range(len(w)):
            frames[v, r["source"], j, tuple(w[:j] + w[j + 1 :])].append(
                (i, re.sub(r"\W", "", w[j]))
            )

pairs = set()
for matches in frames.values():
    if 2 <= len(matches) <= 10:
        for (i, a), (j, b) in itertools.combinations(matches, 2):
            if a != b:
                pairs.add((i, j))


@lru_cache(None)
def score(i, j, norm):
    h, r = [rows[k]["nah_text"].strip() for k in (i, j)]
    if norm:
        h, r = to_inali_norm(h), to_inali_norm(r)
    return sacrebleu.sentence_chrf(h, [r], word_order=2).score


def provenance(i):
    return {field: rows[i][field] for field in ("record_id", "source", "es_text", "nah_text")}


rng = random.Random(20261211)
review, key = [], []
for a, b in sorted(pairs):
    for ref, foil in [(a, b), (b, a)]:
        x = rows[ref]["es_text"].strip()
        v = rows[ref]["variant"]
        for alt in groups[v, x]:
            if len({rows[i]["nah_text"].strip() for i in (alt, ref, foil)}) < 3:
                continue
            uid = hashlib.sha256(
                "|".join(rows[i]["record_id"] for i in (ref, alt, foil)).encode()
            ).hexdigest()[:16]
            ids = [alt, foil]
            rng.shuffle(ids)
            review.append(
                {
                    "id": uid,
                    "split": "train_probe",
                    "variant": v,
                    "es": x,
                    "A": rows[ids[0]]["nah_text"],
                    "B": rows[ids[1]]["nah_text"],
                }
            )
            item = {
                "id": uid,
                "variant": v,
                "same_es": "AB"[ids.index(alt)],
                "reference": provenance(ref),
                "same_es_row": provenance(alt),
                "changed_es_row": provenance(foil),
            }
            for method, norm in [("raw", False), ("inali", True)]:
                y, z = score(alt, ref, norm), score(foil, ref, norm)
                item[method] = {
                    "same_es": round(y, 4),
                    "changed_es": round(z, 4),
                    "changed_wins": z > y + 1e-8,
                    "tie": abs(z - y) <= 1e-8,
                }
            key.append(item)
rng.shuffle(review)
assert len({r["id"] for r in review}) == len(key)
summary = {
    "purpose": "Training diagnostics only. Unverified alignments. Comparisons share rows.",
    "pivot_sha256": hashlib.sha256(pivot.read_bytes()).hexdigest(),
    "pivot_rows": len(rows),
    "exact_stage2_mt": dict(overlap),
    "same_es_variant_multiple_rows": sum(len(g) > 1 for g in groups.values()),
    "one_token_pairs": len(pairs),
    "comparisons": len(key),
    "variants": Counter(r["variant"] for r in key),
    "unique_es": len({r["es"] for r in review}),
    "raw_and_inali_changed_wins": sum(
        r["raw"]["changed_wins"] and r["inali"]["changed_wins"] for r in key
    ),
}
for method in ("raw", "inali"):
    wins = [r for r in key if r[method]["changed_wins"]]
    summary[method] = {
        "changed_wins": len(wins),
        "ties": sum(r[method]["tie"] for r in key),
        "unique_es_changed_wins": len({r["reference"]["es_text"].strip() for r in wins}),
    }
for name, records in [("review", review), ("key", key)]:
    (OUT / f"{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
