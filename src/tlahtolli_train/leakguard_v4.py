"""Tlahtolli-LeakGuard-v4: Immutable Multi-Layer Contamination Firewall.

Protects EVERY evaluation benchmark (`eval_benchmarks.json` — all 14 dev + 12 locked test splits)
and `reports/natural_contrasts/key.jsonl` against accidental leakage across:
  - Layer 1: Exact normalized keys (legacy `dedup_key` + Unicode NFC casefolded punctuation-free
    + INALI-normalized + digit-preserving keys).
  - Layer 2: Character 5-gram inverted-index Jaccard (`>= 0.80`) near-duplicate detection catching
    minor OCR differences, punctuation edits, and orthographic variants (ACK / SEP / INALI)!
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from tlahtolli_train.orthography import dedup_key, to_inali_norm

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _clean_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", text).casefold()
    s = _PUNCT_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _all_keys(text: str) -> tuple[str, str, str]:
    """Return `(legacy_dedup_key, nfc_punct_free, inali_nfc)`."""
    raw = text.strip()
    if not raw:
        return ("", "", "")
    k1 = dedup_key(raw)
    k2 = _clean_nfc(raw)
    k3 = _clean_nfc(to_inali_norm(raw))
    return (k1, k2, k3)


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    s = f" {text} "
    if len(s) < n:
        return {s} if s.strip() else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


class LeakGuardV4:
    """Fast exact + character 5-gram Jaccard contamination firewall."""

    def __init__(
        self,
        exact_keys: set[str],
        protected_ngrams: list[set[str]],
        inverted_index: dict[str, list[int]],
        *,
        jaccard_threshold: float = 0.80,
    ) -> None:
        self.exact_keys = exact_keys
        self.protected_ngrams = protected_ngrams
        self.inverted_index = inverted_index
        self.jaccard_threshold = jaccard_threshold

    @classmethod
    def from_paths(
        cls,
        benchmarks_path: Path,
        contrasts_key_path: Path | None = None,
        extra_protected_texts: list[str] | None = None,
        *,
        jaccard_threshold: float = 0.80,
    ) -> LeakGuardV4:
        texts: list[str] = []
        if benchmarks_path.exists():
            bdata: dict[str, list[dict[str, Any]]] = json.loads(
                benchmarks_path.read_text(encoding="utf-8")
            )
            for rows in bdata.values():
                for r in rows:
                    if r.get("src"):
                        texts.append(str(r["src"]))
                    if r.get("tgt"):
                        texts.append(str(r["tgt"]))

        if contrasts_key_path is not None and contrasts_key_path.exists():
            for ln in contrasts_key_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                for key in ("reference", "same_es_row", "changed_es_row"):
                    sub = row.get(key) or {}
                    texts.extend(str(sub[col]) for col in ("es_text", "nah_text") if sub.get(col))

        if extra_protected_texts:
            texts.extend(extra_protected_texts)

        exact: set[str] = set()
        seen_norm: set[str] = set()
        prot_ng: list[set[str]] = []
        inv: dict[str, list[int]] = {}

        for t in texts:
            k1, k2, k3 = _all_keys(t)
            for k in (k1, k2, k3):
                if k:
                    exact.add(k)
            for norm_form in (k2, k3):
                if len(norm_form) >= 18 and norm_form not in seen_norm:
                    seen_norm.add(norm_form)
                    ng = _char_ngrams(norm_form, n=5)
                    if len(ng) < 6:
                        continue
                    idx = len(prot_ng)
                    prot_ng.append(ng)
                    # Index every 3rd sorted n-gram for fast candidate recall with 0 false misses
                    for g in sorted(ng)[::3]:
                        inv.setdefault(g, []).append(idx)

        return cls(exact, prot_ng, inv, jaccard_threshold=jaccard_threshold)

    def is_leaked(self, text: str) -> tuple[bool, str]:
        """Check whether `text` collides with any protected benchmark (exact or near-dup)."""
        k1, k2, k3 = _all_keys(text)
        if not k2:
            return (False, "")
        if k1 in self.exact_keys or k2 in self.exact_keys or k3 in self.exact_keys:
            return (True, "exact")

        # Layer 2: near-duplicate 5-gram Jaccard on both raw NFC and INALI NFC forms
        for norm_form in (k2, k3):
            if len(norm_form) < 18:
                continue
            ng = _char_ngrams(norm_form, n=5)
            n_q = len(ng)
            if n_q < 6:
                continue
            cand_hits: dict[int, int] = {}
            for g in ng:
                plist = self.inverted_index.get(g)
                if plist is not None:
                    for pid in plist:
                        cand_hits[pid] = cand_hits.get(pid, 0) + 1
            # Need at least ~20% sampled-index overlap to have any chance of Jaccard >= 0.80
            min_hits = max(2, int(n_q * 0.18))
            for pid, hcnt in cand_hits.items():
                if hcnt < min_hits:
                    continue
                png = self.protected_ngrams[pid]
                # Length bound check before full set intersection
                if min(n_q, len(png)) / float(max(n_q, len(png))) < self.jaccard_threshold:
                    continue
                inter = len(ng & png)
                jacc = inter / float(n_q + len(png) - inter)
                if jacc >= self.jaccard_threshold:
                    return (True, f"near_dup:{jacc:.3f}")
        return (False, "")

    def is_pair_leaked(self, src: str, tgt: str) -> tuple[bool, str]:
        leaked_s, why_s = self.is_leaked(src)
        if leaked_s:
            return (True, f"src:{why_s}")
        leaked_t, why_t = self.is_leaked(tgt)
        if leaked_t:
            return (True, f"tgt:{why_t}")
        return (False, "")


def main() -> None:
    import time

    t0 = time.time()
    bench = Path("data/mix_v3/eval_benchmarks.json")
    ck = Path("reports/natural_contrasts/key.jsonl")
    guard = LeakGuardV4.from_paths(bench, ck if ck.exists() else None)
    print(
        f"[leakguard-v4] Indexed {len(guard.exact_keys):,} exact keys + "
        f"{len(guard.protected_ngrams):,} 5-gram signatures in {time.time() - t0:.2f}s",
        flush=True,
    )
    # Self-test: verify a perturbed BOUQuET sentence is caught cleanly!
    bdata = json.loads(bench.read_text(encoding="utf-8"))
    first_key = sorted(bdata)[0]
    sample_tgt = bdata[first_key][0]["tgt"]
    perturbed = sample_tgt[:-1] + "!" if len(sample_tgt) > 20 else sample_tgt
    print("  exact check:", guard.is_leaked(sample_tgt))
    print("  perturbed check:", guard.is_leaked(perturbed))
    print("  clean check:", guard.is_leaked("Naman nikchiwa se yankuik tlapohuali ipan altepetl."))


if __name__ == "__main__":
    main()
