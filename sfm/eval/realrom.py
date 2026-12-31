"""Real Romanized Sinhala test sets, from SwaBhasha (test-only, never training).

`deshanksuman/SwaBhasha_Transliteration_Sinhala` (Apache-2.0) has 12,123 texts typed in Romanized
Sinhala by people, each with its Sinhala-script version: mostly Wikipedia-style sentences, some
social-media comments. Two sets with the same ids are written:

  real_romanized          the text as typed (Romanized by a person)
  real_romanized_sinhala  the same text in Sinhala script

Rules (DECISIONS.md, Phase 6): the Romanized side has no Sinhala letters and at least 20 Latin
letters; the Sinhala side is >= 95% Sinhala letters and >= 50 characters (so it has at least one
50-character contamination window); exact duplicates (case-insensitive Romanized text) are dropped.
Candidates are ordered by a hash of their row id; the Sinhala side of each is checked against the
corpus train split (the same windows as the Phase 4 audit; every candidate is scanned), and the
first `n` without overlap are kept. Overlapping comments are listed in overlap.json, not scored.

    python -m sfm.eval.realrom --csv test.csv --corpus "corpus/data/train/*.parquet" --out work/realrom
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from sfm.sinhala import is_sinhala_char, latin_letter_ratio, sinhala_letter_ratio
from sfm.text import normalize

SETS = ("real_romanized", "real_romanized_sinhala")
REPO = "deshanksuman/SwaBhasha_Transliteration_Sinhala"
REVISION = "90a1760de91b31f79848f5292a0f0b3670c40a0c"
MIN_SINHALA_CHARS = 50
MIN_LATIN_LETTERS = 20
MIN_N = 300  # smallest set still used when fewer than n texts are clean (DECISIONS #86)


def _clean(s: str) -> str:
    return " ".join(normalize(s).split())


def read_pairs(csv_path: str | Path) -> list[dict]:
    """(row id, Romanized, Sinhala) from the SwaBhasha CSV; the header may start with a BOM."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    ri, si = head.index("RomanizedSinhala"), head.index("Sinhala")
    return [
        {"id": f"swabhasha/{i}", "romanized": _clean(r[ri]), "sinhala": _clean(r[si])}
        for i, r in enumerate(rows[1:], start=1)
        if len(r) > max(ri, si)
    ]


def keep(pair: dict) -> bool:
    ro, si = pair["romanized"], pair["sinhala"]
    if any(is_sinhala_char(c) for c in ro):
        return False
    if sum(c.isascii() and c.isalpha() for c in ro) < MIN_LATIN_LETTERS or latin_letter_ratio(ro) < 0.95:
        return False
    return len(si) >= MIN_SINHALA_CHARS and sinhala_letter_ratio(si) >= 0.95


def _key(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"realrom:{s}".encode(), digest_size=8).digest(), "little")


def candidates(pairs: Iterable[dict]) -> list[dict]:
    """Filtered, de-duplicated pairs in a fixed order (hash of the row id)."""
    seen, out = set(), []
    for p in pairs:
        k = p["romanized"].lower()
        if keep(p) and k not in seen:
            seen.add(k)
            out.append(p)
    return sorted(out, key=lambda p: _key(p["id"]))


def select(cands: list[dict], n: int, overlapping: set[str]) -> list[dict]:
    return [p for p in cands if p["id"] not in overlapping][:n]


def overlap_ids(cands: list[dict], corpus_docs: Iterable[tuple[str, str]], workers: int = 0) -> dict:
    """Which candidates' Sinhala side shares a 50-character window with a train-split document."""
    from sfm.eval.contamination import WindowIndex, overlap_summary, scan

    index = WindowIndex([p["sinhala"] for p in cands])
    res = scan(index, corpus_docs, workers=workers)
    summary = overlap_summary([p["id"] for p in cands], res["per_text"])
    summary.pop("clean_ids")
    summary["train_documents"] = res["documents"]
    return summary


def romanizer_agreement(sinhala: list[str], romanized: list[str]) -> dict:
    """chrF of our noise-free romanizer's output against real Romanized text (a diagnostic, never tuned on)."""
    from sacrebleu.metrics import CHRF

    from sfm.romanize import romanize

    hyp = [romanize(s).lower() for s in sinhala]
    ref = [r.lower() for r in romanized]
    return {"chrf": round(CHRF().corpus_score(hyp, [ref]).score, 2), "n": len(hyp), "lowercased": True}


def build(
    csv_path: str | Path, out_dir: str | Path, corpus_docs=None, n: int = 1000, workers: int = 0, min_n: int = MIN_N
) -> dict:
    """Write the two sets: the first `n` candidates without corpus overlap (every candidate is scanned).

    With fewer than `n` clean candidates every clean one is used, down to `min_n` (DECISIONS #86); below
    that the build fails, after writing overlap.json so the scan is not lost.
    """
    from sfm.eval.sets import write_sets

    pairs = read_pairs(csv_path)
    cands = candidates(pairs)
    overlap = overlap_ids(cands, corpus_docs, workers) if corpus_docs is not None else None
    bad = {t["id"] for t in overlap["contaminated_texts"]} if overlap else set()
    out = Path(out_dir)
    if overlap is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "overlap.json").write_text(json.dumps(overlap, indent=1, ensure_ascii=False), encoding="utf-8")
    chosen = select(cands, n, bad)
    if len(chosen) < min(n, min_n):
        raise ValueError(f"only {len(chosen)} clean texts of {len(cands)}, need at least {min(n, min_n)}")
    sets = {
        SETS[0]: [{"id": p["id"], "text": p["romanized"]} for p in chosen],
        SETS[1]: [{"id": p["id"], "text": p["sinhala"]} for p in chosen],
    }
    sources = {
        "repo": REPO,
        "revision": REVISION,
        "rows": len(pairs),
        "kept_after_filters": len(cands),
        "scanned": len(cands),
        "overlapping": len(bad),
        "short_of_n": n - len(chosen),
        "corpus_checked": overlap is not None,
    }
    manifest = write_sets(sets, out_dir, sources)
    diag = romanizer_agreement([p["sinhala"] for p in chosen], [p["romanized"] for p in chosen])
    (out / "romanizer_agreement.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
    manifest["romanizer_agreement"] = diag
    return manifest


def main(argv: list[str] | None = None) -> dict:
    from sfm.tokenizer import iter_parquet_texts

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="SwaBhasha test.csv")
    p.add_argument("--corpus", default=None, help="glob of the corpus train-split parquet files")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--min-n", type=int, default=MIN_N)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    docs = iter_parquet_texts(a.corpus) if a.corpus else None
    m = build(a.csv, a.out, docs, a.n, a.workers, a.min_n)
    print(json.dumps({"sources": m["sources"], "romanizer_agreement": m["romanizer_agreement"]}))
    return m


if __name__ == "__main__":
    main()
