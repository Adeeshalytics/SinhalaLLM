"""Benchmark decontamination by exact 50-character n-gram overlap.

Every 50-character window of every benchmark text (after whitespace/case normalisation)
is hashed into a sorted array. A corpus document is contaminated if any of its own
50-character windows appears in that array. 50 characters is roughly 8-10 Sinhala words:
long enough that a match is almost never coincidence, short enough to catch a copied
sentence inside a longer web page.

Benchmark files are read schema-agnostically: every string value of length >= n found
anywhere in a JSON / JSONL record is used. This avoids guessing column names and also
covers answer options and questions, not just passages.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from sfm.dedup import ngram_hashes, normalize_for_dedup

DEFAULT_N = 50


def strings_in(obj, min_len: int = DEFAULT_N) -> Iterator[str]:
    """Yield every string of at least `min_len` characters nested anywhere in `obj`."""
    if isinstance(obj, str):
        if len(obj) >= min_len:
            yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings_in(v, min_len)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings_in(v, min_len)


def read_benchmark_file(path: str | Path, min_len: int = DEFAULT_N) -> Iterator[str]:
    """Strings from a .json / .jsonl / .txt benchmark file."""
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield from strings_in(json.loads(line), min_len)
    elif path.suffix == ".json":
        with path.open(encoding="utf-8") as f:
            yield from strings_in(json.load(f), min_len)
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if len(line.strip()) >= min_len:
                    yield line.strip()


class Decontaminator:
    def __init__(self, texts: Iterable[str], n: int = DEFAULT_N):
        from sfm.text import normalize

        self.n = n
        parts, self.num_texts = [], 0
        for t in texts:
            t = normalize_for_dedup(normalize(t))
            if len(t) >= n:
                parts.append(ngram_hashes(t, n))
                self.num_texts += 1
        self.table = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.uint64)

    def __len__(self) -> int:
        return int(self.table.size)

    def matches(self, text: str) -> int:
        """Number of the document's n-gram windows that occur in a benchmark."""
        if self.table.size == 0:
            return 0
        t = normalize_for_dedup(text)
        if len(t) < self.n:
            return 0
        # self.table is sorted and unique: binary search is ~1000x faster than np.isin,
        # which re-sorts the whole table on every call.
        h = ngram_hashes(t, self.n)
        idx = np.searchsorted(self.table, h)
        idx[idx == self.table.size] = 0
        return int((self.table[idx] == h).sum())

    def save(self, path: str | Path) -> None:
        np.save(path, self.table)

    @classmethod
    def load(cls, path: str | Path, n: int = DEFAULT_N) -> Decontaminator:
        obj = cls([], n)
        obj.table = np.load(path)
        return obj
