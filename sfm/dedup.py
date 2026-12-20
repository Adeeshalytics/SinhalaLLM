"""Exact and near-duplicate detection.

Exact:  BLAKE2b-128 of whitespace/case-normalised text; first occurrence wins.
Near:   MinHash over character 5-grams (128 permutations) + LSH with 16 bands x 8 rows.
        Candidate pairs from LSH are confirmed with the signature-estimated Jaccard >= 0.8.

Everything is vectorised with numpy and fully deterministic (no Python `hash()`, which is
salted per process), so worker processes and reruns agree bit for bit.

Why these numbers: with b=16 bands of r=8 rows, the probability that a pair with true
Jaccard s becomes a candidate is 1 - (1 - s^8)^16: about 0.03 at s=0.5, 0.50 at s=0.70,
0.92 at s=0.80 and 0.99 at s=0.85. The S-curve's midpoint sits just below the 0.8 threshold,
so true near-duplicates are found while dissimilar pairs rarely need checking.
"""

from __future__ import annotations

import hashlib

import numpy as np

_P = np.uint64(0x100000001B3)  # FNV prime: polynomial base for rolling n-gram hashes
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S32 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(32)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: spreads bits so polynomial hashes behave like random numbers."""
    x = x ^ (x >> _S30)
    x = x * _M1
    x = x ^ (x >> _S27)
    x = x * _M2
    return x ^ (x >> _S31)


def codepoints(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)


def ngram_hashes(text: str, n: int) -> np.ndarray:
    """64-bit hash of every character n-gram of `text` (len(text) - n + 1 values).

    Texts shorter than n give one hash of the whole text (empty text gives none).
    """
    c = codepoints(text)
    if c.size == 0:
        return np.zeros(0, dtype=np.uint64)
    if c.size < n:
        n = c.size
    length = c.size - n + 1
    h = np.zeros(length, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * _P + c[k : k + length]
        return _mix64(h)


def normalize_for_dedup(text: str) -> str:
    return " ".join(text.lower().split())


def exact_key(text: str) -> bytes:
    return hashlib.blake2b(normalize_for_dedup(text).encode("utf-8"), digest_size=16).digest()


class ExactDedup:
    def __init__(self) -> None:
        self.seen: set[bytes] = set()

    def is_duplicate(self, key: bytes) -> bool:
        """True if seen before; otherwise records the key and returns False."""
        if key in self.seen:
            return True
        self.seen.add(key)
        return False


class MinHasher:
    """Computes MinHash signatures. Stateless apart from the fixed permutation parameters."""

    def __init__(self, num_perm: int = 128, ngram: int = 5, seed: int = 0, chunk: int = 4096):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.ngram = ngram
        self.chunk = chunk
        # multiply-shift hashing: h_i(x) = (a_i * x + b_i) mod 2^64, keep the top 32 bits
        self.a = (rng.integers(0, 2**63, num_perm, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)  # odd
        self.b = rng.integers(0, 2**63, num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        shingles = np.unique(ngram_hashes(normalize_for_dedup(text), self.ngram))
        sig = np.full(self.num_perm, np.iinfo(np.uint32).max, dtype=np.uint32)
        if shingles.size == 0:
            return sig
        a, b = self.a[:, None], self.b[:, None]
        with np.errstate(over="ignore"):
            for i in range(0, shingles.size, self.chunk):
                part = shingles[None, i : i + self.chunk]
                hv = ((a * part + b) >> _S32).astype(np.uint32)
                np.minimum(sig, hv.min(axis=1), out=sig)
        return sig


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def estimated_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


class NearDedup:
    """Streaming near-duplicate filter: call `check_and_add` once per document, in order.

    The first document of a near-duplicate cluster is kept; later ones are reported as
    duplicates of it.
    """

    def __init__(self, num_perm: int = 128, bands: int = 16, rows: int = 8, threshold: float = 0.8):
        if bands * rows != num_perm:
            raise ValueError(f"bands*rows must equal num_perm ({bands}*{rows} != {num_perm})")
        self.bands, self.rows, self.threshold = bands, rows, threshold
        self.buckets: list[dict[int, int]] = [{} for _ in range(bands)]
        self.sigs: list[np.ndarray] = []  # signatures of kept documents
        self.ids: list[str] = []
        self.candidates_checked = 0

    def band_keys(self, sig: np.ndarray) -> list[int]:
        rows = sig.reshape(self.bands, self.rows).astype(np.uint64)
        h = np.zeros(self.bands, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for j in range(self.rows):
                h = _mix64(h * _P + rows[:, j])
        return h.tolist()

    def check_and_add(self, doc_id: str, sig: np.ndarray) -> str | None:
        """Return the id of the kept document this one duplicates, or None (and keep it)."""
        keys = self.band_keys(sig)
        tried: set[int] = set()
        for band, key in enumerate(keys):
            idx = self.buckets[band].get(key)
            if idx is not None and idx not in tried:
                tried.add(idx)
                self.candidates_checked += 1
                if estimated_jaccard(sig, self.sigs[idx]) >= self.threshold:
                    return self.ids[idx]
        idx = len(self.sigs)
        self.sigs.append(sig)
        self.ids.append(doc_id)
        for band, key in enumerate(keys):
            self.buckets[band].setdefault(key, idx)
        return None
