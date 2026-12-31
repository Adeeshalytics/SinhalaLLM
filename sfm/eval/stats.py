"""Bootstrap confidence intervals.

BPB over a set is a ratio of sums (total NLL / total bytes), so texts are resampled and the ratio is
recomputed on each resample. For a comparison of two models on the same texts the resample indices
are shared (paired bootstrap), which removes the variance that comes from which texts were drawn.
"""

from __future__ import annotations

import math

import numpy as np

LN2 = math.log(2)


def bpb_of(nll: np.ndarray, nbytes: np.ndarray) -> float:
    return float(nll.sum() / (LN2 * nbytes.sum()))


def paired_bpb_delta(
    nll_a: list[float],
    bytes_a: list[int],
    nll_b: list[float],
    bytes_b: list[int],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """BPB(b) - BPB(a) on the same texts, with a paired percentile bootstrap CI."""
    a, ba = np.asarray(nll_a, dtype=float), np.asarray(bytes_a, dtype=float)
    b, bb = np.asarray(nll_b, dtype=float), np.asarray(bytes_b, dtype=float)
    if len(a) != len(b) or not np.array_equal(ba, bb):
        raise ValueError("paired comparison needs the same texts (byte counts differ)")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    denom = LN2 * ba[idx].sum(1)
    deltas = b[idx].sum(1) / denom - a[idx].sum(1) / denom
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    base = bpb_of(a, ba)
    return {
        "a": round(base, 4),
        "b": round(bpb_of(b, bb), 4),
        "delta": round(bpb_of(b, bb) - base, 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "rel_delta": round((bpb_of(b, bb) - base) / base, 4),
        "n": len(a),
        "n_boot": n_boot,
    }


def total_nll_ratio(
    nll_a: list[float], nll_b: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """sum(b) / sum(a) for the same texts written two ways (a ratio of total bits), paired bootstrap CI."""
    a, b = np.asarray(nll_a, dtype=float), np.asarray(nll_b, dtype=float)
    if len(a) != len(b) or not len(a):
        raise ValueError("paired comparison needs the same, non-empty list of texts")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    lo, hi = np.quantile(b[idx].sum(1) / a[idx].sum(1), [alpha / 2, 1 - alpha / 2])
    return {"ratio": round(float(b.sum() / a.sum()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n": len(a)}


def bootstrap_mean(x: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean of per-item scores (accuracy: 0/1) with a percentile bootstrap CI."""
    a = np.asarray(x, dtype=float)
    if not len(a):
        return {"mean": None, "ci": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": round(float(a.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n": len(a)}


def paired_mean_delta(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """mean(b) - mean(a) over the same items, with a paired percentile bootstrap CI."""
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(xa) != len(xb) or not len(xa):
        raise ValueError("paired comparison needs the same, non-empty list of items")
    rng = np.random.default_rng(seed)
    d = xb - xa
    deltas = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return {
        "a": round(float(xa.mean()), 4),
        "b": round(float(xb.mean()), 4),
        "delta": round(float(d.mean()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "n": len(d),
        "n_boot": n_boot,
    }
