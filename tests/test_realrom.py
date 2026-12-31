"""Phase 6: real Romanized test sets and bootstrap helpers (CPU, no torch)."""

from __future__ import annotations

import csv

import pytest

from sfm.eval import realrom, stats
from sfm.eval.sets import load_sets

SI = "මම අද උදේ ගෙදර ඉඳන් බස් එකේ නගරයට ගියා, එතැන ලොකු සෙනඟක් හිටියා"  # >= 50 chars


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # the real file starts with a BOM
        w = csv.writer(f)
        w.writerow(["RomanizedSinhala", "Sinhala", ""])
        for r in rows:
            w.writerow([*r, ""])


def test_filters_and_duplicates(tmp_path):
    good = "mama ada ude gedara indan bus eke nagarayata giya"
    rows = [
        (good, SI),
        (good.upper(), SI),  # duplicate (case-insensitive)
        ("mama අද gedara giya bus eke nagarayata", SI),  # Sinhala letters on the Romanized side
        ("ok", SI),  # too few Latin letters
        (good + " again", "short sinhala"),  # Sinhala side too short / not Sinhala
        (good + " ekak", SI + " extra english words here"),  # Sinhala side < 95% Sinhala letters
    ]
    p = tmp_path / "test.csv"
    _write_csv(p, rows)
    pairs = realrom.read_pairs(p)
    assert len(pairs) == 6 and pairs[0]["id"] == "swabhasha/1"
    cands = realrom.candidates(pairs)
    assert [c["id"] for c in cands] == ["swabhasha/1"]


def test_build_sets_share_ids_and_skip_overlap(tmp_path):
    import random

    words = SI.replace(",", "").split()
    rows = [
        (f"mama ada ude gedara giya number {i} kiyala", " ".join(random.Random(i).sample(words, len(words))))
        for i in range(30)
    ]
    p = tmp_path / "test.csv"
    _write_csv(p, rows)
    cands = realrom.candidates(realrom.read_pairs(p))
    bad = cands[0]
    # a train document containing the first candidate's Sinhala text overlaps it
    m = realrom.build(p, tmp_path / "out", corpus_docs=[("doc1", "අනෙක් පාඨය " + bad["sinhala"])], n=10)
    sets = load_sets(tmp_path / "out")
    ids = [x["id"] for x in sets["real_romanized"]]
    assert ids == [x["id"] for x in sets["real_romanized_sinhala"]] and len(ids) == 10
    assert m["sources"]["overlapping"] >= 1 and bad["id"] not in ids
    assert (tmp_path / "out" / "overlap.json").exists()
    assert 0 <= m["romanizer_agreement"]["chrf"] <= 100
    again = realrom.build(p, tmp_path / "out2", corpus_docs=[("doc1", "අනෙක් පාඨය " + bad["sinhala"])], n=10)
    assert again["sets"] == m["sets"]  # deterministic


def _rows(k):
    import random

    words = SI.replace(",", "").split()
    return [
        (f"mama ada ude gedara giya number {i} kiyala", " ".join(random.Random(i).sample(words, len(words))))
        for i in range(k)
    ]


def test_build_scans_every_candidate(tmp_path):
    # Kaggle, 2026-12-31: 78% of the first 1.5n candidates overlapped the corpus, so a pool of 1.5n was too small
    p = tmp_path / "test.csv"
    _write_csv(p, _rows(30))
    cands = realrom.candidates(realrom.read_pairs(p))
    docs = [(f"d{i}", c["sinhala"]) for i, c in enumerate(cands[:20])]
    m = realrom.build(p, tmp_path / "out", corpus_docs=docs, n=10, min_n=5)
    ids = [x["id"] for x in load_sets(tmp_path / "out")["real_romanized"]]
    assert len(ids) == 10 and not set(ids) & {c["id"] for c in cands[:20]}
    assert m["sources"]["scanned"] == 30 and m["sources"]["overlapping"] >= 20 and m["sources"]["short_of_n"] == 0


def test_build_short_of_n_uses_every_clean_comment(tmp_path):
    p = tmp_path / "test.csv"
    _write_csv(p, _rows(30))
    cands = realrom.candidates(realrom.read_pairs(p))
    docs = [(f"d{i}", c["sinhala"]) for i, c in enumerate(cands[:24])]
    m = realrom.build(p, tmp_path / "out", corpus_docs=docs, n=10, min_n=5)
    n_clean = 30 - m["sources"]["overlapping"]
    assert 5 <= n_clean < 10 and m["sources"]["short_of_n"] == 10 - n_clean
    assert len(load_sets(tmp_path / "out")["real_romanized"]) == n_clean


def test_build_needs_enough_clean(tmp_path):
    p = tmp_path / "test.csv"
    _write_csv(p, _rows(30))
    cands = realrom.candidates(realrom.read_pairs(p))
    docs = [(f"d{i}", c["sinhala"]) for i, c in enumerate(cands[:28])]
    with pytest.raises(ValueError):
        realrom.build(p, tmp_path / "out", corpus_docs=docs, n=10, min_n=5)
    assert (tmp_path / "out" / "overlap.json").exists()  # the scan is kept even when the build fails


def test_bootstrap_helpers():
    r = stats.bootstrap_mean([1, 0, 1, 1, 0, 1, 1, 1])
    assert r["mean"] == 0.75 and r["ci"][0] <= 0.75 <= r["ci"][1] and r["n"] == 8
    assert stats.bootstrap_mean([1, 0, 1]) == stats.bootstrap_mean([1, 0, 1])  # seed 0
    d = stats.paired_mean_delta([0, 0, 1, 0, 1, 0], [1, 1, 1, 0, 1, 1])
    assert d["delta"] == pytest.approx(0.5) and d["ci"][0] > 0
    with pytest.raises(ValueError):
        stats.paired_mean_delta([1], [1, 0])
    assert stats.bootstrap_mean([])["mean"] is None
