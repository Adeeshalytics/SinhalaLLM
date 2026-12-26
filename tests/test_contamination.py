"""Test-set contamination audit (sfm.eval.contamination), on synthetic Sinhala text."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sfm import fixtures
from sfm.eval import contamination as C


@pytest.fixture()
def texts():
    rng = random.Random(7)
    return [fixtures.paragraph(rng, (6, 8)) for _ in range(4)]


def _corpus(texts):
    rng = random.Random(8)
    filler = lambda: fixtures.paragraph(rng, (4, 6))  # noqa: E731
    a, b = texts[0], texts[1]
    return [
        ("d1", filler() + " " + a[10:80] + " " + filler()),  # 70 characters of text 0 inside another page
        ("d2", filler() + "\n" + b + "\n" + filler()),  # all of text 1
        ("d3", b.upper()),  # text 1 again; windows are compared case-insensitively
        ("d4", filler()),
        ("d5", a[:40] + " " + filler()),  # 40 characters of text 0: shorter than one window
    ]


def test_scan_finds_shared_windows(texts):
    idx = C.WindowIndex(texts)
    res = C.scan(idx, _corpus(texts))
    assert res["documents"] == 5
    t0, t1, t2, t3 = res["per_text"]
    assert t0["docs"] == 1 and t0["examples"] == ["d1"] and 0 < t0["matched"] < t0["windows"]
    assert t0["matched"] == len(texts[0][10:80]) - 50 + 1  # every 50-char window of the copied slice
    assert t1["docs"] == 2 and t1["matched"] == t1["windows"] and t1["examples"] == ["d2", "d3"]
    assert t2["matched"] == t3["matched"] == t2["docs"] == 0


def test_scan_with_workers_matches_serial(texts):
    idx = C.WindowIndex(texts)
    docs = _corpus(texts) * 3
    assert C.scan(idx, docs, workers=2, batch_size=2) == C.scan(idx, docs, batch_size=4)


def test_window_shared_by_two_texts_counts_for_both():
    common = "අ" * 10 + " ශ්‍රී ලංකාවේ ප්‍රධාන නගරය කොළඹ වන අතර එය බටහිර වෙරළේ පිහිටා ඇත " + "ආ" * 10
    texts = [common + " පළමු", "දෙවන " + common]
    res = C.scan(C.WindowIndex(texts), [("d", common)])
    assert [p["docs"] for p in res["per_text"]] == [1, 1]


def test_overlap_summary(texts):
    res = C.scan(C.WindowIndex(texts), _corpus(texts))
    s = C.overlap_summary(["a", "b", "c", "d"], res["per_text"])
    assert s["texts"] == 4 and s["contaminated"] == 2 and s["share_contaminated"] == 0.5
    assert s["clean_ids"] == ["c", "d"]
    assert [t["id"] for t in s["contaminated_texts"]] == ["a", "b"]
    assert s["matched_window_share"]["over_90pct"] == 1  # text 1 is copied whole


def _result(name, nll, nbytes, sets=("sinhala",)):
    per = {"per_text_nll": list(nll), "per_text_bytes": list(nbytes)}
    return {"model": name, "sets": {s: dict(per) for s in sets}}


def test_subset_bpb_and_shorter_results():
    mask = np.array([True, False, True, True])
    r = _result("m", [10.0, 20.0, 30.0], [100, 100, 100])  # scored on the first 3 texts only
    out = C.subset_bpb(r, {"sinhala": mask, "english": mask})
    s = out["sinhala"]
    assert "english" not in out
    assert s["texts"] == 3 and s["clean_texts"] == 2
    assert s["all"] == round(60 / (math.log(2) * 300), 4)
    assert s["clean"] == round(40 / (math.log(2) * 200), 4)
    assert s["contaminated"] == round(20 / (math.log(2) * 100), 4)


def test_clean_pairs_use_common_texts_and_mask():
    mask = np.array([True, True, False, True])
    results = {
        "a": _result("a", [10, 10, 10, 10], [50, 50, 50, 50]),
        "b": _result("b", [5, 5, 50], [50, 50, 50]),
    }
    (row,) = C.clean_pairs(results, [("a", "b"), ("a", "missing")], {"sinhala": mask})
    assert row["texts"] == 3 and row["clean_texts"] == 2
    assert row["clean"]["delta"] == round(10 / (math.log(2) * 100) - 20 / (math.log(2) * 100), 4)
    assert row["all"]["delta"] > 0 > row["clean"]["delta"]


def test_main_end_to_end(tmp_path, texts):
    from sfm.eval.sets import write_sets

    sets = {
        "sinhala": [{"id": f"t{i}", "text": t} for i, t in enumerate(texts)],
        "romanized_synth": [{"id": f"t{i}", "text": "x" * 60} for i in range(4)],
        "english": [{"id": "e0", "text": "an english paragraph that is long enough to score " * 2}],
    }
    write_sets(sets, tmp_path / "evalsets")
    rows = _corpus(texts)
    (tmp_path / "train").mkdir()
    pq.write_table(
        pa.table({"id": [i for i, _ in rows], "text": [t for _, t in rows]}), tmp_path / "train" / "0.parquet"
    )
    bpb_dir = tmp_path / "bpb"
    bpb_dir.mkdir()
    for name, nll in (("gemma-3-1b-pt", [8.0, 8, 8, 8]), ("sinhalagpt-small", [4.0, 2, 8, 8])):
        r = _result(name, nll, [100] * 4, sets=("sinhala", "romanized_synth"))
        (bpb_dir / f"bpb_{name}.json").write_text(json.dumps(r))
    (bpb_dir / "bpb_broken.json").write_text(json.dumps({"model": "broken", "error": "OOM"}))
    argv = ["--corpus", str(tmp_path / "train" / "*.parquet"), "--evalsets", str(tmp_path / "evalsets")]
    out = C.main(argv + ["--bpb-dir", str(bpb_dir), "--out", str(tmp_path / "out")])
    assert out["summary"]["overlap"]["contaminated"] == 2
    assert out["summary"]["overlap"]["clean_ids"] == ["t2", "t3"]
    sg = out["scores"]["sinhalagpt-small"]
    assert sg["sinhala"]["clean"] == sg["romanized_synth"]["clean"] == round(16 / (math.log(2) * 200), 4)
    assert "broken" not in out["scores"]
    pair = next(p for p in out["pairs"] if p["set"] == "sinhala")
    assert pair["a"] == "gemma-3-1b-pt" and pair["clean"]["delta"] == 0.0 and pair["all"]["delta"] < 0
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "2 of 4 paragraphs contaminated" in md and "| sinhalagpt-small | sinhala |" in md
    assert json.loads((tmp_path / "out" / "overlap.json").read_text(encoding="utf-8"))["train_documents"] == 5


def test_main_refuses_derived_set_with_other_ids(tmp_path, texts):
    from sfm.eval.sets import write_sets

    sets = {
        "sinhala": [{"id": f"t{i}", "text": t} for i, t in enumerate(texts)],
        "mixed_synth": [{"id": f"other{i}", "text": t} for i, t in enumerate(texts)],
    }
    write_sets(sets, tmp_path / "evalsets")
    (tmp_path / "train").mkdir()
    pq.write_table(pa.table({"id": ["d"], "text": ["x"]}), tmp_path / "train" / "0.parquet")
    argv = ["--corpus", str(tmp_path / "train" / "*.parquet"), "--evalsets", str(tmp_path / "evalsets")]
    with pytest.raises(ValueError, match="same paragraphs"):
        C.main(argv + ["--out", str(tmp_path / "out")])
