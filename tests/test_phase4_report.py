"""sfm.eval.phase4_report on a small synthetic results tree (no GPU, no network)."""

from __future__ import annotations

import json

import pytest

from sfm.eval import phase4_report as rep

SETS = rep.SETS


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _delta(a, delta, half):
    return {"a": a, "b": a + delta, "delta": delta, "ci": [delta - half, delta + half], "rel_delta": delta / a, "n": 10}


def _run(root, name, base, deltas, tokens=None, start=0):
    _write(
        root / name / "comparison.json",
        {"base": base, "runs": {f"cpt-{name}": {s: _delta(1.0, d, h) for s, (d, h) in deltas.items()}}},
    )
    _write(
        root / name / "train_result.json",
        {
            "step": 10,
            "start_step": start,
            "tokens": 320,
            "skipped_steps": [],
            "tokens_per_second": 100.0,
            "new_token_ids": 0,
        },
    )
    _write(root / name / "mix_meta.json", {"share": {"sinhala": 0.75}})
    _write(
        root / "bpb" / f"bpb_cpt-{name}.json",
        {
            "model": f"cpt-{name}",
            "sets": {
                s: {"bpb": 1.0 + d, "tokens": (tokens or {}).get(s, 100), "bytes": 400} for s, (d, _) in deltas.items()
            },
        },
    )


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "phase4"
    zero = {s: (0.0, 0.01) for s in SETS}
    _run(root, "abl-base", "gemma-3-1b-pt", {s: (-0.2, 0.01) for s in SETS})
    _write(
        root / "bpb" / "bpb_cpt-abl-base.json",
        {"model": "cpt-abl-base", "sets": {s: {"bpb": 1.0, "tokens": 100, "bytes": 400} for s in SETS}},
    )
    _run(root, "abl-base-s2", "cpt-abl-base", zero | {"sinhala": (0.002, 0.001)})
    # sinhala: CI excludes 0 but |0.0015| < seed 0.002 -> does not count; belebele: counts; english: CI spans 0
    _run(root, "abl-ro0", "cpt-abl-base", zero | {"sinhala": (-0.0015, 0.0005), "romanized_belebele": (0.3, 0.01)})
    _run(root, "abl-tokext", "cpt-abl-base", zero | {"sinhala": (-0.01, 0.001)}, tokens={"sinhala": 80}, start=4)
    runs = {
        "runs": {
            "abl-base": {"romanized_share": 0.15, "english_share": 0.1},
            "abl-base-s2": {"romanized_share": 0.15, "english_share": 0.1},
            "abl-ro0": {"romanized_share": 0.0, "english_share": 0.1},
            "abl-tokext": {"romanized_share": 0.15, "english_share": 0.1},
        }
    }
    return root, runs


def test_counts_needs_ci_and_seed_gap():
    assert rep.counts({"delta": -0.01, "ci": [-0.012, -0.008]}, 0.005)
    assert not rep.counts({"delta": -0.01, "ci": [-0.012, -0.008]}, 0.01)  # not larger than the seed gap
    assert not rep.counts({"delta": -0.01, "ci": [-0.02, 0.001]}, 0.0)  # CI includes zero


def test_ablation_rows_apply_the_seed_rule(tree):
    root, cfg = tree
    seed, rows = rep.ablation_rows(rep.load(root, cfg))
    assert seed["sinhala"] == pytest.approx(0.002)
    got = {(r["run"], r["set"]): r["counts"] for r in rows}
    assert got[("abl-ro0", "sinhala")] is False
    assert got[("abl-ro0", "romanized_belebele")] is True
    assert got[("abl-ro0", "english")] is False
    assert got[("abl-tokext", "sinhala")] is True
    assert all(r["run"] not in ("abl-base", "abl-base-s2") for r in rows)


def test_missing_seed_run_is_an_error(tree):
    root, cfg = tree
    runs = rep.load(root, cfg)
    del runs["abl-base-s2"]
    with pytest.raises(ValueError, match="abl-base-s2"):
        rep.ablation_rows(runs)


def test_build_writes_tables_chart_and_tokens_per_byte(tree, tmp_path):
    root, cfg = tree
    out = tmp_path / "summary"
    s = rep.build(root, None, cfg, out)
    assert (out / "summary.json").exists() and (out / "ablations.png").stat().st_size > 0
    tpb = {r["set"]: r for r in s["tokens_per_byte"]}
    assert tpb["sinhala"]["change"] == pytest.approx(-0.2) and tpb["english"]["change"] == 0
    ro = s["sweeps"]["romanized_share"]["sinhala"]
    assert [p["run"] for p in ro] == ["abl-ro0", "abl-base"] and ro[1]["rel"] == 0.0
    md = (out / "tables.md").read_text(encoding="utf-8")
    assert "| abl-ro0 | romanized_belebele | +0.3000 |" in md and "| abl-tokext | 10 | 320 | 4 |" in md


def test_clean_rows_use_the_seed_gap_of_the_subset():
    pair = lambda b, s, d: {  # noqa: E731
        "a": "cpt-abl-base",
        "b": b,
        "set": s,
        "texts": 10,
        "clean_texts": 7,
        "all": {"delta": d},
        "clean": {"delta": d, "ci": [d - 0.001, d + 0.001], "rel_delta": d},
    }
    pairs = [
        pair("cpt-abl-base-s2", "sinhala", 0.004),
        pair("cpt-abl-ro0", "sinhala", -0.003),
        pair("cpt-abl-en0", "sinhala", -0.01),
    ]
    rows = rep.clean_rows(pairs, rep.seed_clean_thresholds(pairs))
    assert {r["run"]: r["counts_clean"] for r in rows} == {"abl-ro0": False, "abl-en0": True}
