"""End-to-end smoke test on the synthetic fixture (CPU, seconds).

Each phase extends this with its own stage, so `make smoke` always exercises the
whole pipeline built so far. Phase 0: fixture generation + basic statistics.

    python -m sfm.smoke [--workdir DIR]
"""

from __future__ import annotations

import argparse
import collections
import json
import tempfile
import unicodedata
from pathlib import Path

from sfm import fixtures
from sfm.env import device_report
from sfm.sinhala import sinhala_letter_ratio


def stage_fixture(workdir: Path) -> dict:
    docs = fixtures.make_corpus(n_clean=60, seed=0)
    path = fixtures.write_jsonl(workdir / "fixture.jsonl", docs)
    again = fixtures.read_jsonl(path)
    assert again == docs, "fixture round-trip through JSONL changed the data"
    kinds = collections.Counter(d["kind"] for d in docs)
    missing = set(fixtures.KINDS) - set(kinds)
    assert not missing, f"fixture missing kinds: {missing}"
    n_bytes = sum(len(d["text"].encode("utf-8")) for d in docs)
    non_nfc = sum(unicodedata.normalize("NFC", d["text"]) != d["text"] for d in docs)
    clean_ratio = min(sinhala_letter_ratio(d["text"]) for d in docs if d["kind"] == "clean_si")
    assert clean_ratio > 0.99, clean_ratio
    return {"docs": len(docs), "bytes": n_bytes, "non_nfc_docs": non_nfc, "kinds": dict(sorted(kinds.items()))}


def stage_corpus(workdir: Path) -> dict:
    """Phase 1: full corpus build on the fixture (local source, fixture benchmark text)."""
    from sfm.data_build import BuildConfig, build

    docs = fixtures.read_jsonl(workdir / "fixture.jsonl")
    src = [{"name": "fixture", "type": "local", "path": str(workdir / "fixture.jsonl"), "enabled": True}]
    bench = [docs[0]["text"][:120]]  # pretend the first document is benchmark text
    cfg = BuildConfig(out_dir=str(workdir / "corpus"), boilerplate_min_docs=3)
    stats = build(src, cfg, bench)
    assert stats["funnel"]["after_decontam"]["docs"] > 0
    for chart in ("size_by_source", "script_mix", "doc_length", "filter_funnel"):
        assert (workdir / "corpus" / "charts" / f"{chart}.png").exists()
    return {
        "kept_docs": stats["funnel"]["after_decontam"]["docs"],
        "removed": {k: v["docs"] for k, v in stats["removed"].items()},
    }


STAGES = [("fixture", stage_fixture), ("corpus", stage_corpus)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", default=None, help="keep outputs here (default: temp dir)")
    a = p.parse_args(argv)
    print("env:", json.dumps(device_report()))
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(a.workdir or tmp)
        workdir.mkdir(parents=True, exist_ok=True)
        for name, fn in STAGES:
            result = fn(workdir)
            print(f"[smoke] {name}: OK {json.dumps(result, ensure_ascii=False)}")
    print("[smoke] all stages passed")


if __name__ == "__main__":
    main()
