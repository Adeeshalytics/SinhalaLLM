"""End-to-end corpus build on the labelled fixture: each defect must be removed by its own rule."""

import collections
import glob
import json
import unicodedata

import pyarrow.parquet as pq
import pytest

from sfm import fixtures
from sfm.data_build import BuildConfig, build, split_of
from sfm.sinhala import VIRAMA, ZWJ, ZWNJ
from sfm.sources import iter_source

EXPECTED_RULE = {
    "romanized": "low_sinhala_ratio",
    "english": "low_sinhala_ratio",
    "symbols": "symbol_ratio",
    "short": "too_short",
    "repeated_lines": "repeated_lines",
}
ALWAYS_KEPT = {"mixed", "html", "boilerplate", "non_nfc", "stray_zw"}


def kind_of(doc_id: str) -> str:
    return doc_id.split("/", 1)[1].rsplit("-", 1)[0]


def run_build(tmp, corpus, workers=0, benchmark_texts=()):
    fixtures.write_jsonl(tmp / "src" / "fixture.jsonl", corpus)
    sources = [{"name": "fixture", "type": "local", "path": str(tmp / "src" / "*.jsonl"), "enabled": True}]
    cfg = BuildConfig(out_dir=str(tmp / "out"), workers=workers, boilerplate_min_docs=3, n_examples_per_rule=10_000)
    stats = build(sources, cfg, benchmark_texts)
    kept = [
        r
        for f in sorted(glob.glob(str(tmp / "out" / "data" / "*" / "*.parquet")))
        for r in pq.read_table(f).to_pylist()
    ]
    removed = [
        json.loads(line) for line in (tmp / "out" / "removed_examples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return stats, kept, removed


@pytest.fixture(scope="module")
def built(tmp_path_factory, corpus):
    return run_build(tmp_path_factory.mktemp("build"), corpus)


def test_each_defect_removed_by_its_rule(built):
    _, kept, removed = built
    by_kind = collections.defaultdict(collections.Counter)
    for r in removed:
        by_kind[kind_of(r["id"])][r["rule"]] += 1
    for kind, rule in EXPECTED_RULE.items():
        assert set(by_kind[kind]) == {rule}, (kind, by_kind[kind])
    kept_kinds = collections.Counter(kind_of(r["id"]) for r in kept)
    for kind in ALWAYS_KEPT:
        assert kept_kinds[kind] == 6, (kind, kept_kinds)
    # exactly one copy of each duplicate group survives
    assert kept_kinds["clean_si"] + kept_kinds["dup_exact"] + kept_kinds["dup_near"] == 60
    dup_rules = {r["rule"] for r in removed if kind_of(r["id"]) in {"clean_si", "dup_exact", "dup_near"}}
    assert dup_rules <= {"exact_duplicate", "near_duplicate"}


def test_kept_text_is_clean(built):
    _, kept, _ = built
    for r in kept:
        t = r["text"]
        assert unicodedata.is_normalized("NFC", t)
        assert ZWNJ not in t
        for i, ch in enumerate(t):
            if ch == ZWJ:
                assert t[i - 1] == VIRAMA or t[i + 1] == VIRAMA
        assert "<" not in t and "http" not in t
        assert "All rights reserved" not in t and "Share on Facebook" not in t
        assert r["script"] in {"sinhala", "mixed"}
        assert r["n_bytes"] == len(t.encode("utf-8"))


def test_splits_are_by_id(built):
    stats, kept, _ = built
    assert sum(v["docs"] for v in stats["by_split"].values()) == len(kept)
    assert len({r["id"] for r in kept}) == len(kept)


def test_stats_funnel_consistent(built):
    stats, kept, _ = built
    f = stats["funnel"]
    docs = [f[k]["docs"] for k in f]
    assert docs == sorted(docs, reverse=True) and docs[-1] == len(kept)
    assert sum(v["docs"] for v in stats["removed"].values()) + len(kept) == f["raw"]["docs"]
    assert sum(stats["doc_chars_hist"]["counts"]) == len(kept)


def test_report_outputs_exist(tmp_path, corpus):
    run_build(tmp_path, corpus[:40])
    out = tmp_path / "out"
    for name in ("stats.json", "samples.jsonl", "removed_examples.jsonl", "README.md"):
        assert (out / name).is_file(), name
    for chart in ("size_by_source", "script_mix", "doc_length", "filter_funnel"):
        assert (out / "charts" / f"{chart}.png").stat().st_size > 5000
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "configs:" in card and "data/train/*.parquet" in card


def test_decontamination_removes_benchmark_doc(tmp_path, corpus):
    target = next(d for d in corpus if d["kind"] == "clean_si")
    sentence = target["text"].split(". ")[1][:80]
    stats, kept, removed = run_build(tmp_path, corpus, benchmark_texts=[sentence])
    assert target["id"] not in {r["id"].split("/", 1)[1] for r in kept}
    assert stats["removed"]["benchmark_overlap"]["docs"] >= 1


def test_deterministic_rerun(tmp_path, corpus, built):
    _, kept2, _ = run_build(tmp_path, corpus)
    assert [r["id"] for r in kept2] == [r["id"] for r in built[1]]


@pytest.mark.slow
def test_workers_match_single_process(tmp_path, corpus, built):
    _, kept2, _ = run_build(tmp_path, corpus, workers=2)
    assert [(r["id"], r["text"]) for r in kept2] == [(r["id"], r["text"]) for r in built[1]]


def test_split_of_deterministic_and_proportional():
    ids = [f"src/{i}" for i in range(20_000)]
    c = collections.Counter(split_of(i) for i in ids)
    assert 150 < c["test"] < 250 and 150 < c["validation"] < 250
    assert [split_of(i) for i in ids[:100]] == [split_of(i) for i in ids[:100]]


def test_local_and_parquet_sources(tmp_path):
    import pyarrow as pa

    (tmp_path / "a.txt").write_text("සිංහල ලිපියක්", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text(
        json.dumps({"id": "x1", "text": "දෙවන"}, ensure_ascii=False) + "\n\n", encoding="utf-8"
    )
    docs = list(iter_source({"name": "loc", "type": "local", "path": str(tmp_path / "*")}))
    assert [(d.id, d.text) for d in docs] == [("loc/a", "සිංහල ලිපියක්"), ("loc/x1", "දෙවන")]

    from sfm.sources import _iter_parquet

    pq.write_table(pa.table({"text": ["එක", "", "දෙක"], "id": ["1", "2", "3"]}), tmp_path / "p.parquet")
    src = {"name": "pq", "text_field": "text", "id_field": "id", "url_field": "url"}  # url column absent
    got = [(d.id, d.text, d.url) for d in _iter_parquet(str(tmp_path / "p.parquet"), src)]
    assert got == [("pq/1", "එක", None), ("pq/3", "දෙක", None)]
    with pytest.raises(KeyError):
        list(_iter_parquet(str(tmp_path / "p.parquet"), {"name": "pq", "text_field": "content"}))


def test_gated_benchmark_error_message(monkeypatch):
    from sfm import sources

    def boom(*a, **k):
        raise PermissionError("403")

    monkeypatch.setattr(sources, "resolve_hub_files", boom)
    with pytest.raises(RuntimeError, match="accept the terms"):
        sources.fetch_benchmarks([{"name": "x", "repo_id": "o/x", "files": ["*"], "gated": True}])


def test_skip_filters_per_source(tmp_path):
    spam = "මම අද පාසල් ගියා සහ අපි ගෙදර ආවා. " * 8 + " casino casino casino casino"
    docs = [{"id": f"d{i}", "text": spam + f" {i} " + "වෙනස් " * i} for i in range(2)]
    for name in ("wiki", "web"):
        fixtures.write_jsonl(tmp_path / name / "x.jsonl", docs[:1] if name == "wiki" else docs[1:])
    sources = [
        {
            "name": "wiki",
            "type": "local",
            "path": str(tmp_path / "wiki" / "*.jsonl"),
            "enabled": True,
            "skip_filters": ["blocklist"],
        },
        {"name": "web", "type": "local", "path": str(tmp_path / "web" / "*.jsonl"), "enabled": True},
    ]
    stats = build(sources, BuildConfig(out_dir=str(tmp_path / "out"), dedup_threshold=1.01))
    assert stats["by_source"]["wiki"]["docs"] == 1 and stats["by_source"]["web"]["docs"] == 0
    assert stats["removed"]["blocklist"]["docs"] == 1
