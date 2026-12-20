import json

import pytest

from sfm.eval.sets import build_sets, eval_seed, load_sets, write_sets
from sfm.romanize import make_romanized


@pytest.fixture()
def sets(corpus):
    si = [(d["id"], d["text"]) for d in corpus if d["kind"] == "clean_si"]
    en = [("en1", "This is an English paragraph about buses and offices. " * 6)]
    return build_sets(si, en, belebele_latn=["Siyaluma swara " * 20, "Siyaluma swara " * 20], n=30, min_chars=100)


def test_sets_shapes_and_pairing(sets):
    assert len(sets["sinhala"]) == 30
    assert [r["id"] for r in sets["romanized_synth"]] == [r["id"] for r in sets["sinhala"]]
    for s, r in zip(sets["sinhala"], sets["romanized_synth"], strict=True):
        assert r["text"] == make_romanized(s["text"], eval_seed(s["id"]))
        assert r["text"].isascii()
    assert len(sets["english"]) == 1
    assert len(sets["romanized_belebele"]) == 1  # duplicates removed
    assert "romanized_real" not in sets


def test_selection_independent_of_input_order(corpus):
    si = [(d["id"], d["text"]) for d in corpus if d["kind"] == "clean_si"]
    a = build_sets(si, n=20, min_chars=100)["sinhala"]
    b = build_sets(list(reversed(si)), n=20, min_chars=100)["sinhala"]
    assert a == b


def test_manifest_hash_check(sets, tmp_path):
    m = write_sets(sets, tmp_path, {"x": 1})
    assert m["sets"]["sinhala"]["n"] == 30
    loaded = load_sets(tmp_path)
    assert loaded["sinhala"] == sets["sinhala"]
    p = tmp_path / "sinhala.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + json.dumps({"id": "x", "text": "y"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        load_sets(tmp_path, ["sinhala"])
