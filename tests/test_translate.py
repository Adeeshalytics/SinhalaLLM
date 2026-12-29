"""Phase 6: FLORES+ translation prompts, output cut and chrF++ with CIs."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("sacrebleu")

from sfm import fixtures  # noqa: E402
from sfm.eval import translate as tr  # noqa: E402


def test_pick_and_prompt(tmp_path):
    eng = {i: f"english sentence {i}" for i in range(50)}
    sin = {i: f"සිංහල වාක්‍යය {i}" for i in range(50)}
    sents = tr.pick_sentences(eng, sin, 10)
    assert len(sents) == 10 and sents == tr.pick_sentences(eng, sin, 10)
    shots = tr.pick_shots(eng, sin, 2)
    assert {x["id"] for x in shots}.isdisjoint(set()) and len(shots) == 2
    p = tr.few_shot_prompt(shots, "hello", "eng-sin")
    assert p.endswith("\n\nEnglish: hello\nSinhala:")
    assert p.startswith(f"English: {shots[0]['eng']}\nSinhala: {shots[0]['sin']}\n\n")
    assert tr.few_shot_prompt([], "ආයුබෝවන්", "sin-eng") == "Sinhala: ආයුබෝවන්\nEnglish:"
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"id": 3, "text": "t"}) + "\n", encoding="utf-8")
    assert tr.load_flores(f) == {3: "t"}


def test_first_line():
    assert tr.first_line(" a translation\nEnglish: next") == "a translation"
    assert tr.first_line("\n\n") == ""


def test_chrf_with_ci():
    refs = ["the cat sat on the mat", "a dog runs", "rain today"]
    same = tr.chrf_with_ci(refs, refs, n_boot=50)
    assert same["chrf++"] == 100.0 and same["ci"] == [100.0, 100.0]
    r = tr.chrf_with_ci(["the cat sat", "a dog", "sun today"], refs, n_boot=50)
    assert r["ci"][0] <= r["chrf++"] <= r["ci"][1] and r == tr.chrf_with_ci(
        ["the cat sat", "a dog", "sun today"], refs, n_boot=50
    )
    from sacrebleu.metrics import CHRF

    assert r["chrf++"] == round(CHRF(word_order=2).corpus_score(["the cat sat", "a dog", "sun today"], [refs]).score, 2)
    d = tr.paired_chrf_delta(["x", "y", "z"], refs, refs, n_boot=50)
    assert d["b"] == 100.0 and d["delta"] > 0 and d["ci"][0] > 0


@pytest.mark.torch
def test_translate_stops_at_newline():
    pytest.importorskip("transformers")

    class CharTok:
        def encode(self, s):
            return [3 + (ord(c) % 60) for c in s]

        def decode(self, ids):
            return "".join("\n" if i == 3 + (ord("\n") % 60) else chr(97 + i % 26) for i in ids)

    model = fixtures.tiny_gemma3(64)
    outs = tr.translate(model, CharTok(), ["English: hi\nSinhala:", "x"], prefix_id=2, max_new_tokens=8)
    assert len(outs) == 2 and all("\n" not in o and len(o) <= 8 for o in outs)
