import json

from sfm.decontam import Decontaminator, read_benchmark_file, strings_in

PASSAGE = "ශ්‍රී ලංකාවේ ජාතික ක්‍රීඩාව වොලිබෝල් වන අතර ක්‍රිකට් ද ඉතා ජනප්‍රිය ක්‍රීඩාවකි. බොහෝ දෙනා එය නරඹති."


def test_strings_in_nested():
    obj = {"a": "x" * 60, "b": [{"c": "short"}, "y" * 50], "d": 3}
    assert list(strings_in(obj, 50)) == ["x" * 60, "y" * 50]


def test_read_benchmark_files(tmp_path):
    jl = tmp_path / "b.jsonl"
    jl.write_text(json.dumps({"flores_passage": PASSAGE, "q": "short"}, ensure_ascii=False) + "\n", encoding="utf-8")
    js = tmp_path / "m.json"
    js.write_text(
        json.dumps([{"question": PASSAGE + " ?", "options": ["a", "b"]}], ensure_ascii=False), encoding="utf-8"
    )
    assert list(read_benchmark_file(jl)) == [PASSAGE]
    assert list(read_benchmark_file(js)) == [PASSAGE + " ?"]


def test_detects_copied_passage_inside_longer_doc(tmp_path):
    dc = Decontaminator([PASSAGE])
    assert len(dc) > 0
    doc = "වෙනත් පුවතක් මෙහි ඇත. " * 5 + PASSAGE.replace(" ", "  ") + " අවසානය."
    assert dc.matches(doc) > 0
    assert dc.matches("වෙනත් පුවතක් මෙහි ඇත. " * 10) == 0
    p = tmp_path / "t.npy"
    dc.save(p)
    assert Decontaminator.load(p).matches(doc) == dc.matches(doc)


def test_empty_benchmark_is_noop():
    assert Decontaminator([]).matches(PASSAGE) == 0
