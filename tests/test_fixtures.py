import collections
import unicodedata

from sfm import fixtures
from sfm.sinhala import VIRAMA, ZWJ, ZWNJ, sinhala_letter_ratio


def test_deterministic():
    assert fixtures.make_corpus(20, seed=3) == fixtures.make_corpus(20, seed=3)
    assert fixtures.make_corpus(20, seed=3) != fixtures.make_corpus(20, seed=4)


def test_all_kinds_present_and_ids_unique(corpus):
    kinds = collections.Counter(d["kind"] for d in corpus)
    assert set(kinds) == set(fixtures.KINDS)
    assert kinds["clean_si"] == 60
    assert len({d["id"] for d in corpus}) == len(corpus)


def test_clean_docs_are_nfc_sinhala_with_conjuncts(corpus):
    clean = [d for d in corpus if d["kind"] == "clean_si"]
    for d in clean:
        assert unicodedata.normalize("NFC", d["text"]) == d["text"]
        assert sinhala_letter_ratio(d["text"]) > 0.99
        # every ZWJ in clean text follows a virama (a real conjunct)
        t = d["text"]
        for i, ch in enumerate(t):
            if ch == ZWJ:
                assert i > 0 and t[i - 1] == VIRAMA
    assert any(VIRAMA + ZWJ in d["text"] for d in clean)


def test_defect_docs_have_their_defect(corpus):
    by = collections.defaultdict(list)
    for d in corpus:
        by[d["kind"]].append(d)
    assert all(unicodedata.normalize("NFC", d["text"]) != d["text"] for d in by["non_nfc"])
    for d in by["stray_zw"]:
        t = d["text"]
        assert any(ch in (ZWJ, ZWNJ) and (i == 0 or t[i - 1] != VIRAMA) for i, ch in enumerate(t))
    assert all("<" in d["text"] and "http" in d["text"] for d in by["html"])
    assert all(sinhala_letter_ratio(d["text"]) == 0.0 for d in by["romanized"] + by["english"])
    assert all(0.4 < sinhala_letter_ratio(d["text"]) < 0.99 for d in by["mixed"])
    texts = {d["text"] for d in by["clean_si"]}
    assert all(d["text"] in texts for d in by["dup_exact"])
    assert all(d["text"] not in texts for d in by["dup_near"])


def test_jsonl_roundtrip(corpus_path, corpus):
    assert fixtures.read_jsonl(corpus_path) == corpus
    raw = corpus_path.read_bytes()
    assert b"\r\n" not in raw  # LF only, also on Windows
    assert "සිංහල".encode() in raw or "\\u" not in raw.decode()  # stored as UTF-8, not escaped


def test_cli(tmp_path):
    out = tmp_path / "f.jsonl"
    fixtures.main(["--out", str(out), "--n-clean", "10", "--seed", "1"])
    assert len(fixtures.read_jsonl(out)) == len(fixtures.make_corpus(10, seed=1))
