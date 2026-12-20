import unicodedata

import pytest

from sfm import text as T
from sfm.sinhala import VIRAMA, ZWJ, ZWNJ

SRI = "\u0dc1\u0dca\u200d\u0dbb\u0dd3"  # ශ්‍රී (rakaransaya)
VIDYA = "\u0dc0\u0dd2\u0daf\u0dca\u200d\u0dba\u0dcf"  # විද්‍යා (yansaya)


def test_strip_markup():
    raw = "<html><script>var x=1;</script><p>සිංහල &amp; text</p><!-- c --><a href='x'>link</a> https://a.lk/b?c=1 me@x.com www.site.lk"
    out = T.strip_markup(raw)
    for bad in ("<", "var x", "https", "me@x.com", "www.", "&amp;"):
        assert bad not in out
    assert "සිංහල & text" in out and "link" in out


def test_strip_markup_leaves_plain_comparisons():
    assert "a < b" in T.strip_markup("a < b and 3 > 2")


def test_normalize_nfc_and_whitespace():
    decomposed = "\u0d9a\u0dd9\u0dcf"  # ක + ෙ + ා  -> කො
    out = T.normalize(f"  {decomposed}\u00a0\u00a0word\r\n\n\n\nnext\ufeff\x07 ")
    assert out == "\u0d9a\u0ddc word\n\nnext"
    assert unicodedata.is_normalized("NFC", out)


@pytest.mark.parametrize(
    "inp,expected",
    [
        (SRI, SRI),  # conjunct ZWJ kept
        (VIDYA, VIDYA),
        ("\u0d9a" + ZWJ + VIRAMA + "\u0dba", "\u0d9a" + ZWJ + VIRAMA + "\u0dba"),  # touching letters kept
        ("\u0d9a" + ZWJ + "\u0dcf", "\u0d9a\u0dcf"),  # ZWJ before vowel sign: stray
        ("\u0d9a" + VIRAMA + ZWJ + " ", "\u0d9a" + VIRAMA + " "),  # ZWJ after virama but no consonant: stray
        ("ab" + ZWJ + "cd", "abcd"),
        ("\u0d9a" + VIRAMA + ZWNJ + "\u0dba", "\u0d9a" + VIRAMA + "\u0dba"),  # ZWNJ always dropped
        (ZWJ + SRI, SRI),
    ],
)
def test_fix_joiners(inp, expected):
    assert T.fix_joiners(inp) == expected


def test_line_key_ignores_case_digits_spacing():
    assert T.line_key("Copyright © 2023  All Rights") == T.line_key("copyright © 2024 all rights")
    assert T.line_key("abc") != T.line_key("abd")


def test_remove_lines():
    bp = {T.line_key("Share on Facebook")}
    out, n = T.remove_lines("body one\nShare on Facebook\n\n\n\nbody two", bp)
    assert out == "body one\n\nbody two" and n == 1


SIN_SENT = "මම හෙට පාසල් යනවා සහ අපි ගෙදර එනවා. " * 3


@pytest.mark.parametrize(
    "text,rule",
    [
        ("කෙටි", "too_short"),
        ("ක" * 300, "too_few_words"),
        (SIN_SENT * 2 + "\ufffd", "broken_chars"),
        ("This is an English paragraph about the weather and buses. " * 5, "low_sinhala_ratio"),
        (SIN_SENT * 2 + "$$$ ~~~ ^^^ {} <> $$$ ~~~ ^^^ {} <> $$$ ~~~ ^^^ {} <> $$$ ~~~ ^^^" * 2, "symbol_ratio"),
        (SIN_SENT + " 1234567890 " * 12, "digit_ratio"),
        ("\n".join([SIN_SENT] * 5 + ["වෙනත් පේළියක් මෙහි ඇත"]), "repeated_lines"),
        (SIN_SENT * 2 + " casino casino casino", "blocklist"),
    ],
)
def test_quality_rules(text, rule):
    assert T.quality_reason(text, blocklist=("casino",)) == rule


def test_quality_passes_clean_and_code_switched():
    assert T.quality_reason(SIN_SENT * 3) is None
    code_switched = "මම අද office එකට යනවා, meeting එක ඉවර වුණාම call කරන්නම්. " * 6
    assert T.quality_reason(code_switched) is None
    assert T.script_class(code_switched) == "mixed"
    assert T.script_class(SIN_SENT) == "sinhala"
    assert T.script_class("mama heta enawa") == "latin"


def test_quality_rules_listed():
    assert set(T.QUALITY_RULES) >= {"too_short", "low_sinhala_ratio", "repeated_lines", "blocklist"}


def test_blocklist_file(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("# comment\nCasino\n\nsex video  # inline\n", encoding="utf-8")
    assert T.load_blocklist(p) == ("casino", "sex video")


def test_blocklist_whole_words_only():
    bl = ("xxx", "porn", "casino")
    assert T.blocklist_hits("chapter xxxvii and pornography and casinos", bl) == 0
    assert T.blocklist_hits("XXX videos, porn, Casino bonus, casino.", bl) == 4
    assert T.blocklist_hits("කැසිනෝ casino ක්‍රීඩා", bl) == 1
