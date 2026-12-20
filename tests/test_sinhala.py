import unicodedata

from sfm import sinhala as si


def test_block_counts():
    # Unicode Sinhala: 18 independent vowels, 41 consonants, 17 dependent vowel signs (incl. U+0DF2/3)
    assert len(si.INDEPENDENT_VOWELS) == 18
    assert len(si.CONSONANTS) == 41
    assert len(si.VOWEL_SIGNS) == 17
    for ch in si.LETTERS:
        assert unicodedata.name(ch).startswith("SINHALA"), hex(ord(ch))


def test_unassigned_code_points_excluded():
    for cp in (0x0DB2, 0x0DBC, 0x0DBE, 0x0DBF, 0x0DD5, 0x0DD7):
        assert chr(cp) not in si.LETTERS


def test_nfc_pairs_are_canonical():
    for composed, decomposed in si.NFC_PAIRS.items():
        assert unicodedata.normalize("NFC", decomposed) == composed
        assert unicodedata.normalize("NFD", composed) == decomposed


def test_letter_ratio():
    assert si.sinhala_letter_ratio("සිංහල භාෂාව") == 1.0
    assert si.sinhala_letter_ratio("hello world") == 0.0
    assert si.sinhala_letter_ratio("123 !!!") == 0.0
    mixed = si.sinhala_letter_ratio("මම office යනවා")
    assert 0.3 < mixed < 0.8
    # combining signs count as Sinhala letters even though str.isalpha() is False for them
    assert not "\u0dcf".isalpha()
    assert si.sinhala_letter_ratio("කා") == 1.0


def test_latin_ratio():
    assert si.latin_letter_ratio("mama heta enawa") == 1.0
    assert si.latin_letter_ratio("මම") == 0.0
