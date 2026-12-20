import random

import pytest

from sfm import romanize as R
from sfm.sinhala import CONSONANTS, INDEPENDENT_VOWELS, VOWEL_SIGNS


def test_every_letter_has_a_mapping():
    assert set(R.CONSONANT) == set(CONSONANTS)
    assert set(R.INDEPENDENT_VOWEL) == set(INDEPENDENT_VOWELS)
    assert set(R.VOWEL_SIGN) == set(VOWEL_SIGNS)


@pytest.mark.parametrize("cons", sorted(CONSONANTS))
def test_each_consonant_alone_and_with_each_sign(cons):
    base = R.CONSONANT[cons]
    assert R.romanize(cons) == base + "a"  # inherent vowel
    assert R.romanize(cons + "\u0dca") == base  # virama kills the vowel
    for sign, v in R.VOWEL_SIGN.items():
        out = R.romanize(cons + sign)
        assert out == base + v and out.isascii(), (cons, sign, out)


@pytest.mark.parametrize("vowel", sorted(INDEPENDENT_VOWELS))
def test_each_independent_vowel(vowel):
    out = R.romanize(vowel)
    assert out == R.INDEPENDENT_VOWEL[vowel] and out.isascii()


@pytest.mark.parametrize(
    "sinhala,latin",
    [
        ("මම", "mama"),
        ("අපි", "api"),
        ("ගෙදර", "gedara"),
        ("සිංහල", "sinhala"),
        ("ශ්‍රී ලංකාව", "shrii lankaawa"),  # rakaransaya with ZWJ, anusvara
        ("විද්‍යාව", "widyaawa"),  # yansaya
        ("ප්‍රශ්නය", "prashnaya"),
        ("කොහොමද?", "kohomada?"),
        ("අම්මා", "ammaa"),  # geminate kept in clean mode
        ("ඥානය", "gnyaanaya"),
        ("බත් කෑවද", "bath kaaewada"),
        ("නමඃ", "namah"),  # visarga
        ("මම office යනවා 2024", "mama office yanawaa 2024"),  # Latin and digits pass through
        ("෧෨෩", "123"),  # Sinhala Lith digits
    ],
)
def test_known_words(sinhala, latin):
    assert R.romanize(sinhala) == latin


def test_joiners_and_nfc_equivalence():
    # with or without ZWJ the conjunct reads the same in Latin
    assert R.romanize("ශ්‍රී") == R.romanize("ශ්රී") == "shrii"
    # orphan vowel sign does not crash
    assert R.romanize("\u0dcf") == "aa"


def test_zero_noise_equals_deterministic():
    text = "මම හෙට ගෙදර එනවා. අපි පාසල් යමු!"
    assert R.romanize(text, R.NoiseConfig(), seed=1) == R.romanize(text)


def test_noisy_is_seeded_and_varies():
    text = "අපි හෙට උදේ පාසල් යනවා. අම්මා බත් උයනවා. " * 5
    assert R.make_romanized(text, 7) == R.make_romanized(text, 7)
    assert R.make_romanized(text, 7) != R.make_romanized(text, 8)
    assert R.make_romanized(text, 7).isascii()


def test_each_noise_rule_at_full_rate():
    def full(**kw):
        return R.NoiseConfig(**kw)

    assert R.romanize("පාසල", full(shorten_long_vowel=1.0), 0) == "pasala"
    assert R.romanize("ඇත", full(ae_to_a=1.0), 0) == "atha"
    assert R.romanize("ධර්මය", full(simplify_aspirate=1.0), 0) == "darmaya"
    assert R.romanize("තට", full(t_th_confusion=1.0), 0) == "tatha"  # dental -> t, retroflex -> th
    assert R.romanize("වැව", full(w_to_v=1.0), 0) == "vaeva"
    assert R.romanize("අම්මා", full(collapse_double=1.0), 0) == "amaa"
    assert R.romanize("ගෙදර", full(drop_final_a=1.0), 0) == "gedar"
    assert R.romanize("මම", full(drop_final_a=1.0), 0) == "mam"
    assert R.romanize("ලංකා", full(anusvara_ng=1.0), 0) == "langkaa"
    assert R.romanize("ක", full(drop_final_a=1.0), 0) == "ka"  # single-syllable word keeps its vowel
    assert R.romanize("මම යනවා. අපි එමු", full(capitalize_sentence=1.0), 0) == "Mama yanawaa. Api emu"


def test_mixed_keeps_some_sinhala_words():
    text = " ".join(["සිංහල", "භාෂාව", "ලස්සනයි", "අපි", "කතා", "කරමු"] * 20)
    out = R.make_mixed(text, 3)
    words = out.split()
    kept = sum(any("\u0d80" <= c <= "\u0dff" for c in w) for w in words)
    assert 0.15 < kept / len(words) < 0.6
    assert R.romanize(text, R.NoiseConfig(keep_sinhala_word=1.0), 0) == text


def test_real_text_from_fixture_is_ascii_except_mixed(corpus):
    rng = random.Random(0)
    for d in rng.sample([d for d in corpus if d["kind"] == "clean_si"], 10):
        assert R.romanize(d["text"]).isascii()
        assert R.make_romanized(d["text"], 1).isascii()
