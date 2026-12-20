"""Sinhala script -> Latin transliteration ("Singlish"), clean or noisy.

Two modes:

* **Deterministic** (`romanize(text)`): one careful Singlish spelling per character, close to
  how people write when they try to be clear: long vowels doubled (ා -> "aa"), dental t/d
  written "th"/"d", retroflex t/d written "t"/"d", ව -> "w", inherent vowel -> "a".
* **Noisy** (`romanize(text, noise=NoiseConfig(...), seed=...)`): applies the shortcuts real
  Singlish writers use, each with its own probability: long-vowel shortening, aspirate
  simplification, t/th and d/dh confusion, w -> v, double-consonant collapse, final-a drop,
  anusvara as "ng", and (for *mixed* text) leaving some words in Sinhala script.

Text is processed word by word. A Sinhala word is parsed into syllable units
(consonant cluster + vowel), and noise rules act on those units rather than on the output
string, so every rule is precise (e.g. "shorten a long vowel" never touches a consonant).

Synthetic Singlish trains the model; it is never used as evaluation reference data.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from sfm.sinhala import ANUSVARA, VIRAMA, VISARGA, ZWJ, ZWNJ

# ---------------------------------------------------------------- character tables

INDEPENDENT_VOWEL = {
    "\u0d85": "a",  # අ
    "\u0d86": "aa",  # ආ
    "\u0d87": "ae",  # ඇ
    "\u0d88": "aae",  # ඈ
    "\u0d89": "i",  # ඉ
    "\u0d8a": "ii",  # ඊ
    "\u0d8b": "u",  # උ
    "\u0d8c": "uu",  # ඌ
    "\u0d8d": "ru",  # ඍ
    "\u0d8e": "ruu",  # ඎ
    "\u0d8f": "lu",  # ඏ
    "\u0d90": "luu",  # ඐ
    "\u0d91": "e",  # එ
    "\u0d92": "ee",  # ඒ
    "\u0d93": "ai",  # ඓ
    "\u0d94": "o",  # ඔ
    "\u0d95": "oo",  # ඕ
    "\u0d96": "au",  # ඖ
}

VOWEL_SIGN = {
    "\u0dcf": "aa",  # ා
    "\u0dd0": "ae",  # ැ
    "\u0dd1": "aae",  # ෑ
    "\u0dd2": "i",  # ි
    "\u0dd3": "ii",  # ී
    "\u0dd4": "u",  # ු
    "\u0dd6": "uu",  # ූ
    "\u0dd8": "ru",  # ෘ
    "\u0dd9": "e",  # ෙ
    "\u0dda": "ee",  # ේ
    "\u0ddb": "ai",  # ෛ
    "\u0ddc": "o",  # ො
    "\u0ddd": "oo",  # ෝ
    "\u0dde": "au",  # ෞ
    "\u0ddf": "lu",  # ෟ
    "\u0df2": "ruu",  # ෲ
    "\u0df3": "luu",  # ෳ
}

CONSONANT = {
    "\u0d9a": "k",  # ක
    "\u0d9b": "kh",  # ඛ
    "\u0d9c": "g",  # ග
    "\u0d9d": "gh",  # ඝ
    "\u0d9e": "ng",  # ඞ
    "\u0d9f": "ng",  # ඟ (prenasalised g)
    "\u0da0": "ch",  # ච
    "\u0da1": "chh",  # ඡ
    "\u0da2": "j",  # ජ
    "\u0da3": "jh",  # ඣ
    "\u0da4": "gn",  # ඤ
    "\u0da5": "gny",  # ඥ
    "\u0da6": "nj",  # ඦ (prenasalised j)
    "\u0da7": "t",  # ට (retroflex)
    "\u0da8": "th",  # ඨ
    "\u0da9": "d",  # ඩ (retroflex)
    "\u0daa": "dh",  # ඪ
    "\u0dab": "n",  # ණ
    "\u0dac": "nd",  # ඬ (prenasalised retroflex d)
    "\u0dad": "th",  # ත (dental)
    "\u0dae": "thh",  # ථ
    "\u0daf": "d",  # ද (dental)
    "\u0db0": "dh",  # ධ
    "\u0db1": "n",  # න
    "\u0db3": "nd",  # ඳ (prenasalised dental d)
    "\u0db4": "p",  # ප
    "\u0db5": "ph",  # ඵ
    "\u0db6": "b",  # බ
    "\u0db7": "bh",  # භ
    "\u0db8": "m",  # ම
    "\u0db9": "mb",  # ඹ (prenasalised b)
    "\u0dba": "y",  # ය
    "\u0dbb": "r",  # ර
    "\u0dbd": "l",  # ල
    "\u0dc0": "w",  # ව
    "\u0dc1": "sh",  # ශ
    "\u0dc2": "sh",  # ෂ
    "\u0dc3": "s",  # ස
    "\u0dc4": "h",  # හ
    "\u0dc5": "l",  # ළ
    "\u0dc6": "f",  # ෆ
}

SINHALA_DIGITS = {chr(0x0DE6 + i): str(i) for i in range(10)}
OTHER = {"\u0df4": ".", "\u0d81": "n"}  # kunddaliya, candrabindu

ASPIRATE_SIMPLE = {"kh": "k", "gh": "g", "chh": "ch", "jh": "j", "dh": "d", "thh": "th", "ph": "p", "bh": "b"}
LONG_SHORT = {"aa": "a", "ii": "i", "uu": "u", "ee": "e", "oo": "o", "aae": "ae", "ruu": "ru", "luu": "lu"}
DENTAL_T = "\u0dad"  # ත
RETRO_T = "\u0da7"  # ට


@dataclass(frozen=True)
class NoiseConfig:
    """Per-event probabilities. All zero = deterministic output."""

    shorten_long_vowel: float = 0.0  # "aa" -> "a", "ee" -> "e"
    ae_to_a: float = 0.0  # "ae" -> "a" (e.g. ඇත "aetha" -> "atha")
    simplify_aspirate: float = 0.0  # "bh" -> "b", "dh" -> "d"
    t_th_confusion: float = 0.0  # dental "th" <-> retroflex "t" written the other way
    w_to_v: float = 0.0  # ව "w" -> "v"
    collapse_double: float = 0.0  # geminate "pp" -> "p" (from virama + same consonant)
    drop_final_a: float = 0.0  # word-final inherent "a" dropped
    anusvara_ng: float = 0.0  # ං "n" -> "ng"
    keep_sinhala_word: float = 0.0  # leave the whole word in Sinhala script (mixed text)
    capitalize_sentence: float = 0.0  # capitalise the first letter after . ! ?

    def is_zero(self) -> bool:
        return all(v == 0.0 for v in vars(self).values())


# Defaults for synthetic training data. Chosen from general Singlish conventions, NOT tuned on any
# evaluation set (tuning against the real Romanized test set's character statistics is a separate,
# documented step: see docs/ARCHITECTURE.md).
NOISY = NoiseConfig(
    shorten_long_vowel=0.6,
    ae_to_a=0.3,
    simplify_aspirate=0.7,
    t_th_confusion=0.1,
    w_to_v=0.15,
    collapse_double=0.4,
    drop_final_a=0.05,
    anusvara_ng=0.3,
    capitalize_sentence=0.3,
)
MIXED = NoiseConfig(**{**vars(NOISY), "keep_sinhala_word": 0.35})


@dataclass
class Unit:
    """One orthographic syllable: consonant (Sinhala char or None) + vowel string."""

    cons: str | None  # Sinhala consonant character, None for an independent vowel
    vowel: str  # romanised vowel; "a" for the inherent vowel, "" after virama
    inherent: bool = False
    anusvara: bool = False
    visarga: bool = False


_SINHALA_RUN = re.compile(r"[\u0d80-\u0dff\u200c\u200d]+")


def parse_word(word: str) -> list[Unit]:
    """Split a run of Sinhala characters into syllable units."""
    units: list[Unit] = []
    for ch in word:
        if ch in (ZWJ, ZWNJ):
            continue
        if ch in CONSONANT:
            units.append(Unit(ch, "a", inherent=True))
        elif ch in INDEPENDENT_VOWEL:
            units.append(Unit(None, INDEPENDENT_VOWEL[ch]))
        elif ch in VOWEL_SIGN and units and units[-1].cons is not None:
            units[-1].vowel, units[-1].inherent = VOWEL_SIGN[ch], False
        elif ch == VIRAMA and units and units[-1].cons is not None:
            units[-1].vowel, units[-1].inherent = "", False
        elif ch == ANUSVARA and units:
            units[-1].anusvara = True
        elif ch == VISARGA and units:
            units[-1].visarga = True
        elif ch in SINHALA_DIGITS or ch in OTHER:
            units.append(Unit(None, SINHALA_DIGITS.get(ch) or OTHER[ch]))
        elif ch in VOWEL_SIGN:  # orphan vowel sign (broken text): keep its sound
            units.append(Unit(None, VOWEL_SIGN[ch]))
        # anything else in the block (unassigned code points) is dropped
    return units


def _render(units: list[Unit], noise: NoiseConfig, rng: random.Random | None) -> str:
    def p(rate: float) -> bool:
        return rng is not None and rate > 0 and rng.random() < rate

    out: list[str] = []
    n = len(units)
    for i, u in enumerate(units):
        cons = CONSONANT.get(u.cons, "") if u.cons else ""
        if cons:
            if cons in ASPIRATE_SIMPLE and p(noise.simplify_aspirate):
                cons = ASPIRATE_SIMPLE[cons]
            if u.cons == DENTAL_T and p(noise.t_th_confusion):
                cons = "t"
            elif u.cons == RETRO_T and p(noise.t_th_confusion):
                cons = "th"
            if cons == "w" and p(noise.w_to_v):
                cons = "v"
            # geminate: this unit is a dead consonant and the next starts with the same consonant
            if u.vowel == "" and i + 1 < n and units[i + 1].cons == u.cons and p(noise.collapse_double):
                cons = ""
        vowel = u.vowel
        if vowel in LONG_SHORT and p(noise.shorten_long_vowel):
            vowel = LONG_SHORT[vowel]
        if vowel in ("ae", "aae") and p(noise.ae_to_a):
            vowel = "a"
        if u.inherent and i == n - 1 and n > 1 and not u.anusvara and p(noise.drop_final_a):
            vowel = ""
        s = cons + vowel
        if u.anusvara:
            s += "ng" if p(noise.anusvara_ng) else "n"
        if u.visarga:
            s += "h"
        out.append(s)
    return "".join(out)


def romanize_word(word: str, noise: NoiseConfig | None = None, rng: random.Random | None = None) -> str:
    return _render(parse_word(word), noise or NoiseConfig(), rng)


_SENT_START = re.compile(r"(^|[.!?]\s+)([a-z])")


def romanize(text: str, noise: NoiseConfig | None = None, seed: int | None = None) -> str:
    """Transliterate every Sinhala run in `text`; Latin, digits and punctuation pass through.

    With `noise` (and a `seed` for reproducibility) the noisy Singlish rules are applied.
    """
    noise = noise or NoiseConfig()
    rng = None if noise.is_zero() else random.Random(seed)

    def repl(m: re.Match) -> str:
        word = m.group(0)
        if rng is not None and noise.keep_sinhala_word > 0 and rng.random() < noise.keep_sinhala_word:
            return word
        return _render(parse_word(word), noise, rng)

    out = _SINHALA_RUN.sub(repl, text)
    if rng is not None and noise.capitalize_sentence > 0:
        out = _SENT_START.sub(
            lambda m: m.group(1) + (m.group(2).upper() if rng.random() < noise.capitalize_sentence else m.group(2)),
            out,
        )
    return out


def make_romanized(text: str, seed: int) -> str:
    """Synthetic Romanized Sinhala (noisy Singlish), as used for training data."""
    return romanize(text, NOISY, seed)


def make_mixed(text: str, seed: int) -> str:
    """Synthetic mixed-script text: noisy Singlish with ~35% of words left in Sinhala script."""
    return romanize(text, MIXED, seed)
