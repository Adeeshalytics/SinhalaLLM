"""Sinhala Unicode constants and character-class helpers.

Reference: Unicode Sinhala block U+0D80..U+0DFF.

Shared by the fixture generator, the corpus pipeline (Phase 1) and the
romanizer (Phase 2), so every component agrees on what a "Sinhala letter" is.
"""

from __future__ import annotations

import unicodedata

BLOCK_START = 0x0D80
BLOCK_END = 0x0DFF

VIRAMA = "\u0dca"  # al-lakuna (hal kirima)
ZWJ = "\u200d"
ZWNJ = "\u200c"
ANUSVARA = "\u0d82"  # anusvaraya
VISARGA = "\u0d83"  # visargaya
KUNDDALIYA = "\u0df4"  # Sinhala punctuation mark


def _chars(*ranges: tuple[int, int]) -> frozenset[str]:
    out: set[str] = set()
    for lo, hi in ranges:
        out.update(chr(c) for c in range(lo, hi + 1))
    return frozenset(out)


# Independent vowels: අ .. ඖ
INDEPENDENT_VOWELS = _chars((0x0D85, 0x0D96))

# Consonants: ක .. ෆ (U+0DB2, U+0DBC, U+0DBE, U+0DBF are unassigned)
CONSONANTS = _chars((0x0D9A, 0x0DB1), (0x0DB3, 0x0DBB), (0x0DBD, 0x0DBD), (0x0DC0, 0x0DC6))

# Dependent vowel signs (pili). U+0DD5 and U+0DD7 are unassigned.
VOWEL_SIGNS = _chars((0x0DCF, 0x0DD4), (0x0DD6, 0x0DD6), (0x0DD8, 0x0DDF), (0x0DF2, 0x0DF3))

# Sinhala Lith digits
DIGITS = _chars((0x0DE6, 0x0DEF))

SIGNS = frozenset({ANUSVARA, VISARGA, VIRAMA, "\u0d81"})  # U+0D81 candrabindu

LETTERS = INDEPENDENT_VOWELS | CONSONANTS | VOWEL_SIGNS | SIGNS
"""Everything that forms Sinhala words (excludes digits and punctuation)."""

# Canonical decompositions that NFC must recompose (two-part vowel signs).
NFC_PAIRS = {
    "\u0dda": "\u0dd9\u0dca",  # ේ = ෙ + ්
    "\u0ddc": "\u0dd9\u0dcf",  # ො = ෙ + ා
    "\u0ddd": "\u0dd9\u0dcf\u0dca",  # ෝ = ෙ + ා + ්
    "\u0dde": "\u0dd9\u0ddf",  # ෞ = ෙ + ෟ
}


def is_sinhala_char(ch: str) -> bool:
    """True for any assigned or unassigned code point in the Sinhala block."""
    return BLOCK_START <= ord(ch) <= BLOCK_END


def is_sinhala_letter(ch: str) -> bool:
    return ch in LETTERS


def is_letter(ch: str) -> bool:
    """A letter in any script: Unicode L* categories plus Sinhala combining signs."""
    return ch in LETTERS or unicodedata.category(ch).startswith("L")


def sinhala_letter_ratio(text: str) -> float:
    """Share of letters that are Sinhala. Digits, spaces and punctuation are ignored.

    Returns 0.0 for text with no letters at all.
    """
    sin = other = 0
    for ch in text:
        if ch in LETTERS:
            sin += 1
        elif unicodedata.category(ch).startswith("L"):
            other += 1
    total = sin + other
    return sin / total if total else 0.0


def latin_letter_ratio(text: str) -> float:
    """Share of letters that are ASCII Latin (a-z, A-Z)."""
    latin = total = 0
    for ch in text:
        if is_letter(ch):
            total += 1
            if ch.isascii():
                latin += 1
    return latin / total if total else 0.0
