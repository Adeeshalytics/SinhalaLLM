"""Document-level text cleaning and quality filters for the Sinhala corpus.

Order used by the pipeline (sfm.data_build):
    strip_markup -> normalize -> (corpus-wide boilerplate removal) -> quality_reason

Every function is pure and deterministic so it can run in worker processes and be unit-tested.
"""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from dataclasses import dataclass

from sfm.sinhala import CONSONANTS, LETTERS, VIRAMA, ZWJ, ZWNJ, latin_letter_ratio, sinhala_letter_ratio

# ---------------------------------------------------------------- markup / URLs

_SCRIPT_STYLE = re.compile(r"<(script|style|noscript)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_BLOCK_TAG = re.compile(r"</?(p|div|br|li|ul|ol|tr|td|h[1-6]|section|article|header|footer|table)\b[^>]*>", re.I)
_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(\s[^<>]*)?/?>")
_URL = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def strip_markup(text: str) -> str:
    """Remove HTML tags/comments/scripts, decode entities, drop URLs and e-mail addresses."""
    if "<" in text:
        text = _SCRIPT_STYLE.sub(" ", text)
        text = _COMMENT.sub(" ", text)
        text = _BLOCK_TAG.sub("\n", text)
        text = _TAG.sub(" ", text)
    if "&" in text:
        text = html.unescape(text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    return text


# ---------------------------------------------------------------- Unicode normalisation

# Invisible / control characters to delete outright (ZWJ/ZWNJ handled separately).
_DELETE = dict.fromkeys(
    [0x00AD, 0xFEFF, 0x200B, 0x200E, 0x200F, 0x2060, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E]
    + [c for c in range(0x00, 0x20) if c not in (0x09, 0x0A)]
    + list(range(0x7F, 0xA0)),
    None,
)
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def fix_joiners(text: str) -> str:
    """Keep ZWJ only where it forms a Sinhala conjunct; drop every other ZWJ/ZWNJ.

    Kept:  virama + ZWJ + consonant   (yansaya ද්‍ය, rakaransaya ශ්‍ර, repaya)
           consonant + ZWJ + virama   (touching letters, SLS 1134 sequence)
    Everything else (ZWJ between ordinary letters, at word edges, any ZWNJ) is noise.
    """
    if ZWJ not in text and ZWNJ not in text:
        return text
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch == ZWNJ:
            continue
        if ch == ZWJ:
            prev = out[-1] if out else ""
            nxt = text[i + 1] if i + 1 < n else ""
            if (prev == VIRAMA and nxt in CONSONANTS) or (prev in CONSONANTS and nxt == VIRAMA):
                out.append(ch)
            continue
        out.append(ch)
    return "".join(out)


def normalize(text: str) -> str:
    """NFC, remove invisible/control characters, fix joiners, tidy whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_DELETE)
    text = fix_joiners(text)
    lines = [_SPACES.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def clean(text: str) -> str:
    """Per-document cleaning (everything except corpus-wide boilerplate removal)."""
    return normalize(strip_markup(text))


# ---------------------------------------------------------------- boilerplate lines

_DIGITS = re.compile(r"\d+")


def line_key(line: str) -> int:
    """Stable 64-bit key for a line, insensitive to case, digits and spacing.

    "Copyright © 2023" and "Copyright © 2024" map to the same key, so dated footers count
    as one repeated line.
    """
    norm = _DIGITS.sub("0", " ".join(line.lower().split()))
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "little")


def doc_line_keys(text: str) -> set[int]:
    """Distinct line keys of a document (each line counted once per document)."""
    return {line_key(ln) for ln in text.split("\n") if ln.strip()}


def remove_lines(text: str, boilerplate: set[int] | frozenset[int]) -> tuple[str, int]:
    """Drop lines whose key is in `boilerplate`. Returns (text, number of lines removed)."""
    kept, removed = [], 0
    for ln in text.split("\n"):
        if ln.strip() and line_key(ln) in boilerplate:
            removed += 1
        else:
            kept.append(ln)
    return _MANY_NEWLINES.sub("\n\n", "\n".join(kept)).strip(), removed


# ---------------------------------------------------------------- quality filters


@dataclass(frozen=True)
class QualityConfig:
    min_chars: int = 200
    max_chars: int = 1_000_000
    min_words: int = 20
    min_sinhala_ratio: float = 0.5  # share of letters that are Sinhala; 0.5 keeps code-switched text
    max_symbol_ratio: float = 0.10  # share of chars that are neither letters, digits, spaces nor punctuation
    max_digit_ratio: float = 0.20
    max_dup_line_ratio: float = 0.30  # share of non-empty lines that repeat an earlier line
    max_replacement_chars: int = 0  # U+FFFD (broken encoding)
    max_blocklist_hits: int = 2


QUALITY_RULES = (
    "too_short",
    "too_long",
    "too_few_words",
    "broken_chars",
    "low_sinhala_ratio",
    "symbol_ratio",
    "digit_ratio",
    "repeated_lines",
    "blocklist",
)

_PUNCT_OK = frozenset(".,!?;:'\"()[]-–—…‘’“”/%&+=*#@_\u0df4|")


def char_stats(text: str) -> dict[str, float]:
    n = len(text) or 1
    letters = digits = spaces = punct = 0
    for ch in text:
        if ch in LETTERS or ch.isalpha():
            letters += 1
        elif ch.isdigit():
            digits += 1
        elif ch.isspace() or ch == ZWJ:
            spaces += 1
        elif ch in _PUNCT_OK:
            punct += 1
    other = n - letters - digits - spaces - punct
    return {"symbol_ratio": other / n, "digit_ratio": digits / n}


def dup_line_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return 0.0
    return 1.0 - len(set(lines)) / len(lines)


def load_blocklist(path) -> tuple[str, ...]:
    words = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.split("#", 1)[0].strip().lower()
            if ln:
                words.append(unicodedata.normalize("NFC", ln))
    return tuple(words)


_BLOCK_RE_CACHE: dict[tuple[str, ...], re.Pattern] = {}


def blocklist_hits(text: str, blocklist: tuple[str, ...]) -> int:
    """Whole-word, case-insensitive hits. Word edges are ASCII letters/digits, so "xxx" does not
    match the Roman numeral "xxxvii" and "porn" does not match "pornography"."""
    if not blocklist:
        return 0
    pat = _BLOCK_RE_CACHE.get(blocklist)
    if pat is None:
        alts = "|".join(re.escape(w) for w in sorted(blocklist, key=len, reverse=True))
        pat = _BLOCK_RE_CACHE[blocklist] = re.compile(rf"(?<![a-z0-9])(?:{alts})(?![a-z0-9])")
    return len(pat.findall(text.lower()))


def quality_reason(text: str, cfg: QualityConfig = QualityConfig(), blocklist: tuple[str, ...] = ()) -> str | None:
    """Return the name of the first failed rule (see QUALITY_RULES), or None if the document passes."""
    n = len(text)
    if n < cfg.min_chars:
        return "too_short"
    if n > cfg.max_chars:
        return "too_long"
    if len(text.split()) < cfg.min_words:
        return "too_few_words"
    if text.count("\ufffd") > cfg.max_replacement_chars:
        return "broken_chars"
    if sinhala_letter_ratio(text) < cfg.min_sinhala_ratio:
        return "low_sinhala_ratio"
    cs = char_stats(text)
    if cs["symbol_ratio"] > cfg.max_symbol_ratio:
        return "symbol_ratio"
    if cs["digit_ratio"] > cfg.max_digit_ratio:
        return "digit_ratio"
    if dup_line_ratio(text) > cfg.max_dup_line_ratio:
        return "repeated_lines"
    if blocklist_hits(text, blocklist) > cfg.max_blocklist_hits:
        return "blocklist"
    return None


def script_class(text: str) -> str:
    """Coarse script label used for statistics and for building eval sets.

    sinhala: >= 0.95 of letters Sinhala; mixed: 0.5-0.95; latin / other below that.
    """
    r = sinhala_letter_ratio(text)
    if r >= 0.95:
        return "sinhala"
    if r >= 0.5:
        return "mixed"
    return "latin" if latin_letter_ratio(text) >= 0.5 else "other"
