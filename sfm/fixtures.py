"""Deterministic synthetic Sinhala corpus for CPU tests.

The fixture is *not* real language data: syllables are sampled from the Sinhala
inventory, plus a handful of real words and phrases. Its purpose is to exercise
every code path of the pipeline (Unicode normalisation, ZWJ conjuncts, code
switching, HTML, boilerplate, duplicates, near-duplicates, junk) with labelled
documents, so tests can assert exactly which documents each rule removes.

Each document is a dict: {"id", "source", "kind", "text"}.

CLI:
    python -m sfm.fixtures --out tests/data/fixture.jsonl --n-clean 60 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from sfm.sinhala import CONSONANTS, NFC_PAIRS, VIRAMA, ZWJ, ZWNJ

# Vowel signs that are common in running text, weighted later.
_COMMON_SIGNS = [
    "\u0dcf",
    "\u0dd2",
    "\u0dd3",
    "\u0dd4",
    "\u0dd6",
    "\u0dd9",
    "\u0dda",
    "\u0ddc",
    "\u0ddd",
    "\u0dd0",
    "\u0dd1",
    "\u0dd8",
]
_INDEP_VOWELS = ["\u0d85", "\u0d86", "\u0d87", "\u0d89", "\u0d8a", "\u0d8b", "\u0d91", "\u0d94"]
_YA = "\u0dba"
_RA = "\u0dbb"

# A few real words (NFC) so the fixture contains recognisable Sinhala.
REAL_WORDS = [
    "\u0db8\u0db8",  # මම  (I)
    "\u0d85\u0db4\u0dd2",  # අපි  (we)
    "\u0dc3\u0dd2\u0d82\u0dc4\u0dbd",  # සිංහල (Sinhala)
    "\u0db7\u0dcf\u0dc2\u0dcf\u0dc0",  # භාෂාව (language)
    "\u0dc1\u0dca\u200d\u0dbb\u0dd3",  # ශ්‍රී  (Sri, with ZWJ rakaransaya)
    "\u0dbd\u0d82\u0d9a\u0dcf\u0dc0",  # ලංකාව (Lanka)
    "\u0d9c\u0dd9\u0daf\u0dbb",  # ගෙදර (home)
    "\u0db4\u0dcf\u0dc3\u0dbd",  # පාසල (school)
    "\u0dc0\u0dd2\u0daf\u0dca\u200d\u0dba\u0dcf\u0dc0",  # විද්‍යාව (science, yansaya)
]

ENGLISH_WORDS = ["phone", "meeting", "office", "update", "online", "computer", "bus", "exam", "class", "results"]

ENGLISH_SENTENCES = [
    "The bus to the office was late again this morning, so the meeting started without us.",
    "Results for the exam will be published online next week, according to the school.",
    "Please update the computer before the class starts, otherwise the software will not run.",
    "The weather was pleasant and many families spent the afternoon near the lake.",
]

# Hand-written Romanized ("Singlish") lines: fixture only, never evaluation data.
ROMANIZED_LINES = [
    "mama heta enawa",
    "oya kohomada",
    "api gedara yanawa",
    "eka hari lassanai",
    "mata therenne naha",
    "ada wada godak thiyenawa",
]

BOILERPLATE = [
    "Copyright © 2024 All rights reserved.",
    "Share on Facebook | Share on Twitter",
    "\u0dc0\u0dd0\u0da9\u0dd2\u0daf\u0dd4\u0dbb \u0d9a\u0dd2\u0dba\u0dc0\u0db1\u0dca\u0db1",  # වැඩිදුර කියවන්න (read more)
]

KINDS = (
    "clean_si",
    "mixed",
    "romanized",
    "english",
    "html",
    "boilerplate",
    "dup_exact",
    "dup_near",
    "short",
    "symbols",
    "non_nfc",
    "stray_zw",
    "repeated_lines",
)


def syllable(rng: random.Random) -> str:
    c = rng.choice(_CONSONANT_LIST)
    r = rng.random()
    if r < 0.30:
        return c  # inherent vowel
    if r < 0.85:
        return c + rng.choice(_COMMON_SIGNS)
    if r < 0.92:
        return c + VIRAMA + ZWJ + _YA  # yansaya
    if r < 0.97:
        return c + VIRAMA + ZWJ + _RA  # rakaransaya
    return c + VIRAMA  # dead consonant


_CONSONANT_LIST = sorted(CONSONANTS)


def word(rng: random.Random) -> str:
    if rng.random() < 0.15:
        return rng.choice(REAL_WORDS)
    start = rng.choice(_INDEP_VOWELS) if rng.random() < 0.1 else ""
    return start + "".join(syllable(rng) for _ in range(rng.randint(1, 4)))


def sentence(rng: random.Random, english_rate: float = 0.0) -> str:
    words = []
    for _ in range(rng.randint(5, 14)):
        words.append(rng.choice(ENGLISH_WORDS) if rng.random() < english_rate else word(rng))
    return " ".join(words) + "."


def paragraph(rng: random.Random, n_sent: tuple[int, int] = (3, 7), english_rate: float = 0.0) -> str:
    return " ".join(sentence(rng, english_rate) for _ in range(rng.randint(*n_sent)))


def document(rng: random.Random, n_par: tuple[int, int] = (2, 4), english_rate: float = 0.0) -> str:
    return "\n".join(paragraph(rng, english_rate=english_rate) for _ in range(rng.randint(*n_par)))


def _denormalize(text: str) -> str:
    """Replace precomposed two-part vowel signs with their decomposed (non-NFC) form."""
    for composed, decomposed in NFC_PAIRS.items():
        text = text.replace(composed, decomposed)
    return text


def _insert_stray_zw(text: str, rng: random.Random) -> str:
    """Insert ZWJ/ZWNJ between ordinary letters (not after virama): noise to strip."""
    chars = list(text)
    out = []
    for i, ch in enumerate(chars):
        out.append(ch)
        if ch != VIRAMA and ch != " " and i % 9 == 4:
            out.append(rng.choice([ZWJ, ZWNJ]))
    return "".join(out)


def make_corpus(n_clean: int = 60, seed: int = 0) -> list[dict]:
    """Build a labelled fixture corpus. Same (n_clean, seed) -> identical output."""
    rng = random.Random(seed)
    docs: list[dict] = []

    def add(kind: str, text: str, source: str = "fixture") -> dict:
        d = {"id": f"{kind}-{len(docs):05d}", "source": source, "kind": kind, "text": text}
        docs.append(d)
        return d

    clean = [add("clean_si", document(rng), source=rng.choice(["web", "news", "wiki"])) for _ in range(n_clean)]
    n = max(1, n_clean // 10)

    for _ in range(n):
        add("mixed", document(rng, english_rate=0.3))
        add("romanized", " ".join(rng.choices(ROMANIZED_LINES, k=14)))
        add("english", " ".join(rng.sample(ENGLISH_SENTENCES, len(ENGLISH_SENTENCES))))
        add(
            "html",
            f"<div class='post'><p>{paragraph(rng, (5, 8))}</p><a href='https://example.lk/x?id=1'>link</a></div>",
        )
        add("boilerplate", paragraph(rng, (5, 8)) + "\n" + "\n".join(BOILERPLATE))
        add("short", word(rng))
        add(
            "symbols",
            " ".join(f"{word(rng)} ### $$$ {rng.randint(0, 999)} *** ~~~ ^^^ <<>> ||| {{}}" for _ in range(12)),
        )
        add("non_nfc", _denormalize(document(rng)))
        add("stray_zw", _insert_stray_zw(document(rng), rng))
        line = sentence(rng)
        add("repeated_lines", "\n".join([line] * 8 + [sentence(rng)]))

    for src in rng.sample(clean, n):
        add("dup_exact", src["text"], source=src["source"])
    for src in rng.sample(clean, n):
        words = src["text"].split(" ")
        i = rng.randrange(len(words))
        words[i] = word(rng)  # change one word -> Jaccard stays high
        add("dup_near", " ".join(words), source=src["source"])

    rng.shuffle(docs)
    return docs


def write_jsonl(path: str | Path, docs: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tiny_hf_tokenizer(texts: list[str], vocab_size: int = 400):
    """A small BPE `PreTrainedTokenizerFast` trained on `texts` (needs `tokenizers` + `transformers`).

    Special tokens: <pad>=0, <eos>=1, <bos>=2, <unk>=3 (the Gemma order). Built like Gemma 3's
    tokenizer (spaces become "\u2581", split after each space, no added prefix), so added tokens
    behave the same way. Stands in for a Hub tokenizer in Phase 4 tests and the smoke run.
    """
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.normalizer = normalizers.Replace(" ", "\u2581")
    tk.pre_tokenizer = pre_tokenizers.Split("\u2581", behavior="merged_with_previous")
    tk.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.Fuse()])
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"])
    tk.train_from_iterator(texts, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>"
    )


def instruction_rows(n_sinhala: int = 60, n_english: int = 12, seed: int = 0) -> list[dict]:
    """Aya-like prompt/answer rows (synthetic Sinhala, fixture English) for Phase 5 tests.

    Includes the cases the cleaner must handle: an exact duplicate pair, one prompt with many
    answers, an empty answer and rows from Aya's English test split.
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(n_sinhala):
        rows.append(
            {"prompt": sentence(rng) + "?", "answer": paragraph(rng, (1, 3)), "lang": "sinhala", "source": "aya-train"}
        )
    rows.append(dict(rows[0]))  # exact duplicate
    repeated = sentence(rng)
    rows += [{"prompt": repeated, "answer": sentence(rng), "lang": "sinhala", "source": "aya-train"} for _ in range(6)]
    rows.append({"prompt": sentence(rng), "answer": "  ", "lang": "sinhala", "source": "aya-train"})
    for i in range(n_english):
        s = ENGLISH_SENTENCES[i % len(ENGLISH_SENTENCES)]
        split = "aya-test" if i % 4 == 0 else "aya-train"
        rows.append({"prompt": f"Question {i}: {s}", "answer": f"Answer {i}. {s}", "lang": "english", "source": split})
    return rows


def tiny_chat_tokenizer(texts: list[str], vocab_size: int = 400):
    """tiny_hf_tokenizer plus Gemma's two chat-turn tokens as single special tokens."""
    tok = tiny_hf_tokenizer(texts, vocab_size)
    tok.add_special_tokens({"additional_special_tokens": ["<start_of_turn>", "<end_of_turn>"]})
    return tok


def tiny_gemma3(vocab_size: int, seed: int = 0, attn_implementation: str | None = None):
    """A randomly initialised 2-layer Gemma 3 text model (tied embeddings, like the real one)."""
    import torch
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(seed)
    cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=512,
        sliding_window=64,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        tie_word_embeddings=True,
    )
    if attn_implementation:
        cfg._attn_implementation = attn_implementation
    return Gemma3ForCausalLM(cfg).eval()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="tests/data/fixture.jsonl")
    p.add_argument("--n-clean", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    docs = make_corpus(a.n_clean, a.seed)
    path = write_jsonl(a.out, docs)
    print(f"wrote {len(docs)} docs to {path}")


if __name__ == "__main__":
    main()
