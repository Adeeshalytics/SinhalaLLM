"""Frozen held-out evaluation sets, shared by tokenizer and BPB evaluation.

Sets (one JSONL each, {"id", "text"}):
  sinhala             paragraphs from the corpus TEST split, >= 95% Sinhala letters, 200-1500 chars
  romanized_synth     the same paragraphs, noisy Singlish (sfm.romanize.NOISY, eval-only seeds)
  mixed_synth         the same paragraphs, noisy Singlish with ~35% of words left in Sinhala script
  english             paragraphs from English Wikipedia (not a CPT training source)
  romanized_belebele  Belebele `sin_Latn` passages (human Romanized Sinhala), if the file is given
  romanized_real      hand-collected real Romanized Sinhala, if data/romanized_real_test.txt exists

The synthetic sets reuse the Sinhala paragraphs, so script effects are measured on identical
content. Their seeds are derived from "eval:<id>", a namespace never used for training data.
A manifest records counts, sources and a SHA-256 per file, so later phases can check they score
exactly the same text.

    python -m sfm.eval.sets --corpus-test "corpus/data/test/*.parquet" --english en.parquet \
        --belebele-latn sin_Latn.jsonl --out work/evalsets
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from sfm.romanize import make_mixed, make_romanized
from sfm.sinhala import sinhala_letter_ratio
from sfm.text import normalize

SETS = ("sinhala", "romanized_synth", "mixed_synth", "english", "romanized_belebele", "romanized_real")
CORE_SETS = ("sinhala", "romanized_synth", "mixed_synth", "english")


def _key(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def eval_seed(par_id: str) -> int:
    return _key(f"eval:{par_id}") % 2**31


def paragraphs(docs: Iterable[tuple[str, str]], min_chars: int, max_chars: int) -> Iterator[tuple[str, str]]:
    for doc_id, text in docs:
        for i, par in enumerate(text.split("\n")):
            par = par.strip()
            if min_chars <= len(par) <= max_chars:
                yield f"{doc_id}#p{i}", par


def pick(items: Iterable[tuple[str, str]], n: int) -> list[tuple[str, str]]:
    """Deterministic sample: the n items with the smallest id hash (independent of input order)."""
    return sorted(items, key=lambda x: _key(x[0]))[:n]


def build_sets(
    sinhala_docs: Iterable[tuple[str, str]],
    english_docs: Iterable[tuple[str, str]] = (),
    belebele_latn: Iterable[str] = (),
    romanized_real: Iterable[str] = (),
    n: int = 1000,
    min_chars: int = 200,
    max_chars: int = 1500,
) -> dict[str, list[dict]]:
    si = pick(
        ((i, p) for i, p in paragraphs(sinhala_docs, min_chars, max_chars) if sinhala_letter_ratio(p) >= 0.95),
        n,
    )
    sets: dict[str, list[dict]] = {
        "sinhala": [{"id": i, "text": p} for i, p in si],
        "romanized_synth": [{"id": i, "text": make_romanized(p, eval_seed(i))} for i, p in si],
        "mixed_synth": [{"id": i, "text": make_mixed(p, eval_seed(i))} for i, p in si],
    }
    en = pick(((i, normalize(p)) for i, p in paragraphs(english_docs, min_chars, max_chars)), n)
    if en:
        sets["english"] = [{"id": i, "text": p} for i, p in en]
    bl = list(dict.fromkeys(normalize(t) for t in belebele_latn if t.strip()))  # unique, order kept
    if bl:
        sets["romanized_belebele"] = [{"id": f"belebele_latn/{k}", "text": t} for k, t in enumerate(bl)]
    rr = [normalize(t) for t in romanized_real if t.strip()]
    if rr:
        sets["romanized_real"] = [{"id": f"romanized_real/{k}", "text": t} for k, t in enumerate(rr)]
    return sets


def write_sets(sets: dict[str, list[dict]], out_dir: str | Path, sources: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"sources": sources or {}, "sets": {}}
    for name, rows in sets.items():
        path = out / f"{name}.jsonl"
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        path.write_bytes(data)
        manifest["sets"][name] = {
            "n": len(rows),
            "chars": sum(len(r["text"]) for r in rows),
            "bytes": sum(len(r["text"].encode("utf-8")) for r in rows),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def load_sets(dir_: str | Path, names: Iterable[str] | None = None, verify: bool = True) -> dict[str, list[dict]]:
    """Load sets; with verify=True each file must match the SHA-256 in manifest.json."""
    d = Path(dir_)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for name in names or manifest["sets"]:
        if name not in manifest["sets"]:
            continue
        data = (d / f"{name}.jsonl").read_bytes()
        if verify and hashlib.sha256(data).hexdigest() != manifest["sets"][name]["sha256"]:
            raise ValueError(f"eval set {name} does not match its manifest hash")
        out[name] = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    return out


def _read_belebele_latn(path: str) -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["flores_passage"]


def main(argv: list[str] | None = None) -> dict:
    from sfm.tokenizer import iter_parquet_texts

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-test", required=True, help="glob of the corpus TEST split parquet files")
    p.add_argument("--english", default=None, help="English Wikipedia parquet: local glob or hf:// URL")
    p.add_argument("--english-max-docs", type=int, default=3000)
    p.add_argument("--belebele-latn", default=None, help="path to Belebele data/sin_Latn.jsonl")
    p.add_argument("--romanized-real", default="data/romanized_real_test.txt")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    real = []
    if a.romanized_real and Path(a.romanized_real).exists():
        real = Path(a.romanized_real).read_text(encoding="utf-8").splitlines()
    sets = build_sets(
        iter_parquet_texts(a.corpus_test),
        iter_parquet_texts(a.english, max_docs=a.english_max_docs) if a.english else (),
        _read_belebele_latn(a.belebele_latn) if a.belebele_latn else (),
        real,
        n=a.n,
    )
    sources = {
        "corpus_test": a.corpus_test,
        "english": a.english,
        "belebele_latn": a.belebele_latn,
        "romanized_real": a.romanized_real if real else None,
    }
    manifest = write_sets(sets, a.out, sources)
    print(json.dumps({k: v["n"] for k, v in manifest["sets"].items()}))
    return manifest


if __name__ == "__main__":
    main()
