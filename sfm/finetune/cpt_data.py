"""Training mix for continued pretraining (Phase 4).

Streams (shares are of TOKENS, counted with the base model's tokenizer):
  sinhala    corpus train-split documents as they are
  romanized  noisy Singlish made from other train documents (sfm.romanize.make_romanized)
  mixed      Singlish with ~35% of words left in Sinhala script (sfm.romanize.make_mixed)
  english    FineWeb-Edu documents (anti-forgetting)
The Romanized share is split equally between `romanized` and `mixed`; `sinhala` gets what the
Romanized and English shares leave. Synthetic text is made on the fly from Sinhala documents with
seeds from "train:<doc id>", never the "eval:" namespace of sfm.eval.sets. Each corpus document
feeds at most one stream, chosen as the stream furthest behind its target. With `keep_prob` < 1
the whole corpus is read, documents whose id hash is below `keep_prob` are kept, and the kept
documents are used in order of that hash until the targets are met. The documents used are then
those with the lowest hashes: a uniform sample of the corpus, whatever order its files are in
(the corpus files are grouped by source). With `keep_prob` = 1 documents are used in file order
(the stability-check mix uses the first documents). Every document is checked against the
eval-set texts (50-character n-grams, sfm.decontam) and dropped on a match.

Packing: each document becomes [bos] + tokens + [eos]; each stream is concatenated and cut into
blocks of `block_size` tokens (the last partial block is dropped); the blocks of all streams are
shuffled together with a fixed seed. Documents can share a block, as is usual for pretraining.

Outputs in the output folder: blocks.npy (uint32 [n_blocks, block_size]), block_source.npy (uint8
stream index per block), meta.json (targets, counts, removed documents).
"""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sfm.romanize import make_mixed, make_romanized

STREAMS = ("sinhala", "romanized", "mixed", "english")
SAMPLING = "hash-order-v2"  # part of the cache id: v1 used kept documents in file order


@dataclass
class MixConfig:
    total_tokens: int = 100_000_000
    romanized_share: float = 0.15  # romanized + mixed together
    english_share: float = 0.10
    block_size: int = 1024
    seed: int = 1234

    def targets(self) -> dict[str, int]:
        if not (0 <= self.romanized_share <= 1 and 0 <= self.english_share <= 1):
            raise ValueError("shares must be in [0, 1]")
        si = 1.0 - self.romanized_share - self.english_share
        if si < 0:
            raise ValueError("romanized_share + english_share > 1")
        t = self.total_tokens
        return {
            "sinhala": round(t * si),
            "romanized": round(t * self.romanized_share / 2),
            "mixed": round(t * self.romanized_share / 2),
            "english": round(t * self.english_share),
        }

    def mix_id(self, tokenizer_name: str) -> str:
        """Short id of this mix + tokenizer, used as the cache folder name on the Hub."""
        key = json.dumps({**asdict(self), "tokenizer": tokenizer_name, "sampling": SAMPLING}, sort_keys=True)
        return hashlib.sha1(key.encode()).hexdigest()[:10]


def _unit(s: str) -> float:
    """Deterministic number in [0, 1) from a string."""
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") / 2**64


def train_seed(doc_id: str) -> int:
    return int(_unit(f"train:{doc_id}") * 2**31)


def keep_probability(needed_tokens: int, corpus_bytes: int, bytes_per_token: float, safety: float = 1.5) -> float:
    """Share of corpus documents to keep so that `needed_tokens` are reached with a safety margin."""
    if corpus_bytes <= 0:
        return 1.0
    return min(1.0, safety * needed_tokens * bytes_per_token / corpus_bytes)


def _pick_stream(got: dict[str, int], targets: dict[str, int]) -> str | None:
    """The Sinhala-derived stream furthest behind its target (relative), or None when all are full."""
    best, best_def = None, 0.0
    for s in ("sinhala", "romanized", "mixed"):
        if targets[s] <= 0 or got[s] >= targets[s]:
            continue
        deficit = (targets[s] - got[s]) / targets[s]
        if deficit > best_def:
            best, best_def = s, deficit
    return best


def build_mix(
    sinhala_docs: Iterable[tuple[str, str]],
    english_docs: Iterable[tuple[str, str]],
    encode: Callable[[str], list[int]],
    bos_id: int | None,
    eos_id: int,
    cfg: MixConfig,
    out_dir: str | Path,
    keep_prob: float = 1.0,
    decontam=None,
    log_every: int = 20000,
) -> dict:
    """Build, pack and write the mix. `encode` maps text to token ids without special tokens."""
    targets = cfg.targets()
    got = dict.fromkeys(STREAMS, 0)
    docs = dict.fromkeys(STREAMS, 0)
    nbytes = dict.fromkeys(STREAMS, 0)
    toks = {s: array("I") for s in STREAMS}
    removed = {"decontam": 0, "empty": 0}
    seen = 0

    def add(stream: str, text: str) -> None:
        if decontam is not None and decontam.matches(text):
            removed["decontam"] += 1
            return
        ids = encode(text)
        if not ids:
            removed["empty"] += 1
            return
        seq = ([bos_id] if bos_id is not None else []) + list(ids) + [eos_id]
        toks[stream].extend(seq)
        got[stream] += len(seq)
        docs[stream] += 1
        nbytes[stream] += len(text.encode("utf-8"))

    kept = None
    if keep_prob < 1.0:
        kept = []
        for doc_id, text in sinhala_docs:
            seen += 1
            if log_every and seen % log_every == 0:
                print(f"[cpt-data] {seen:,} corpus docs read, {len(kept):,} kept")
            u = _unit(f"keep:{doc_id}")
            if u < keep_prob:
                kept.append((u, doc_id, text))
        kept.sort(key=lambda r: r[0])
        candidates: Iterable[tuple[str, str]] = ((d, t) for _, d, t in kept)
        print(f"[cpt-data] {seen:,} corpus docs read, {len(kept):,} kept; filling streams in hash order")
    else:
        candidates = sinhala_docs
    used = 0
    for doc_id, text in candidates:
        if kept is None:
            seen += 1
        stream = _pick_stream(got, targets)
        if stream is None:
            break
        used += 1
        if log_every and used % log_every == 0:
            print(f"[cpt-data] {used:,} docs used; tokens {json.dumps(got)}")
        if stream == "romanized":
            text = make_romanized(text, train_seed(doc_id))
        elif stream == "mixed":
            text = make_mixed(text, train_seed(doc_id))
        add(stream, text)
    if targets["english"] > 0:
        for _, text in english_docs:
            if got["english"] >= targets["english"]:
                break
            add("english", text)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bs = cfg.block_size
    parts, sources = [], []
    for k, s in enumerate(STREAMS):
        n = len(toks[s]) // bs
        if n:
            parts.append(np.frombuffer(toks[s], dtype=np.uint32)[: n * bs].reshape(n, bs))
            sources.append(np.full(n, k, dtype=np.uint8))
    blocks = np.concatenate(parts) if parts else np.zeros((0, bs), dtype=np.uint32)
    source = np.concatenate(sources) if sources else np.zeros(0, dtype=np.uint8)
    order = np.random.default_rng(cfg.seed).permutation(len(blocks))
    np.save(out / "blocks.npy", blocks[order])
    np.save(out / "block_source.npy", source[order])
    total = sum(got.values())
    meta = {
        "config": asdict(cfg),
        "targets": targets,
        "tokens": got,
        "share": {s: round(got[s] / total, 4) if total else 0.0 for s in STREAMS},
        "short": {s: targets[s] - got[s] for s in STREAMS if got[s] < targets[s]},
        "docs": docs,
        "bytes": nbytes,
        "corpus_docs_read": seen,
        "keep_prob": keep_prob,
        "docs_kept": None if kept is None else len(kept),
        "docs_used": used,
        "sampling": SAMPLING,
        "removed": removed,
        "blocks": int(len(blocks)),
        "blocks_by_stream": {s: int((source == k).sum()) for k, s in enumerate(STREAMS)},
        "block_size": bs,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def validation_sets(
    sinhala_docs: Iterable[tuple[str, str]], english_docs: Iterable[tuple[str, str]], n: int = 100
) -> dict[str, list[dict]]:
    """Small per-script sets from the corpus VALIDATION split, for BPB during training.

    Same construction as the frozen test sets (sfm.eval.sets) but from other documents and with
    seeds from "val:<id>". The test sets are only scored after training.
    """
    from sfm.eval.sets import paragraphs, pick
    from sfm.sinhala import sinhala_letter_ratio

    si = pick(((i, p) for i, p in paragraphs(sinhala_docs, 200, 1500) if sinhala_letter_ratio(p) >= 0.95), n)
    en = pick(paragraphs(english_docs, 200, 1500), n)

    def seed(i: str) -> int:
        return int(_unit(f"val:{i}") * 2**31)

    sets = {
        "sinhala": [{"id": i, "text": p} for i, p in si],
        "romanized_synth": [{"id": i, "text": make_romanized(p, seed(i))} for i, p in si],
        "mixed_synth": [{"id": i, "text": make_mixed(p, seed(i))} for i, p in si],
    }
    if en:
        sets["english"] = [{"id": i, "text": p} for i, p in en]
    return sets


def load_blocks(out_dir: str | Path) -> np.ndarray:
    return np.load(Path(out_dir) / "blocks.npy", mmap_mode="r")


def steps_for(tokens: int, batch_size: int, grad_accum: int, block_size: int) -> int:
    return max(1, math.ceil(tokens / (batch_size * grad_accum * block_size)))


def take(it: Iterable, n: int) -> Iterator:
    for i, x in enumerate(it):
        if i >= n:
            return
        yield x
