"""Token data for SinhalaGPT: tokenize the corpus once into flat uint16 files, then sample windows.

Layout: `<out>/<split>.bin` is every document's token ids concatenated, each followed by EOS
(uint16, because the vocabulary is < 65,536), plus `meta.json` with token and byte counts.

Batches are random windows of ctx_len + 1 tokens. The window starts for step `s` come from
`numpy.random.default_rng((seed, s))`, so batch `s` is the same whether training ran straight
through or was resumed from a checkpoint: no data-loader state has to be saved.

    python -m sfm.gpt.data --corpus "work/corpus/data/{split}/*.parquet" --tokenizer sp:tok/sp_bpe_16k.model \
        --out work/tokens
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sfm.tokenizer import iter_parquet_texts, load_tokenizer

DTYPE = np.uint16


def tokenize_split(texts, tok, path: str | Path, flush_tokens: int = 4_000_000) -> dict:
    """Write token ids of `texts` (iterable of (id, text)) to a flat .bin file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if tok.vocab_size > np.iinfo(DTYPE).max + 1:
        raise ValueError(f"vocab {tok.vocab_size} does not fit in {DTYPE}")
    eos = tok.eos_id
    n_docs = n_tokens = n_bytes = 0
    buf: list[int] = []
    tmp = path.with_suffix(".bin.tmp")
    with tmp.open("wb") as f:
        for _, text in texts:
            buf.extend(tok.encode(text))
            buf.append(eos)
            n_docs += 1
            n_bytes += len(text.encode("utf-8"))
            if len(buf) >= flush_tokens:
                np.asarray(buf, dtype=DTYPE).tofile(f)
                n_tokens += len(buf)
                buf = []
        np.asarray(buf, dtype=DTYPE).tofile(f)
        n_tokens += len(buf)
    if n_docs == 0:
        tmp.unlink()
        raise ValueError(f"no documents for {path.name}: check the corpus path/glob")
    tmp.replace(path)  # never leave a half-written .bin that a resume would trust
    return {"docs": n_docs, "tokens": n_tokens, "bytes": n_bytes}


def load_tokens(path: str | Path) -> np.ndarray:
    return np.memmap(path, dtype=DTYPE, mode="r")


class Batches:
    """Random (x, y) windows from a token array; deterministic per (seed, step)."""

    def __init__(self, tokens: np.ndarray, batch_size: int, ctx_len: int, seed: int = 0):
        if len(tokens) < ctx_len + 2:
            raise ValueError(f"only {len(tokens)} tokens; need more than ctx_len + 1 = {ctx_len + 1}")
        self.tokens, self.batch_size, self.ctx_len, self.seed = tokens, batch_size, ctx_len, seed

    def starts(self, step: int) -> np.ndarray:
        rng = np.random.default_rng((self.seed, step))
        return rng.integers(0, len(self.tokens) - self.ctx_len - 1, size=self.batch_size)

    def get(self, step: int):
        """Returns int64 arrays x, y of shape (batch, ctx_len); y is x shifted by one."""
        win = np.stack([self.tokens[s : s + self.ctx_len + 1] for s in self.starts(step)]).astype(np.int64)
        return win[:, :-1], win[:, 1:]


def eval_windows(tokens: np.ndarray, ctx_len: int, max_windows: int | None = None) -> np.ndarray:
    """Non-overlapping windows covering the split from the start: a fixed set for validation loss."""
    n = (len(tokens) - 1) // ctx_len
    if max_windows:
        n = min(n, max_windows)
    return np.arange(n) * ctx_len


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", required=True, help="glob with {split}, e.g. 'corpus/data/{split}/*.parquet'")
    p.add_argument("--tokenizer", required=True, help="sp:<path.model> or hf:<repo>")
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--max-docs", type=int, default=None)
    a = p.parse_args(argv)
    out = Path(a.out)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"splits": {}}
    tok = load_tokenizer(a.tokenizer)
    meta.update(tokenizer=a.tokenizer, vocab_size=tok.vocab_size, eos_id=tok.eos_id, dtype="uint16")
    for split in a.splits:
        if split in meta["splits"] and (out / f"{split}.bin").exists():
            print(f"[tokens] {split}: exists, skipped")
            continue
        t0 = time.time()
        stats = tokenize_split(
            iter_parquet_texts(a.corpus.format(split=split), max_docs=a.max_docs), tok, out / f"{split}.bin"
        )
        stats["minutes"] = round((time.time() - t0) / 60, 2)
        meta["splits"][split] = stats
        print(f"[tokens] {split}: {stats}")
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    main()
