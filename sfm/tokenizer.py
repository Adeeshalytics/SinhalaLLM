"""SentencePiece tokenizers for Sinhala + one adapter interface for every tokenizer we compare.

Training settings (and why):
  * model_type bpe | unigram, vocab 8K / 16K / 32K (16K is the default for SinhalaGPT)
  * byte_fallback=True: any character never seen in training (emoji, rare scripts) becomes
    UTF-8 byte pieces instead of <unk>, so encode/decode is lossless
  * normalization_rule_name="identity": text is already NFC-normalised by the corpus pipeline;
    SentencePiece's default NFKC would silently rewrite characters
  * remove_extra_whitespaces=False, split_digits=True, character_coverage=0.9999
  * ids: <pad>=0, <unk>=1, <s>=2, </s>=3

Training text: lines of corpus training documents, sampled deterministically by document id,
optionally with a share converted to synthetic Romanized / mixed Sinhala (sfm.romanize) so the
tokenizer also learns Latin-script Sinhala pieces. The share is an ablation (default 15%, also 0%).

    python -m sfm.tokenizer train --corpus "work/corpus/data/train/*.parquet" --out work/tokenizers \
        --types bpe unigram --sizes 8000 16000 32000 --sample-prob 0.2 --romanized-share 0.15
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def _unit(key: str, salt: str) -> float:
    """Deterministic pseudo-random number in [0, 1) from a string."""
    h = hashlib.blake2b(f"{salt}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2**64


@dataclass
class SPConfig:
    model_type: str = "bpe"
    vocab_size: int = 16000
    character_coverage: float = 0.9999
    input_sentence_size: int = 3_000_000
    max_sentence_length: int = 16384  # bytes; a Sinhala character is 3 bytes
    num_threads: int = 4
    hard_vocab_limit: bool = True

    def trainer_kwargs(self) -> dict:
        return dict(
            model_type=self.model_type,
            vocab_size=self.vocab_size,
            character_coverage=self.character_coverage,
            input_sentence_size=self.input_sentence_size,
            shuffle_input_sentence=True,
            max_sentence_length=self.max_sentence_length,
            num_threads=self.num_threads,
            hard_vocab_limit=self.hard_vocab_limit,
            byte_fallback=True,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            split_digits=True,
            allow_whitespace_only_pieces=True,
            pad_id=PAD,
            unk_id=UNK,
            bos_id=BOS,
            eos_id=EOS,
            pad_piece="<pad>",
            unk_piece="<unk>",
            bos_piece="<s>",
            eos_piece="</s>",
            minloglevel=2,
        )


def iter_parquet_texts(pattern: str, column: str = "text", max_docs: int | None = None) -> Iterator[tuple[str, str]]:
    """(id, text) for every row of the matching parquet files, in sorted file order.

    `pattern` is a local glob or an `hf://datasets/<repo>/<path>` URL; remote files are read
    through HfFileSystem, so with `max_docs` only the first row groups are downloaded.
    """
    import pyarrow.parquet as pq

    if pattern.startswith("hf://"):
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        paths = sorted(fs.glob(pattern[len("hf://") :]))
        opener = lambda p: fs.open(p, "rb")  # noqa: E731
    else:
        paths = sorted(glob.glob(pattern))
        opener = lambda p: open(p, "rb")  # noqa: E731
    n = 0
    for path in paths:
        with opener(path) as fh:
            pf = pq.ParquetFile(fh)
            has_id = "id" in pf.schema_arrow.names
            for batch in pf.iter_batches(columns=[column, "id"] if has_id else [column], batch_size=1000):
                d = batch.to_pydict()
                ids = d["id"] if has_id else [hashlib.md5(t.encode()).hexdigest() for t in d[column]]
                for pair in zip(ids, d[column], strict=True):
                    yield pair
                    n += 1
                    if max_docs and n >= max_docs:
                        return


def training_lines(
    docs: Iterable[tuple[str, str]],
    sample_prob: float = 1.0,
    romanized_share: float = 0.0,
    seed: int = 0,
) -> Iterator[str]:
    """Lines for tokenizer training. Selection and romanisation are deterministic per document id."""
    from sfm.romanize import make_mixed, make_romanized

    for doc_id, text in docs:
        if _unit(doc_id, f"tok-sample-{seed}") >= sample_prob:
            continue
        r = _unit(doc_id, f"tok-roman-{seed}")
        if r < romanized_share:
            rseed = int(_unit(doc_id, "tok-roman-seed") * 2**31)
            text = make_romanized(text, rseed) if r < romanized_share * 2 / 3 else make_mixed(text, rseed)
        for line in text.split("\n"):
            line = line.strip()
            if line:
                yield line


def train_sentencepiece(lines: Iterable[str] | str | Path, model_prefix: str | Path, cfg: SPConfig) -> Path:
    """Train from an iterable of lines, or from a text file path (one sentence per line)."""
    import sentencepiece as spm

    model_prefix = Path(model_prefix)
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    src = {"input": str(lines)} if isinstance(lines, (str, Path)) else {"sentence_iterator": iter(lines)}
    spm.SentencePieceTrainer.train(**src, model_prefix=str(model_prefix), **cfg.trainer_kwargs())
    return model_prefix.with_suffix(".model")


def write_lines(lines: Iterable[str], path: str | Path) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = chars = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
            n += 1
            chars += len(line)
    return {"lines": n, "chars": chars}


def sp_name(model_type: str, vocab_size: int, romanized_share: float) -> str:
    suffix = "" if romanized_share > 0 else "_noroman"
    return f"sp_{model_type}_{vocab_size // 1000}k{suffix}"


# ---------------------------------------------------------------- adapters


class Tok:
    """Common interface: encode/decode without special tokens, plus readable pieces."""

    name: str
    vocab_size: int
    kind: str

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def pieces(self, text: str) -> list[str]:
        raise NotImplementedError

    def is_byte_piece(self, token_id: int) -> bool:
        return False


class SPTok(Tok):
    kind = "sentencepiece"

    def __init__(self, model_file: str | Path, name: str | None = None):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        self.name = name or Path(model_file).stem
        self.vocab_size = self.sp.get_piece_size()
        self.bos_id, self.eos_id = self.sp.bos_id(), self.sp.eos_id()

    def encode(self, text: str) -> list[int]:
        return self.sp.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)

    def pieces(self, text: str) -> list[str]:
        return self.sp.encode(text, out_type=str)

    def is_byte_piece(self, token_id: int) -> bool:
        return self.sp.is_byte(token_id)


class HFTok(Tok):
    kind = "huggingface"

    def __init__(self, repo_id: str, name: str | None = None, token: str | None = None, revision: str | None = None):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(repo_id, token=token, revision=revision)
        self.name = name or repo_id
        self.repo_id = repo_id
        self.vocab_size = len(self.tok)
        self.bos_id, self.eos_id = self.tok.bos_token_id, self.tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def pieces(self, text: str) -> list[str]:
        # decode each id separately so byte-level pieces show as text (partial UTF-8 shows as U+FFFD)
        return [self.decode([i]) for i in self.encode(text)]


def load_tokenizer(spec: str, name: str | None = None, token: str | None = None) -> Tok:
    """`sp:<path/to.model>` or `hf:<repo_id>`."""
    kind, _, ref = spec.partition(":")
    if kind == "sp":
        return SPTok(ref, name)
    if kind == "hf":
        return HFTok(ref, name, token)
    raise ValueError(f"unknown tokenizer spec {spec!r} (use sp:... or hf:...)")


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--corpus", required=True, help="glob of training parquet files")
    t.add_argument("--out", required=True)
    t.add_argument("--types", nargs="+", default=["bpe", "unigram"])
    t.add_argument("--sizes", nargs="+", type=int, default=[8000, 16000, 32000])
    t.add_argument("--romanized-share", type=float, default=0.15)
    t.add_argument(
        "--ablation-noroman-size", type=int, default=16000, help="also train this size with 0%% romanized (0 = skip)"
    )
    t.add_argument("--sample-prob", type=float, default=1.0, help="fraction of training documents used")
    t.add_argument("--input-sentence-size", type=int, default=3_000_000)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(mt, vs, a.romanized_share) for mt in a.types for vs in a.sizes]
    if a.ablation_noroman_size and a.romanized_share > 0:
        jobs += [(mt, a.ablation_noroman_size, 0.0) for mt in a.types]
    done = []
    line_files: dict[float, tuple[Path, dict]] = {}
    for mt, vs, share in jobs:
        name = sp_name(mt, vs, share)
        if (out / f"{name}.model").exists():
            print(f"[tokenizer] {name}: exists, skipped")
            continue
        if share not in line_files:  # sample + romanise once per share, reuse for every model
            lf = out / "_work" / f"lines_roman{int(share * 100)}.txt"
            stats = write_lines(training_lines(iter_parquet_texts(a.corpus), a.sample_prob, share, a.seed), lf)
            print(f"[tokenizer] training text (romanized share {share}): {stats}")
            line_files[share] = (lf, stats)
        cfg = SPConfig(model_type=mt, vocab_size=vs, input_sentence_size=a.input_sentence_size, num_threads=a.threads)
        t0 = time.time()
        train_sentencepiece(line_files[share][0], out / name, cfg)
        meta = {
            "name": name,
            "romanized_share": share,
            "sample_prob": a.sample_prob,
            "seed": a.seed,
            "training_text": line_files[share][1],
            **asdict(cfg),
        }
        meta["train_minutes"] = round((time.time() - t0) / 60, 2)
        (out / f"{name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"[tokenizer] {name}: trained in {meta['train_minutes']} min")
        done.append(meta)
    if (out / "_work").exists():
        import shutil

        shutil.rmtree(out / "_work")
    return done


if __name__ == "__main__":
    main()
