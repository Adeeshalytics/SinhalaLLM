"""Reading corpus sources and benchmark files.

`hf_files` sources are downloaded file by file with huggingface_hub (parquet), then read in
record batches with pyarrow. This is faster and more predictable than `datasets` streaming,
and only the columns we need are read.
"""

from __future__ import annotations

import fnmatch
import glob
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RawDoc:
    id: str
    source: str
    domain: str
    text: str
    url: str | None = None


def load_config(path: str | Path, key: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)[key]


def _text_id(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def resolve_hub_files(repo_id: str, patterns: list[str], token: str | None = None) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi(token=token).list_repo_files(repo_id, repo_type="dataset")
    out = sorted({f for f in files for p in patterns if fnmatch.fnmatch(f, p)})
    if not out:
        raise FileNotFoundError(f"No files in {repo_id} match {patterns}")
    return out


def download(repo_id: str, filename: str, token: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, filename, repo_type="dataset", token=token)


def _iter_parquet(path: str, src: dict) -> Iterator[RawDoc]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    tf = src.get("text_field", "text")
    if tf not in names:
        raise KeyError(f"{src['name']}: text field {tf!r} not in columns {sorted(names)}")
    idf = src.get("id_field") if src.get("id_field") in names else None
    uf = src.get("url_field") if src.get("url_field") in names else None
    cols = [c for c in (tf, idf, uf) if c]
    for batch in pf.iter_batches(columns=cols, batch_size=1000):
        d = batch.to_pydict()
        for i, text in enumerate(d[tf]):
            if not text:
                continue
            rid = str(d[idf][i]) if idf else _text_id(text)
            yield RawDoc(
                f"{src['name']}/{rid}", src["name"], src.get("domain", "other"), text, d[uf][i] if uf else None
            )


def _iter_local(src: dict) -> Iterator[RawDoc]:
    tf = src.get("text_field", "text")
    for path in sorted(glob.glob(src["path"])):
        p = Path(path)
        if p.suffix == ".jsonl":
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    text = r.get(tf)
                    if text:
                        rid = r.get("id") or _text_id(text)
                        dom = r.get("domain") or r.get("source") or src.get("domain", "other")
                        yield RawDoc(f"{src['name']}/{rid}", src["name"], dom, text, r.get("url"))
        elif p.suffix == ".txt":
            text = p.read_text(encoding="utf-8")
            if text.strip():
                yield RawDoc(f"{src['name']}/{p.stem}", src["name"], src.get("domain", "other"), text)


def iter_source(src: dict, token: str | None = None) -> Iterator[RawDoc]:
    if src["type"] == "local":
        yield from _iter_local(src)
    elif src["type"] == "hf_files":
        for fn in resolve_hub_files(src["repo_id"], src["files"], token):
            if fn.endswith(".parquet"):
                yield from _iter_parquet(download(src["repo_id"], fn, token), src)
    else:
        raise ValueError(f"unknown source type {src['type']!r}")


def fetch_benchmarks(benchmarks: list[dict], token: str | None = None) -> dict[str, list[str]]:
    """Download benchmark files; returns {benchmark name: [local paths]}.

    Raises with a clear message when a gated benchmark's terms have not been accepted.
    """
    out: dict[str, list[str]] = {}
    for b in benchmarks:
        try:
            files = resolve_hub_files(b["repo_id"], b["files"], token)
            out[b["name"]] = [download(b["repo_id"], f, token) for f in files]
        except Exception as e:
            hint = ""
            if b.get("gated"):
                hint = (
                    f" This dataset is gated: open https://huggingface.co/datasets/{b['repo_id']} while logged in "
                    "as the HF_TOKEN owner and accept the terms."
                )
            raise RuntimeError(f"Could not fetch benchmark {b['name']} ({b['repo_id']}): {e}.{hint}") from e
    return out
