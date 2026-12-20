"""Build the cleaned Sinhala corpus.

    python -m sfm.data_build --out work/corpus [--max-docs-per-source N] [--workers 4]
                             [--max-minutes 600] [--push-to USER/sfm-corpus-si]

Pipeline (each step counts what it removes in stats.json):

  stage A  (per document, parallel)
    1. read source (parquet / local)
    2. strip HTML, URLs, e-mails
    3. NFC, delete invisible/control chars, drop stray ZWJ/ZWNJ (keep conjunct ZWJ)
    4. count short lines per document (corpus-wide boilerplate statistics)
  between stages
    5. boilerplate lines = lines present in >= boilerplate_min_docs distinct documents
  stage B  (per document; features in parallel, decisions sequential and in order)
    6. remove boilerplate lines
    7. quality filters (length, Sinhala-letter ratio, symbols, digits, repeated lines, blocklist)
    8. exact dedup
    9. MinHash near-dedup
   10. benchmark decontamination (50-char n-grams of Belebele / FLORES+ / SinhalaMMLU)
   11. deterministic split by id hash (train / validation / test = 98 / 1 / 1)
  report
   12. stats.json, samples.jsonl, removed_examples.jsonl, 4 PNG charts, dataset card
   13. optional upload to a private Hugging Face dataset
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from sfm import text as T
from sfm.decontam import Decontaminator
from sfm.dedup import ExactDedup, MinHasher, NearDedup, exact_key
from sfm.env import Deadline
from sfm.sinhala import sinhala_letter_ratio
from sfm.sources import RawDoc, iter_source

SPLITS = ("train", "validation", "test")
FUNNEL = (
    "raw",
    "after_clean",
    "after_boilerplate",
    "after_quality",
    "after_exact_dedup",
    "after_near_dedup",
    "after_decontam",
)


@dataclass
class BuildConfig:
    out_dir: str
    work_dir: str | None = None  # stage-A scratch (default: <out_dir>/_work, deleted at the end)
    workers: int = 0  # 0 = run in this process
    max_docs_per_source: int | None = None
    max_minutes: float | None = None
    boilerplate_min_docs: int = 30
    boilerplate_max_line_chars: int = 200
    quality: T.QualityConfig = field(default_factory=T.QualityConfig)
    blocklist_path: str | None = "configs/blocklist.txt"
    num_perm: int = 128
    bands: int = 16
    rows: int = 8
    ngram: int = 5
    dedup_threshold: float = 0.8
    decontam_n: int = 50
    decontam_min_matches: int = 1
    val_pct: int = 1
    test_pct: int = 1
    shard_docs: int = 200_000
    seed: int = 0
    n_samples: int = 50
    n_examples_per_rule: int = 5
    skip_filters: dict[str, list[str]] = field(default_factory=dict)  # source name -> filters not applied


def split_of(doc_id: str, val_pct: int = 1, test_pct: int = 1) -> str:
    """Deterministic split from the document id: independent of order, workers and reruns."""
    bucket = int.from_bytes(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest(), "little") % 100
    if bucket < test_pct:
        return "test"
    if bucket < test_pct + val_pct:
        return "validation"
    return "train"


# ------------------------------------------------------------------ parallel helpers

_G: dict = {}  # per-process globals set by the pool initializer


def _init_stage_a(max_line_chars: int) -> None:
    _G["max_line_chars"] = max_line_chars


def _stage_a(batch: list[RawDoc]) -> list[tuple]:
    """Returns (meta, raw_bytes, raw_head, text, exact_key, line_keys); text is None if nothing is left."""
    out = []
    for d in batch:
        meta = {"id": d.id, "source": d.source, "domain": d.domain, "url": d.url}
        nraw = len(d.text.encode("utf-8"))
        text = T.clean(d.text)
        if not text:
            out.append((meta, nraw, d.text[:400], None, None, None))
            continue
        lines = {ln for ln in text.split("\n") if 0 < len(ln.strip()) <= _G["max_line_chars"]}
        out.append((meta, nraw, None, text, exact_key(text), [T.line_key(ln) for ln in lines]))
    return out


def _init_stage_b(cfg: BuildConfig, boilerplate: frozenset, blocklist: tuple, decontam_table) -> None:
    _G["cfg"] = cfg
    _G["boilerplate"] = boilerplate
    _G["blocklist"] = blocklist
    _G["hasher"] = MinHasher(cfg.num_perm, cfg.ngram, seed=cfg.seed)
    dc = Decontaminator([], cfg.decontam_n)
    if decontam_table is not None:
        dc.table = decontam_table
    _G["decontam"] = dc


def _stage_b(batch: list[dict]) -> list[dict]:
    cfg: BuildConfig = _G["cfg"]
    skip = cfg.skip_filters
    out = []
    for r in batch:
        text, n_lines = T.remove_lines(r["text"], _G["boilerplate"])
        res = {"rec": r, "text": text, "bp_lines": n_lines, "reason": None}
        if not text:
            res["reason"] = "boilerplate_only"
        else:
            blocklist = () if "blocklist" in skip.get(r["source"], ()) else _G["blocklist"]
            res["reason"] = T.quality_reason(text, cfg.quality, blocklist)
        if res["reason"] is None:
            res["exact"] = exact_key(text)
            res["sig"] = _G["hasher"].signature(text)
            res["contam"] = _G["decontam"].matches(text)
        out.append(res)
    return out


def _batched(it: Iterable, n: int) -> Iterator[list]:
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def _pmap(fn: Callable, batches: Iterable[list], workers: int, init: Callable, initargs: tuple) -> Iterator:
    if workers <= 0:
        init(*initargs)
        for b in batches:
            yield fn(b)
        return
    import multiprocessing as mp

    ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    with ctx.Pool(workers, initializer=init, initargs=initargs) as pool:
        # Pool.imap reads its input without limit; feed it bounded windows so memory stays flat.
        for window in _batched(batches, workers * 8):
            yield from pool.imap(fn, window, chunksize=1)


# ------------------------------------------------------------------ statistics


class Stats:
    def __init__(self, cfg: BuildConfig):
        self.cfg = cfg
        self.funnel = {k: {"docs": 0, "bytes": 0} for k in FUNNEL}
        self.removed = defaultdict(lambda: {"docs": 0, "bytes": 0})
        self.by_source = defaultdict(lambda: {"raw_docs": 0, "raw_bytes": 0, "docs": 0, "bytes": 0, "chars": 0})
        self.by_split = {s: {"docs": 0, "bytes": 0, "chars": 0, "words": 0} for s in SPLITS}
        self.by_script = defaultdict(lambda: {"docs": 0, "bytes": 0})
        self.by_domain = defaultdict(lambda: {"docs": 0, "bytes": 0})
        self.hosts = Counter()
        self.lengths = array.array("q")  # int64 on every platform ("l" is 32-bit on Windows)
        self.examples = defaultdict(list)
        self.boilerplate_lines_removed = 0
        self.truncated = False
        self.notes: list[str] = []

    def add_funnel(self, stage: str, nbytes: int) -> None:
        self.funnel[stage]["docs"] += 1
        self.funnel[stage]["bytes"] += nbytes

    def remove(self, rule: str, doc_id: str, text: str) -> None:
        self.removed[rule]["docs"] += 1
        self.removed[rule]["bytes"] += len(text.encode("utf-8"))
        ex = self.examples[rule]
        if len(ex) < self.cfg.n_examples_per_rule:
            ex.append({"id": doc_id, "rule": rule, "text": text[:400]})

    def to_dict(self) -> dict:
        import numpy as np

        lengths = np.frombuffer(self.lengths, dtype=np.int64) if len(self.lengths) else np.zeros(1, dtype=np.int64)
        return {
            "config": {k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v) for k, v in vars(self.cfg).items()},
            "truncated": self.truncated,
            "notes": self.notes,
            "funnel": self.funnel,
            "removed": dict(sorted(self.removed.items(), key=lambda kv: -kv[1]["docs"])),
            "by_source": dict(self.by_source),
            "by_split": self.by_split,
            "by_script": dict(self.by_script),
            "by_domain": dict(self.by_domain),
            "boilerplate_lines_removed": self.boilerplate_lines_removed,
            "top_hosts": self.hosts.most_common(40),
            "doc_chars": {
                "mean": float(lengths.mean()),
                "p10": float(np.percentile(lengths, 10)),
                "p50": float(np.percentile(lengths, 50)),
                "p90": float(np.percentile(lengths, 90)),
                "p99": float(np.percentile(lengths, 99)),
                "max": int(lengths.max()),
            },
            "doc_chars_hist": self._log_hist(lengths),
        }

    @staticmethod
    def _log_hist(lengths, n_bins: int = 40) -> dict:
        import numpy as np

        hi = max(float(lengths.max()), 10.0)
        edges = np.logspace(0, np.log10(hi + 1), n_bins + 1)
        counts, _ = np.histogram(lengths, bins=edges)
        return {"edges": [round(float(e), 2) for e in edges], "counts": counts.tolist()}


# ------------------------------------------------------------------ output


class ShardWriter:
    """Parquet shards per split: data/<split>/<split>-00000.parquet ..."""

    SCHEMA_FIELDS = (
        ("id", "string"),
        ("source", "string"),
        ("domain", "string"),
        ("url", "string"),
        ("script", "string"),
        ("sinhala_ratio", "float32"),
        ("n_chars", "int32"),
        ("n_bytes", "int32"),
        ("text", "string"),
    )

    def __init__(self, out_dir: Path, shard_docs: int):
        import pyarrow as pa

        self.pa = pa
        self.schema = pa.schema([(n, getattr(pa, t)()) for n, t in self.SCHEMA_FIELDS])
        self.out_dir, self.shard_docs = out_dir, shard_docs
        self.buf = {s: [] for s in SPLITS}
        self.writers: dict[str, object] = {}
        self.counts = {s: 0 for s in SPLITS}
        self.shard_idx = {s: 0 for s in SPLITS}

    def _open(self, split: str):
        import pyarrow.parquet as pq

        d = self.out_dir / "data" / split
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{split}-{self.shard_idx[split]:05d}.parquet"
        self.writers[split] = pq.ParquetWriter(path, self.schema, compression="zstd")

    def _flush(self, split: str) -> None:
        rows = self.buf[split]
        if not rows:
            return
        if split not in self.writers:
            self._open(split)
        cols = {n: [r[n] for r in rows] for n, _ in self.SCHEMA_FIELDS}
        self.writers[split].write_table(self.pa.table(cols, schema=self.schema))
        self.buf[split] = []

    def write(self, split: str, row: dict) -> None:
        self.buf[split].append(row)
        self.counts[split] += 1
        if len(self.buf[split]) >= 5000:
            self._flush(split)
        if self.counts[split] % self.shard_docs == 0:
            self._flush(split)
            self.writers.pop(split).close()
            self.shard_idx[split] += 1

    def close(self) -> None:
        for s in SPLITS:
            self._flush(s)
            if s in self.writers:
                self.writers.pop(s).close()


# ------------------------------------------------------------------ build


def iter_raw(sources: list[dict], cfg: BuildConfig, token: str | None) -> Iterator[RawDoc]:
    for src in sources:
        if not src.get("enabled", False):
            continue
        n = 0
        for d in iter_source(src, token):
            yield d
            n += 1
            if cfg.max_docs_per_source and n >= cfg.max_docs_per_source:
                break


def build(sources: list[dict], cfg: BuildConfig, benchmark_texts: Iterable[str] = (), token: str | None = None) -> dict:
    t0 = time.time()
    for s in sources:
        if s.get("skip_filters"):
            cfg.skip_filters.setdefault(s["name"], list(s["skip_filters"]))
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "data").exists():
        shutil.rmtree(out / "data")
    work = Path(cfg.work_dir) if cfg.work_dir else out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    stats = Stats(cfg)
    deadline = Deadline(cfg.max_minutes or 1e9, margin_minutes=0)
    batch_size = 64

    # ---- decontamination table (built first so a missing benchmark fails early)
    dc = Decontaminator(benchmark_texts, cfg.decontam_n)
    stats.notes.append(f"decontam: {dc.num_texts} benchmark strings, {len(dc)} distinct {cfg.decontam_n}-grams")
    if len(dc) == 0:
        stats.notes.append("WARNING: no benchmark text given; decontamination was a no-op")

    # ---- stage A: clean + line statistics
    stage_a = work / "stage_a.jsonl"
    line_counts: Counter = Counter()
    seen_a = set()
    raw = iter_raw(sources, cfg, token)
    with stage_a.open("w", encoding="utf-8") as fa:
        for results in _pmap(
            _stage_a, _batched(raw, batch_size), cfg.workers, _init_stage_a, (cfg.boilerplate_max_line_chars,)
        ):
            for meta, nraw, raw_head, text, ekey, keys in results:
                stats.add_funnel("raw", nraw)
                s = stats.by_source[meta["source"]]
                s["raw_docs"] += 1
                s["raw_bytes"] += nraw
                if text is None:
                    stats.remove("empty_after_clean", meta["id"], raw_head)
                    continue
                stats.add_funnel("after_clean", len(text.encode("utf-8")))
                rec = {**meta, "text": text}
                fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if ekey not in seen_a:  # exact duplicates must not inflate boilerplate counts
                    seen_a.add(ekey)
                    line_counts.update(keys)
            if cfg.max_minutes and deadline.elapsed_minutes() > 0.35 * cfg.max_minutes:
                stats.truncated = True
                stats.notes.append(f"stage A stopped early at {deadline.elapsed_minutes():.1f} min (35% of budget)")
                break
    del seen_a
    boilerplate = frozenset(k for k, c in line_counts.items() if c >= cfg.boilerplate_min_docs)
    stats.notes.append(f"boilerplate: {len(boilerplate)} distinct lines seen in >= {cfg.boilerplate_min_docs} docs")
    del line_counts

    # ---- stage B: boilerplate, quality, dedup, decontam, split, write
    blocklist = (
        T.load_blocklist(cfg.blocklist_path) if cfg.blocklist_path and os.path.exists(cfg.blocklist_path) else ()
    )
    exact, near = ExactDedup(), NearDedup(cfg.num_perm, cfg.bands, cfg.rows, cfg.dedup_threshold)
    writer = ShardWriter(out, cfg.shard_docs)
    rng = random.Random(cfg.seed)
    samples: list[dict] = []
    n_kept = 0

    def read_a() -> Iterator[dict]:
        with stage_a.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    initargs = (cfg, boilerplate, blocklist, dc.table)
    for results in _pmap(_stage_b, _batched(read_a(), batch_size), cfg.workers, _init_stage_b, initargs):
        for res in results:
            r, text = res["rec"], res["text"]
            stats.boilerplate_lines_removed += res["bp_lines"]
            if res["reason"] == "boilerplate_only":
                stats.remove("boilerplate_only", r["id"], r["text"])
                continue
            nbytes = len(text.encode("utf-8"))
            stats.add_funnel("after_boilerplate", nbytes)
            if res["reason"]:
                stats.remove(res["reason"], r["id"], text)
                continue
            stats.add_funnel("after_quality", nbytes)
            if exact.is_duplicate(res["exact"]):
                stats.remove("exact_duplicate", r["id"], text)
                continue
            stats.add_funnel("after_exact_dedup", nbytes)
            if near.check_and_add(r["id"], res["sig"]) is not None:
                stats.remove("near_duplicate", r["id"], text)
                continue
            stats.add_funnel("after_near_dedup", nbytes)
            if res["contam"] >= cfg.decontam_min_matches:
                stats.remove("benchmark_overlap", r["id"], text)
                continue
            stats.add_funnel("after_decontam", nbytes)

            split = split_of(r["id"], cfg.val_pct, cfg.test_pct)
            nchars = len(text)
            ratio = sinhala_letter_ratio(text)
            script = "sinhala" if ratio >= 0.95 else "mixed"
            row = {
                "id": r["id"],
                "source": r["source"],
                "domain": r["domain"],
                "url": r.get("url"),
                "script": script,
                "sinhala_ratio": round(ratio, 4),
                "n_chars": nchars,
                "n_bytes": nbytes,
                "text": text,
            }
            writer.write(split, row)
            sp = stats.by_split[split]
            sp["docs"] += 1
            sp["bytes"] += nbytes
            sp["chars"] += nchars
            sp["words"] += len(text.split())
            s = stats.by_source[r["source"]]
            s["docs"] += 1
            s["bytes"] += nbytes
            s["chars"] += nchars
            stats.by_script[script]["docs"] += 1
            stats.by_script[script]["bytes"] += nbytes
            stats.by_domain[r["domain"]]["docs"] += 1
            stats.by_domain[r["domain"]]["bytes"] += nbytes
            if r.get("url"):
                stats.hosts[urlparse(r["url"]).netloc.lower()] += nbytes
            stats.lengths.append(nchars)
            n_kept += 1
            if len(samples) < cfg.n_samples:  # reservoir sample of kept documents
                samples.append(row)
            else:
                j = rng.randrange(n_kept)
                if j < cfg.n_samples:
                    samples[j] = row
        if cfg.max_minutes and deadline.should_stop():
            stats.truncated = True
            stats.notes.append(f"stage B stopped at the time budget ({cfg.max_minutes} min)")
            break
    writer.close()
    stats.notes.append(f"near-dedup: {near.candidates_checked} LSH candidate pairs checked")

    # ---- report
    result = stats.to_dict()
    result["elapsed_minutes"] = round((time.time() - t0) / 60, 2)
    (out / "stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "samples.jsonl").open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps({k: row[k] for k in ("id", "source", "script", "text")}, ensure_ascii=False) + "\n")
    with (out / "removed_examples.jsonl").open("w", encoding="utf-8") as f:
        for rule in sorted(stats.examples):
            for ex in stats.examples[rule]:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    from sfm import corpus_report

    corpus_report.make_charts(result, out / "charts")
    (out / "README.md").write_text(corpus_report.dataset_card(result, sources), encoding="utf-8")
    if not cfg.work_dir:
        shutil.rmtree(work, ignore_errors=True)
    return result


def benchmark_texts_from_files(files: dict[str, list[str]], n: int) -> Iterator[str]:
    from sfm.decontam import read_benchmark_file

    for paths in files.values():
        for p in paths:
            yield from read_benchmark_file(p, n)


def push_to_hub(out_dir: str | Path, repo_id: str, token: str | None = None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=["_work/*", "_work/**"],
        commit_message="Corpus build",
        delete_patterns=["data/**"],
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", default="configs/sources.json")
    p.add_argument("--benchmarks", default="configs/benchmarks.json")
    p.add_argument("--no-decontam", action="store_true", help="skip benchmark download (tests/debug only)")
    p.add_argument("--out", required=True)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-docs-per-source", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--boilerplate-min-docs", type=int, default=30)
    p.add_argument("--enable", nargs="*", default=None, help="only these source names (overrides 'enabled')")
    p.add_argument("--push-to", default=None, help="HF dataset repo id, e.g. USER/sfm-corpus-si (private)")
    a = p.parse_args(argv)

    from sfm.env import get_secret
    from sfm.sources import fetch_benchmarks, load_config

    token = get_secret("HF_TOKEN")
    sources = load_config(a.sources, "sources")
    if a.enable is not None:
        for s in sources:
            s["enabled"] = s["name"] in a.enable
    cfg = BuildConfig(
        out_dir=a.out,
        work_dir=a.work_dir,
        workers=a.workers,
        max_docs_per_source=a.max_docs_per_source,
        max_minutes=a.max_minutes,
        boilerplate_min_docs=a.boilerplate_min_docs,
    )
    texts: Iterable[str] = ()
    if not a.no_decontam:
        files = fetch_benchmarks(load_config(a.benchmarks, "benchmarks"), token)
        texts = list(benchmark_texts_from_files(files, cfg.decontam_n))
    result = build(sources, cfg, texts, token)
    print(
        json.dumps(
            {k: result[k] for k in ("funnel", "by_split", "notes", "elapsed_minutes")}, indent=1, ensure_ascii=False
        )
    )
    if a.push_to:
        print("pushed:", push_to_hub(a.out, a.push_to, token))
    return result


if __name__ == "__main__":
    main()
