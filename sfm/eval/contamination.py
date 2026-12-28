"""Test-set contamination audit (DECISIONS.md #66): which test paragraphs share text with training data.

Two questions, both answered on CPU from files we already have:

1. **Overlap with the train split.** SinhalaGPT trained on the whole train split with no eval-text
   filter, and the CPT mixes checked the Romanized and mixed streams only after transliteration
   (#64d). A test paragraph is *contaminated* if any of its 50-character windows (the same windows
   and normalisation as `sfm.decontam`) occurs in any train-split document. The scan records, per
   test paragraph, how many of its windows occur and in how many train documents.
2. **Leak into the CPT Romanized streams (#64d).** Each run's mix is rebuilt exactly as on Kaggle
   (same corpus, tokenizer and code), recording which documents fed the `romanized` and `mixed`
   streams and whether their *Sinhala* source shares a window with a test paragraph. The rebuilt
   stream counts are checked against the mix's `meta.json` on the Hub.
3. **BPB on the clean subset.** Every BPB result stores per-text NLL and bytes, so each model is
   rescored on the paragraphs with no overlap, without a GPU. `romanized_synth` and `mixed_synth` are
   the same paragraphs as `sinhala` (same ids), so they share its clean subset. If the clean-subset
   gaps between models match the full-set gaps, overlap did not drive the results.

    python -m sfm.eval.contamination --corpus "data/corpus/data/train/*.parquet" \
        --evalsets data/evalsets --bpb-dir research/results/phase2/bpb ... --out research/results/contamination
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from sfm.decontam import DEFAULT_N
from sfm.dedup import ngram_hashes, normalize_for_dedup

DERIVED = ("romanized_synth", "mixed_synth")  # transliterations of the `sinhala` paragraphs, same ids
SCANNED = "sinhala"


class WindowIndex:
    """The distinct n-character windows of a list of texts, and which windows each text has."""

    def __init__(self, texts: list[str], n: int = DEFAULT_N):
        from sfm.text import normalize

        self.n = n
        per_text = []
        for t in texts:
            t = normalize_for_dedup(normalize(t))  # as sfm.decontam does for benchmark texts
            per_text.append(np.unique(ngram_hashes(t, n)) if len(t) >= n else np.zeros(0, dtype=np.uint64))
        self.hashes = np.unique(np.concatenate(per_text)) if per_text else np.zeros(0, dtype=np.uint64)
        self.text_windows = [np.searchsorted(self.hashes, h) for h in per_text]
        # (window, text) pairs sorted by window: which texts own a matched window
        pairs = [(w, i) for i, ws in enumerate(self.text_windows) for w in ws.tolist()]
        pairs.sort()
        self._pair_window = np.array([p[0] for p in pairs], dtype=np.int64)
        self._pair_text = np.array([p[1] for p in pairs], dtype=np.int64)

    def matched_windows(self, doc: str) -> np.ndarray:
        """Indices (into self.hashes) of the windows that also occur in `doc` (a normalised corpus text)."""
        return windows_in(self.hashes, doc, self.n)

    def texts_of(self, windows: np.ndarray) -> np.ndarray:
        """The texts that own any of these windows."""
        lo = np.searchsorted(self._pair_window, windows, "left")
        hi = np.searchsorted(self._pair_window, windows, "right")
        if not len(windows):
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate([self._pair_text[a:b] for a, b in zip(lo, hi, strict=True)]))


def windows_in(table: np.ndarray, doc: str, n: int) -> np.ndarray:
    t = normalize_for_dedup(doc)  # corpus text is already NFC-normalised, as in Decontaminator.matches
    if table.size == 0 or len(t) < n:
        return np.zeros(0, dtype=np.int64)
    h = np.unique(ngram_hashes(t, n))
    idx = np.searchsorted(table, h)
    idx[idx == table.size] = 0
    return idx[table[idx] == h].astype(np.int64)


_TABLE: np.ndarray | None = None
_N = DEFAULT_N


def _init(table: np.ndarray, n: int) -> None:
    global _TABLE, _N
    _TABLE, _N = table, n


def _work(batch: list[tuple[str, str]]) -> tuple[int, list[tuple[str, np.ndarray]]]:
    hits = []
    for doc_id, text in batch:
        w = windows_in(_TABLE, text, _N)
        if w.size:
            hits.append((doc_id, w))
    return len(batch), hits


def _batches(docs: Iterable[tuple[str, str]], size: int) -> Iterator[list[tuple[str, str]]]:
    batch = []
    for d in docs:
        batch.append(d)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def scan(
    index: WindowIndex,
    docs: Iterable[tuple[str, str]],
    workers: int = 0,
    batch_size: int = 256,
    max_examples: int = 3,
    log_every: int = 100_000,
) -> dict:
    """Scan (id, text) documents; per text: matched windows, documents that share any, example ids."""
    n_texts = len(index.text_windows)
    matched = np.zeros(index.hashes.size, dtype=bool)
    doc_count = np.zeros(n_texts, dtype=np.int64)
    examples: list[list[str]] = [[] for _ in range(n_texts)]
    scanned = 0

    def absorb(n_batch: int, hits: list[tuple[str, np.ndarray]]) -> None:
        nonlocal scanned
        before = scanned
        scanned += n_batch
        for doc_id, w in hits:
            matched[w] = True
            for t in index.texts_of(w).tolist():
                doc_count[t] += 1
                if len(examples[t]) < max_examples:
                    examples[t].append(doc_id)
        if log_every and scanned // log_every > before // log_every:
            print(f"[contamination] {scanned:,} documents scanned", flush=True)

    if workers and workers > 1:
        from multiprocessing import Pool

        with Pool(workers, initializer=_init, initargs=(index.hashes, index.n)) as pool:
            for n_batch, hits in pool.imap(_work, _batches(docs, batch_size), chunksize=4):
                absorb(n_batch, hits)
    else:
        _init(index.hashes, index.n)
        for batch in _batches(docs, batch_size):
            absorb(*_work(batch))
    per_text = []
    for i, ws in enumerate(index.text_windows):
        m = int(matched[ws].sum())
        per_text.append({"windows": int(ws.size), "matched": m, "docs": int(doc_count[i]), "examples": examples[i]})
    return {"documents": scanned, "per_text": per_text}


def overlap_summary(ids: list[str], per_text: list[dict]) -> dict:
    flagged = [dict(id=i, **p) for i, p in zip(ids, per_text, strict=True) if p["matched"]]
    frac = np.array([p["matched"] / p["windows"] for p in per_text if p["windows"]])
    return {
        "texts": len(ids),
        "contaminated": len(flagged),
        "share_contaminated": round(len(flagged) / max(1, len(ids)), 4),
        "matched_window_share": {
            "over_0": int((frac > 0).sum()),
            "over_10pct": int((frac > 0.10).sum()),
            "over_50pct": int((frac > 0.50).sum()),
            "over_90pct": int((frac > 0.90).sum()),
        },
        "clean_ids": [i for i, p in zip(ids, per_text, strict=True) if not p["matched"]],
        "contaminated_texts": flagged,
    }


def _bpb(nll: np.ndarray, nbytes: np.ndarray) -> float | None:
    return round(float(nll.sum() / (math.log(2) * nbytes.sum())), 4) if nbytes.sum() else None


def subset_bpb(result: dict, clean: dict[str, np.ndarray]) -> dict:
    """BPB of one model on all, clean and contaminated texts of each set it scored.

    `clean[set]` is a boolean mask over the set's texts in file order; models scored on fewer texts
    (the 8B references: the first 500) use the first part of the mask.
    """
    out = {}
    for name, mask in clean.items():
        s = result.get("sets", {}).get(name)
        if not s or "per_text_nll" not in s:
            continue
        nll, nb = np.asarray(s["per_text_nll"], dtype=float), np.asarray(s["per_text_bytes"], dtype=float)
        m = mask[: len(nll)]
        out[name] = {
            "texts": int(len(nll)),
            "clean_texts": int(m.sum()),
            "all": _bpb(nll, nb),
            "clean": _bpb(nll[m], nb[m]),
            "contaminated": _bpb(nll[~m], nb[~m]),
        }
    return out


def clean_pairs(results: dict[str, dict], pairs: list[tuple[str, str]], clean: dict[str, np.ndarray]) -> list[dict]:
    """Paired bootstrap BPB(b) - BPB(a) on all texts and on the clean subset, over the texts both scored."""
    from sfm.eval.stats import paired_bpb_delta

    rows = []
    for a, b in pairs:
        if a not in results or b not in results:
            continue
        for name, mask in clean.items():
            sa, sb = results[a]["sets"].get(name), results[b]["sets"].get(name)
            if not sa or not sb:
                continue
            k = min(len(sa["per_text_nll"]), len(sb["per_text_nll"]))
            m = mask[:k]
            arr = {
                (who, key): np.asarray(s[key][:k])
                for who, s in (("a", sa), ("b", sb))
                for key in ("per_text_nll", "per_text_bytes")
            }
            row = {"a": a, "b": b, "set": name, "texts": k, "clean_texts": int(m.sum())}
            for label, sel in (("all", np.ones(k, dtype=bool)), ("clean", m)):
                row[label] = paired_bpb_delta(
                    arr["a", "per_text_nll"][sel],
                    arr["a", "per_text_bytes"][sel],
                    arr["b", "per_text_nll"][sel],
                    arr["b", "per_text_bytes"][sel],
                )
            rows.append(row)
    return rows


STREAM_STREAMS = ("romanized", "mixed")


def stream_leak(
    spec_run: dict,
    base_model: str,
    tokenizer,
    new_tokens: list[str],
    corpus_dir: Path,
    evalsets_dir: Path,
    work: Path,
    index: WindowIndex,
    ids: list[str],
) -> dict:
    """Rebuild a run's mix and report the romanized/mixed documents whose Sinhala source overlaps a test text.

    The English stream is left out: it is filled after the Sinhala streams, so it cannot change which
    documents they take, and reading it would stream gigabytes from the Hub.
    """
    from sfm.decontam import Decontaminator
    from sfm.eval.sets import load_sets
    from sfm.finetune import cpt_data, cpt_run

    found: dict[str, list[list[str]]] = {s: [] for s in STREAM_STREAMS}
    caught = dict.fromkeys(STREAM_STREAMS, 0)
    real = {"romanized": cpt_data.make_romanized, "mixed": cpt_data.make_mixed}
    # the same check build_mix applies to the transliterated text: some copies are still caught there
    dc = Decontaminator([x["text"] for rows in load_sets(evalsets_dir).values() for x in rows])

    def recorder(stream: str):
        def make(text: str, seed: int) -> str:
            out = real[stream](text, seed)
            w = index.matched_windows(text)
            if w.size:
                if dc.matches(out):
                    caught[stream] += 1
                else:
                    found[stream].append([ids[t] for t in index.texts_of(w).tolist()])
            return out

        return make

    saved_english = cpt_run._english
    try:
        cpt_data.make_romanized, cpt_data.make_mixed = recorder("romanized"), recorder("mixed")
        cpt_run._english = lambda files: iter(())
        _, meta = cpt_run.prepare_mix(
            spec_run, base_model, tokenizer, new_tokens, work, corpus_dir, evalsets_dir, None, None
        )
    finally:
        cpt_data.make_romanized, cpt_data.make_mixed = real["romanized"], real["mixed"]
        cpt_run._english = saved_english
    streams = {}
    for s, hits in found.items():
        paras = sorted({i for h in hits for i in h})
        streams[s] = {
            "stream_docs": meta["docs"][s],
            "leaked_docs": len(hits),
            "caught_after_romanizing": caught[s],
            "test_paragraphs": paras,
        }
    keys = ("docs", "tokens", "removed", "keep_prob", "docs_used")
    return {"meta": {k: meta.get(k) for k in keys}, "streams": streams}


def same_streams(rebuilt: dict, hub_meta: dict) -> bool:
    """The rebuilt mix took the same documents and tokens for the Sinhala-derived streams as on Kaggle."""
    return all(
        rebuilt["docs"][s] == hub_meta["docs"][s] and rebuilt["tokens"][s] == hub_meta["tokens"][s]
        for s in ("sinhala", *STREAM_STREAMS)
    )


DEFAULT_PAIRS = [
    ("gemma-3-1b-pt", "sinhalagpt-small"),
    ("gemma-3-1b-pt", "cpt-main"),
    ("gemma-3-1b-pt", "cpt-abl-base"),
    ("sinhalagpt-small", "cpt-main"),
    ("llama-3-8b", "cpt-main"),
    ("sinllama", "cpt-main"),
] + [  # every Phase 4 ablation against abl-base, the comparison of DECISIONS.md #64
    ("cpt-abl-base", f"cpt-abl-{x}") for x in ("base-s2", "ro0", "ro10", "ro20", "en0", "en5", "tokext")
]


def report_md(summary: dict, scores: dict[str, dict], pairs: list[dict], leaks: dict | None = None) -> str:
    ov = summary["overlap"]
    lines = [
        "# Test-set contamination audit",
        "",
        f"A test paragraph is contaminated if any of its {summary['n']}-character windows (normalised as in "
        f"`sfm.decontam`) occurs in any of the {summary['train_documents']:,} train-split documents. "
        f"`romanized_synth` and `mixed_synth` are the same paragraphs as `sinhala`, so they share its clean subset.",
        "",
        f"**sinhala:** {ov['contaminated']} of {ov['texts']} paragraphs contaminated "
        f"({100 * ov['share_contaminated']:.1f}%). Share of a paragraph's windows found in train text: "
        f"> 0: {ov['matched_window_share']['over_0']}, > 10%: {ov['matched_window_share']['over_10pct']}, "
        f"> 50%: {ov['matched_window_share']['over_50pct']}, > 90%: {ov['matched_window_share']['over_90pct']}.",
        "",
        "## BPB on all, clean and contaminated paragraphs",
        "",
        "| model | set | texts | clean | all | clean BPB | contaminated BPB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
    for model, sets in scores.items():
        for name, r in sets.items():
            lines.append(
                f"| {model} | {name} | {r['texts']} | {r['clean_texts']} | {fmt(r['all'])} | {fmt(r['clean'])} "
                f"| {fmt(r['contaminated'])} |"
            )
    if leaks:
        lines += [
            "",
            "## Leak into the CPT Romanized streams (DECISIONS.md #64d)",
            "",
            "Documents of the romanized and mixed streams whose Sinhala source shares a window with a test "
            "paragraph. The eval-text check ran after transliteration, so these entered training; "
            "'caught' counts the ones the check still found in the transliterated text. "
            "'reproduced' means the rebuilt mix matches the Hub mix's document and token counts exactly.",
            "",
            "| run | reproduced | romanized: leaked / docs (caught) | mixed: leaked / docs (caught) "
            "| test paragraphs involved |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for run_name, lk in leaks.items():
            r, m = lk["streams"]["romanized"], lk["streams"]["mixed"]
            paras = len(set(r["test_paragraphs"]) | set(m["test_paragraphs"]))
            lines.append(
                f"| {run_name} | {'yes' if lk['reproduced'] else 'NO'} "
                f"| {r['leaked_docs']} / {r['stream_docs']} ({r['caught_after_romanizing']}) "
                f"| {m['leaked_docs']} / {m['stream_docs']} ({m['caught_after_romanizing']}) | {paras} |"
            )
    lines += [
        "",
        "## Model gaps on all texts and on the clean subset",
        "",
        "Δ = BPB(b) − BPB(a), paired bootstrap 95% CI over texts (negative: b is better).",
        "",
        "| a | b | set | texts (clean) | Δ all | 95% CI | rel. | Δ clean | 95% CI | rel. |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |",
    ]
    for p in pairs:
        al, cl = p["all"], p["clean"]
        lines.append(
            f"| {p['a']} | {p['b']} | {p['set']} | {p['texts']} ({p['clean_texts']}) | {al['delta']:+.4f} "
            f"| [{al['ci'][0]:+.4f}, {al['ci'][1]:+.4f}] | {100 * al['rel_delta']:+.1f}% | {cl['delta']:+.4f} "
            f"| [{cl['ci'][0]:+.4f}, {cl['ci'][1]:+.4f}] | {100 * cl['rel_delta']:+.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    from sfm.eval.sets import load_sets
    from sfm.tokenizer import iter_parquet_texts

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="glob of the train-split parquet files")
    ap.add_argument("--evalsets", required=True)
    ap.add_argument("--bpb-dir", action="append", default=[], help="folder of bpb_*.json results (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=None, help="scan only the first documents (testing)")
    ap.add_argument("--mix-runs", default="", help="comma-separated CPT runs whose mixes to rebuild and check")
    ap.add_argument("--corpus-dir", default=None, help="corpus folder (data/train, data/validation, stats.json)")
    ap.add_argument("--hf-user", default=None, help="Hub namespace of the mix cache and tokenizers")
    a = ap.parse_args(argv)

    sets = load_sets(a.evalsets)
    si = sets[SCANNED]
    ids = [x["id"] for x in si]
    for d in DERIVED:
        if d in sets and [x["id"] for x in sets[d]] != ids:
            raise ValueError(f"{d} is not the same paragraphs as {SCANNED}")
    index = WindowIndex([x["text"] for x in si])
    docs = iter_parquet_texts(a.corpus, max_docs=a.max_docs)
    res = scan(index, docs, workers=a.workers)
    overlap = overlap_summary(ids, res["per_text"])
    clean_mask = np.array([not p["matched"] for p in res["per_text"]])
    clean = {SCANNED: clean_mask} | {d: clean_mask for d in DERIVED if d in sets}

    results = {}
    for d in a.bpb_dir:
        for f in sorted(Path(d).glob("bpb_*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            if "error" not in r:
                results.setdefault(r["model"], r)  # first folder wins (phase4/bpb repeats the Gemma result)
    scores = {m: subset_bpb(r, clean) for m, r in results.items()}
    pairs = clean_pairs(results, DEFAULT_PAIRS, clean)
    summary = {"n": index.n, "train_documents": res["documents"], "corpus": a.corpus, "overlap": overlap}
    leaks = mix_leaks(a, index, ids, Path(a.out) / "mixwork") if a.mix_runs else {}
    if leaks:
        summary["stream_leaks"] = leaks

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlap.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "clean_bpb.json").write_text(json.dumps({"scores": scores, "pairs": pairs}, indent=1), encoding="utf-8")
    (out / "report.md").write_text(report_md(summary, scores, pairs, leaks), encoding="utf-8")
    print(
        f"[contamination] {overlap['contaminated']} of {overlap['texts']} {SCANNED} paragraphs share a window "
        f"with {res['documents']:,} train documents; report in {out / 'report.md'}"
    )
    return {"summary": summary, "scores": scores, "pairs": pairs}


def mix_leaks(a, index: WindowIndex, ids: list[str], work: Path) -> dict:
    """stream_leak for each run in --mix-runs, with the real tokenizer, checked against the Hub mix meta."""
    from huggingface_hub import hf_hub_download

    from sfm.finetune.cpt import load_tokenizer
    from sfm.finetune.cpt_run import extension_tokens, load_runs, mix_config, tokenizer_name

    runs = load_runs()
    base = runs["base_model"]
    tok = load_tokenizer(base, None)
    out = {}
    for name in [n.strip() for n in a.mix_runs.split(",") if n.strip()]:
        spec_run = runs["runs"][name]
        new = extension_tokens(spec_run, runs, tok, a.hf_user, None)
        print(f"[contamination] rebuilding the {name} mix", flush=True)
        lk = stream_leak(spec_run, base, tok, new, Path(a.corpus_dir), Path(a.evalsets), work, index, ids)
        mid = mix_config(spec_run).mix_id(tokenizer_name(base, new))
        hub = json.loads(
            Path(hf_hub_download(f"{a.hf_user}/sfm-cpt-data", f"mix/{mid}/meta.json", repo_type="dataset")).read_text(
                encoding="utf-8"
            )
        )
        lk |= {"mix_id": mid, "reproduced": same_streams(lk["meta"], hub)}
        out[name] = lk
        shutil.rmtree(work / "mix" / mid, ignore_errors=True)  # blocks are not needed, only the counts
    return out


if __name__ == "__main__":
    main()
