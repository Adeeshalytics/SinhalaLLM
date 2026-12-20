"""End-to-end smoke test on the synthetic fixture (CPU, seconds).

Each phase extends this with its own stage, so `make smoke` always exercises the
whole pipeline built so far. Phase 0: fixture generation + basic statistics.

    python -m sfm.smoke [--workdir DIR]
"""

from __future__ import annotations

import argparse
import collections
import json
import tempfile
import unicodedata
from pathlib import Path

from sfm import fixtures
from sfm.env import device_report
from sfm.sinhala import sinhala_letter_ratio


def stage_fixture(workdir: Path) -> dict:
    docs = fixtures.make_corpus(n_clean=60, seed=0)
    path = fixtures.write_jsonl(workdir / "fixture.jsonl", docs)
    again = fixtures.read_jsonl(path)
    assert again == docs, "fixture round-trip through JSONL changed the data"
    kinds = collections.Counter(d["kind"] for d in docs)
    missing = set(fixtures.KINDS) - set(kinds)
    assert not missing, f"fixture missing kinds: {missing}"
    n_bytes = sum(len(d["text"].encode("utf-8")) for d in docs)
    non_nfc = sum(unicodedata.normalize("NFC", d["text"]) != d["text"] for d in docs)
    clean_ratio = min(sinhala_letter_ratio(d["text"]) for d in docs if d["kind"] == "clean_si")
    assert clean_ratio > 0.99, clean_ratio
    return {"docs": len(docs), "bytes": n_bytes, "non_nfc_docs": non_nfc, "kinds": dict(sorted(kinds.items()))}


def stage_corpus(workdir: Path) -> dict:
    """Phase 1: full corpus build on the fixture (local source, fixture benchmark text)."""
    from sfm.data_build import BuildConfig, build

    docs = fixtures.read_jsonl(workdir / "fixture.jsonl")
    src = [{"name": "fixture", "type": "local", "path": str(workdir / "fixture.jsonl"), "enabled": True}]
    bench = [docs[0]["text"][:120]]  # pretend the first document is benchmark text
    cfg = BuildConfig(out_dir=str(workdir / "corpus"), boilerplate_min_docs=3)
    stats = build(src, cfg, bench)
    assert stats["funnel"]["after_decontam"]["docs"] > 0
    for chart in ("size_by_source", "script_mix", "doc_length", "filter_funnel"):
        assert (workdir / "corpus" / "charts" / f"{chart}.png").exists()
    return {
        "kept_docs": stats["funnel"]["after_decontam"]["docs"],
        "removed": {k: v["docs"] for k, v in stats["removed"].items()},
    }


def stage_tokenizers(workdir: Path) -> dict:
    """Phase 2: eval sets, tiny SentencePiece models, efficiency eval, BPB with a tiny random GPT-2."""
    import importlib.util

    from sfm.eval import tokenizer_eval
    from sfm.eval.sets import build_sets, load_sets, write_sets
    from sfm.tokenizer import SPConfig, SPTok, iter_parquet_texts, train_sentencepiece, training_lines

    train = list(iter_parquet_texts(str(workdir / "corpus" / "data" / "train" / "*.parquet")))
    sets = build_sets(
        train[:40], [("en", "An English paragraph about buses and the weather today. " * 5)], n=20, min_chars=100
    )
    write_sets(sets, workdir / "evalsets")
    sets = load_sets(workdir / "evalsets")
    toks = {}
    for mt in ("bpe", "unigram"):
        cfg = SPConfig(model_type=mt, vocab_size=500, hard_vocab_limit=False, num_threads=1)
        toks[mt] = SPTok(
            train_sentencepiece(training_lines(train[40:], romanized_share=0.15), workdir / "tok" / mt, cfg)
        )
    rows = tokenizer_eval.run(toks, sets)
    assert all(r["roundtrip"] == 1.0 for r in rows), "tokenizer round-trip failed"
    result = {
        "sets": {k: len(v) for k, v in sets.items()},
        "tok_per_word": {f"{r['tokenizer']}/{r['set']}": round(r["tokens_per_word"], 2) for r in rows},
    }
    if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        import torch
        import transformers

        from sfm.eval.bpb import score_texts

        torch.manual_seed(0)
        tok = toks["bpe"]
        cfg = transformers.GPT2Config(vocab_size=tok.vocab_size, n_positions=128, n_embd=32, n_layer=1, n_head=2)
        model = transformers.GPT2LMHeadModel(cfg)
        r = score_texts(model, tok.encode, [x["text"] for x in sets["sinhala"]], tok.bos_id, max_len=128, stride=64)
        assert r["finite"] and r["bpb"] > 0
        result["random_gpt2_bpb_sinhala"] = round(r["bpb"], 3)
    return result


def stage_gpt(workdir: Path) -> dict:
    """Phase 3: tokenize the fixture corpus, train a tiny SinhalaGPT, resume it, export, sample, score."""
    import importlib.util

    if not importlib.util.find_spec("torch"):
        return {"skipped": "torch not installed"}
    from sfm.eval.models import load_causal_lm
    from sfm.gpt import data
    from sfm.gpt.generate import complete
    from sfm.gpt.train import TrainConfig, train

    tok_spec = f"sp:{workdir / 'tok' / 'bpe.model'}"
    corpus = str(workdir / "corpus" / "data" / "{split}" / "*.parquet")
    meta = data.main(["--corpus", corpus, "--tokenizer", tok_spec, "--out", str(workdir / "tokens")])
    cfg = TrainConfig(
        preset="tiny",
        model_overrides={"ctx_len": 64},
        batch_size=4,
        grad_accum=1,
        max_tokens=30 * 4 * 64,
        warmup_steps=3,
        eval_every=10,
        eval_windows=4,
        lr=3e-3,
    )
    first = train(
        cfg, workdir / "tokens", workdir / "gpt", max_minutes=10, tokenizer_spec=tok_spec, device="cpu", stop_at_step=15
    )
    res = train(cfg, workdir / "tokens", workdir / "gpt", max_minutes=10, tokenizer_spec=tok_spec, device="cpu")
    assert not first["finished"] and res["finished"] and res["sessions"] == 2, res
    model, tok, info = load_causal_lm(
        {"name": "smoke-gpt", "kind": "sfm-gpt", "repo_id": str(workdir / "gpt" / "final")}
    )
    sample = complete(model, tok, "ශ්‍රී ලංකාව", max_new_tokens=10, seed=0)
    return {
        "train_tokens": meta["splits"]["train"]["tokens"],
        "steps": res["step"],
        "val_loss": round(res["best_val_loss"], 3),
        "params": info["params"],
        "sample_chars": len(sample),
    }


STAGES = [("fixture", stage_fixture), ("corpus", stage_corpus), ("tokenizers", stage_tokenizers), ("gpt", stage_gpt)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", default=None, help="keep outputs here (default: temp dir)")
    a = p.parse_args(argv)
    print("env:", json.dumps(device_report()))
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(a.workdir or tmp)
        workdir.mkdir(parents=True, exist_ok=True)
        for name, fn in STAGES:
            result = fn(workdir)
            print(f"[smoke] {name}: OK {json.dumps(result, ensure_ascii=False)}")
    print("[smoke] all stages passed")


if __name__ == "__main__":
    main()
