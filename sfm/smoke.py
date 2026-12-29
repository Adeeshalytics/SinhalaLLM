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


def stage_cpt(workdir: Path) -> dict:
    """Phase 4: data mix, stability check, LoRA CPT of a tiny Gemma 3 (interrupted + resumed), BPB, report."""
    import importlib.util

    if not all(importlib.util.find_spec(m) for m in ("torch", "peft", "accelerate", "tokenizers")):
        return {"skipped": "torch, peft, accelerate or tokenizers not installed"}
    from sfm.decontam import Decontaminator
    from sfm.eval import bpb
    from sfm.eval.sets import load_sets
    from sfm.finetune import cpt_report
    from sfm.finetune.cpt import CPTConfig, stability_check, train_cpt
    from sfm.finetune.cpt_data import MixConfig, build_mix, validation_sets
    from sfm.romanize import make_romanized
    from sfm.tokenizer import iter_parquet_texts

    corpus = workdir / "corpus" / "data"
    train = list(iter_parquet_texts(str(corpus / "train" / "*.parquet")))
    valid = list(iter_parquet_texts(str(corpus / "validation" / "*.parquet"))) or train[:5]
    english = [
        (f"en{i}", f"{s} Number {i} of the English sample.") for i, s in enumerate(fixtures.ENGLISH_SENTENCES * 40)
    ]
    tok = fixtures.tiny_hf_tokenizer([t for _, t in train] + [make_romanized(t, 0) for _, t in train[:20]])
    evalsets = load_sets(workdir / "evalsets")
    dc = Decontaminator([x["text"] for rows in evalsets.values() for x in rows])
    meta = build_mix(
        train,
        english,
        lambda t: tok.encode(t, add_special_tokens=False),
        tok.bos_token_id,
        tok.eos_token_id,
        MixConfig(total_tokens=20_000, block_size=64),
        workdir / "cpt_mix",
        decontam=dc,
        log_every=0,
    )
    assert meta["blocks"] > 0, meta
    val = validation_sets(valid, english[:10], n=4)
    cfg = CPTConfig(
        base_model="unused",
        lora_r=4,
        lora_alpha=8,
        batch_size=2,
        grad_accum=2,
        max_steps=10,
        eval_every=5,
        logging_steps=1,
        warmup_steps=2,
        lr=5e-3,
        ckpt_minutes=0,
        attn_implementation=None,
    )
    stab = stability_check(
        cfg, workdir / "cpt_mix", workdir / "cpt_stab", steps=6, tokenizer=tok, model=fixtures.tiny_gemma3(len(tok))
    )
    assert stab["passed"], stab["failures"]
    base = fixtures.tiny_gemma3(len(tok))
    base.save_pretrained(workdir / "cpt_base")
    tok.save_pretrained(workdir / "cpt_base")
    run = workdir / "cpt_run"
    first = train_cpt(cfg, workdir / "cpt_mix", run, tokenizer=tok, model=base, val_sets=val, stop_at_step=4)
    assert not first["finished"] and first["step"] == 4
    res = train_cpt(cfg, workdir / "cpt_mix", run, tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)), val_sets=val)
    assert res["finished"], res
    specs = {
        "models": [
            {"name": "smoke-base", "repo_id": str(workdir / "cpt_base"), "dtype": "float32"},
            {
                "name": "smoke-cpt",
                "repo_id": str(workdir / "cpt_base"),
                "dtype": "float32",
                "adapter": res["final_dir"],
            },
        ]
    }
    (workdir / "cpt_models.json").write_text(json.dumps(specs), encoding="utf-8")
    bpb_dir = workdir / "cpt_results" / "bpb"
    out = bpb.main(
        ["--models", str(workdir / "cpt_models.json"), "--evalsets", str(workdir / "evalsets"), "--out", str(bpb_dir)]
    )
    assert all("error" not in r for r in out), out
    comps = cpt_report.main(
        ["--bpb-dir", str(bpb_dir), "--base", "smoke-base", "--runs", "smoke-cpt", "--log", str(run / "log.jsonl")]
        + ["--out", str(workdir / "cpt_results")]
    )
    return {
        "mix_tokens": meta["tokens"],
        "removed": meta["removed"],
        "stability": {"passed": stab["passed"], "tokens_per_second": stab["tokens_per_second"]},
        "steps": res["step"],
        "sinhala_delta_bpb": comps["smoke-cpt"]["sinhala"]["delta"],
    }


def stage_sft(workdir: Path) -> dict:
    """Phase 5: instruction data, LoRA SFT (stopped and resumed), merge, answer BPB, samples, report."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sfm.decontam import Decontaminator
    from sfm.eval.sets import load_sets
    from sfm.finetune import sft, sft_data, sft_report
    from sfm.finetune.cpt import train_cpt

    rows = fixtures.instruction_rows(n_sinhala=40, n_english=8)
    tok = fixtures.tiny_chat_tokenizer([r["prompt"] + " " + r["answer"] for r in rows] * 2)
    evalsets = load_sets(workdir / "evalsets")
    dc = Decontaminator([x["text"] for rs in evalsets.values() for x in rs])
    data = workdir / "sft_data"
    cfg_data = sft_data.SFTDataConfig(heldout_sinhala=6, block_size=256)
    ids = sft_data.special_ids(tok)
    meta = sft_data.build_sft_data(rows, lambda t: tok.encode(t, add_special_tokens=False), ids, cfg_data, data, dc)
    assert meta["blocks"] > 0 and meta["answer_tokens"] > 0, meta
    base = workdir / "sft_base"
    fixtures.tiny_gemma3(len(tok)).save_pretrained(base)
    tok.save_pretrained(base)
    train = {"epochs": 2, "lora_r": 4, "lora_alpha": 8, "lr": 5e-3, "warmup_steps": 1, "grad_accum": 2}
    cfg = sft.sft_config(train, str(base), meta["blocks"])
    cfg.ckpt_minutes, cfg.attn_implementation, cfg.logging_steps = 0, None, 1
    run = workdir / "sft_run"
    first = train_cpt(cfg, data, run, tokenizer=tok, stop_at_step=2)
    assert not first["finished"] and first["step"] == 2, first
    res = train_cpt(cfg, data, run, tokenizer=tok)
    assert res["finished"], res
    merged = sft.merge_adapter(str(base), res["final_dir"], workdir / "sft_merged", chat=True)
    held = sft_data.load_heldout(data / "heldout.jsonl")
    check = sft.merge_check(str(base), res["final_dir"], merged, [r["prompt"] for r in held["sinhala"][:2]])
    assert check["max_abs_logit_diff"] < 1e-3 * max(1.0, check["max_abs_logit"]), check
    out = workdir / "sft_results" / "sft-main"
    out.mkdir(parents=True, exist_ok=True)
    prompts = [{"kind": "sinhala", "prompt": held["sinhala"][0]["prompt"]}, {"kind": "english", "prompt": "Hi?"}]
    scores, answers = {}, {}
    for name, path in (("cpt-main", base), ("sft-main", merged)):
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        mtok = AutoTokenizer.from_pretrained(merged)
        scores[name] = {s: sft.answer_bpb(model, mtok, rs) for s, rs in held.items()}
        answers[name] = sft.generate(model, mtok, [p["prompt"] for p in prompts], max_new_tokens=8)
    (out / "answer_bpb.json").write_text(json.dumps({"models": scores}), encoding="utf-8")
    (out / "samples.json").write_text(json.dumps({"prompts": prompts, "answers": answers}), encoding="utf-8")
    summary = sft_report.build(workdir / "sft_results", workdir / "sft_results" / "summary", chart=True)
    deltas = {r["set"]: r["delta"] for r in summary["comparisons"] if r["measures"] == "SFT on the CPT model"}
    assert set(deltas) == set(held), deltas
    return {
        "examples": meta["train_examples"],
        "blocks": meta["blocks"],
        "steps": res["step"],
        "merge_max_logit_diff": check["max_abs_logit_diff"],
        "answer_bpb_delta": deltas,
    }


def stage_eval(workdir: Path) -> dict:
    """Phase 6: real Romanized sets from a fake CSV, multiple-choice scoring (tiny Gemma 3), the report."""
    import csv
    import importlib.util
    import random

    from sfm.eval import realrom
    from sfm.eval import run as er

    texts = [d["text"] for d in fixtures.read_jsonl(workdir / "fixture.jsonl") if d["kind"] == "clean_si"]
    words = " ".join(texts).split()
    rows = []
    for i in range(40):
        si = " ".join(random.Random(i).sample(words, 14))
        rows.append([f"mama ada gedara giya kiyala number {i} liyanawa", si, ""])
    path = workdir / "realrom.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["RomanizedSinhala", "Sinhala", ""], *rows])
    corpus = [("doc", texts[0])]
    m = realrom.build(path, workdir / "realrom", corpus, n=10)
    result = {"realrom_sets": {k: v["n"] for k, v in m["sets"].items()}}
    if importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"):
        from sfm.eval import mc

        def enc(t: str) -> list[int]:
            return [3 + (ord(c) % 60) for c in t]

        items = [
            {"id": f"s/{i}", "answer": i % 4, "context": texts[i][:300], "choices": words[4 * i : 4 * i + 4]}
            for i in range(6)
        ]
        res = mc.score_items(fixtures.tiny_gemma3(64), enc, items, prefix_id=2, max_len=128, method="auto")
        assert res["method"] == "cache", res["method_check"]
        for name in ("gemma-3-1b-pt", "cpt-main"):
            out = workdir / "results" / "phase6" / "mc" / name / "belebele_sin_Sinh.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"model": name, "task": "belebele_sin_Sinh", **res}), encoding="utf-8")
        summary = er.report(workdir / "results")
        assert summary["mc"]["belebele_sin_Sinh"]["pairs"][0]["delta"] == 0.0
        result["mc_method"] = res["method"]
    return result


STAGES = [
    ("fixture", stage_fixture),
    ("corpus", stage_corpus),
    ("tokenizers", stage_tokenizers),
    ("gpt", stage_gpt),
    ("cpt", stage_cpt),
    ("sft", stage_sft),
    ("eval", stage_eval),
]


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
        # Trainer objects sit in reference cycles that keep the memory-mapped block files open, and
        # Windows cannot delete an open file: collect them before the temp folder is removed.
        import gc

        gc.collect()
    print("[smoke] all stages passed")


if __name__ == "__main__":
    main()
