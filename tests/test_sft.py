"""Phase 5: instruction data (CPU, no torch) and SFT training, merge and scoring (torch, tiny model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sfm import fixtures
from sfm.finetune import sft_data
from sfm.finetune.sft_data import IGNORE, SFTDataConfig

IDS = {"bos": 2, "sot": 105, "eot": 106, "pad": 0}


def char_encode(text: str) -> list[int]:
    """A stand-in tokenizer: one id per character, above the special ids."""
    return [200 + (ord(c) % 5000) for c in text]


class FakeDC:
    def __init__(self, bad: str):
        self.bad = bad

    def matches(self, text: str) -> bool:
        return self.bad in text


def test_clean_drops_empty_duplicates_and_caps_repeated_prompts():
    rows = fixtures.instruction_rows()
    out, removed = sft_data.clean(rows, max_per_prompt=3)
    assert removed["empty"] == 1 and removed["duplicate_pair"] == 1 and removed["prompt_cap"] == 3
    prompts = [r["prompt"] for r in out]
    assert max(prompts.count(p) for p in prompts) == 3
    assert all(r["answer"] == r["answer"].strip() and r["answer"] for r in out)


def test_heldout_split_keeps_whole_prompts_and_aya_test_rows():
    rows, _ = sft_data.clean(fixtures.instruction_rows(), 3)
    train, held = sft_data.split_heldout(rows, n=10, seed=1)
    held_si = [r for r in held if r["lang"] == "sinhala"]
    assert 10 <= len(held_si) <= 12  # whole prompts: may pass n by the answers of the last prompt
    assert not {r["prompt"] for r in held} & {r["prompt"] for r in train}
    assert all(r["source"] == "aya-test" for r in held if r["lang"] == "english")
    assert all(r["source"] == "aya-train" for r in train)
    shared = [{"prompt": "same", "answer": "a", "lang": "english", "source": s} for s in ("aya-train", "aya-test")]
    tr, he = sft_data.split_heldout(rows + shared, n=10, seed=1)
    assert "same" in {r["prompt"] for r in he} and "same" not in {r["prompt"] for r in tr}
    again = sft_data.split_heldout(rows, n=10, seed=1)
    assert again == (train, held)  # deterministic


def test_encode_example_masks_the_prompt_and_trains_the_end_of_turn():
    x, y, n_prompt = sft_data.encode_example(char_encode, IDS, "ab", "xyz")
    assert x[:2] == [IDS["bos"], IDS["sot"]] and x.count(IDS["sot"]) == 2
    assert all(v == IGNORE for v in y[:n_prompt])
    answer = [v for v in y if v != IGNORE]
    assert answer == char_encode("xyz") + [IDS["eot"]]
    assert y[-1] == IGNORE  # the newline after the turn is not trained
    assert len(x) == len(y)


def test_pack_fills_blocks_pads_and_drops_long_examples():
    ex = [([1] * 4, [1] * 4), ([2] * 5, [2] * 5), ([3] * 20, [3] * 20), ([4] * 3, [-100] * 3)]
    X, Y, dropped = sft_data.pack(ex, block=10, pad_id=0)
    assert dropped == 1 and X.shape == (2, 10)
    assert X[0].tolist() == [1] * 4 + [2] * 5 + [0]
    assert Y[0, -1] == IGNORE and X[1, :3].tolist() == [4] * 3 and (Y[1] == IGNORE).all()


def test_build_sft_data_end_to_end(tmp_path):
    rows = fixtures.instruction_rows(n_sinhala=80)
    bad = rows[5]["answer"][:20]
    cfg = SFTDataConfig(heldout_sinhala=10, romanized_share=0.3, mixed_share=0.2, block_size=512)
    meta = sft_data.build_sft_data(rows, char_encode, IDS, cfg, tmp_path, decontam=FakeDC(bad))
    assert meta["removed"]["decontam_train"] + meta["removed"]["decontam_heldout"] >= 1
    X, Y = np.load(tmp_path / "blocks.npy"), np.load(tmp_path / "labels.npy")
    assert X.shape == Y.shape == (meta["blocks"], 512)
    assert meta["answer_tokens"] == int((Y != IGNORE).sum()) > 0
    te = meta["train_examples"]
    assert te["romanized"] > 0 and te["mixed"] > 0 and te["english"] > 0
    held = sft_data.load_heldout(tmp_path / "heldout.jsonl")
    assert set(held) == {"sinhala", "romanized", "mixed", "english"}
    assert len(held["romanized"]) == len(held["mixed"]) == len(held["sinhala"])
    assert all(any(c.isascii() and c.isalpha() for c in r["prompt"]) for r in held["romanized"])
    assert not any(bad in r["answer"] for rs in held.values() for r in rs)
    again = tmp_path / "again"
    sft_data.build_sft_data(rows, char_encode, IDS, cfg, again, decontam=FakeDC(bad))
    assert (np.load(again / "blocks.npy") == X).all()  # deterministic
    assert json.loads((again / "meta.json").read_text(encoding="utf-8")) == meta


def test_special_ids_need_single_turn_tokens():
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    tok = fixtures.tiny_chat_tokenizer(["abc def"] * 10)
    ids = sft_data.special_ids(tok)
    assert ids["bos"] == 2 and ids["pad"] == 0 and ids["sot"] != ids["eot"]
    assert tok.encode(sft_data.chat_prompt("abc"), add_special_tokens=False)[0] == ids["sot"]
    with pytest.raises(ValueError, match="start_of_turn"):
        sft_data.special_ids(fixtures.tiny_hf_tokenizer(["abc def"] * 10))


# ---------------------------------------------------------------- torch: training, merge, scoring


@pytest.fixture
def tiny_sft(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    rows = fixtures.instruction_rows(n_sinhala=40, n_english=8)
    tok = fixtures.tiny_chat_tokenizer([r["prompt"] + " " + r["answer"] for r in rows] * 2)
    base = fixtures.tiny_gemma3(len(tok))
    base.save_pretrained(tmp_path / "base")
    tok.save_pretrained(tmp_path / "base")
    ids = sft_data.special_ids(tok)
    cfg = SFTDataConfig(heldout_sinhala=6, block_size=256)
    meta = sft_data.build_sft_data(rows, lambda t: tok.encode(t, add_special_tokens=False), ids, cfg, tmp_path / "data")
    return tmp_path, tok, meta


@pytest.mark.torch
def test_block_dataset_uses_the_answer_labels(tiny_sft):
    from sfm.finetune.cpt import BlockDataset

    tmp, _, _ = tiny_sft
    item = BlockDataset(tmp / "data")[0]
    y = item["labels"]
    assert (y == IGNORE).any() and (y != IGNORE).any()
    keep = y != IGNORE
    assert (item["input_ids"][keep] == y[keep]).all()


@pytest.mark.torch
def test_sft_trains_merges_and_scores(tiny_sft):
    import torch

    from sfm.finetune import sft
    from sfm.finetune.cpt import train_cpt

    tmp, tok, meta = tiny_sft
    train = {"epochs": 3, "lora_r": 4, "lora_alpha": 8, "lr": 5e-3, "warmup_steps": 1, "grad_accum": 1}
    cfg = sft.sft_config(train, str(tmp / "base"), meta["blocks"])
    assert cfg.max_steps == meta["blocks"] * 3
    cfg.ckpt_minutes, cfg.attn_implementation, cfg.logging_steps = 0, None, 1
    res = train_cpt(cfg, tmp / "data", tmp / "run", tokenizer=tok)
    assert res["finished"], res

    held = sft_data.load_heldout(tmp / "data" / "heldout.jsonl")
    from transformers import AutoModelForCausalLM

    before = AutoModelForCausalLM.from_pretrained(tmp / "base", dtype=torch.float32)
    train_rows = [{"prompt": "x " + r["prompt"], "answer": r["answer"]} for r in held["sinhala"]]
    a0 = sft.answer_bpb(before, tok, train_rows)
    assert a0["finite"] and a0["texts"] == len(train_rows) and len(a0["per_text_nll"]) == len(train_rows)

    merged = sft.merge_adapter(str(tmp / "base"), res["final_dir"], tmp / "merged", chat=True)
    check = sft.merge_check(str(tmp / "base"), res["final_dir"], merged, [r["prompt"] for r in held["sinhala"][:3]])
    assert check["max_abs_logit_diff"] < 1e-3 * max(1.0, check["max_abs_logit"]), check
    m = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32)
    assert next(m.parameters()).dtype == torch.float32
    from transformers import AutoTokenizer

    mtok = AutoTokenizer.from_pretrained(merged)
    chat = mtok.apply_chat_template([{"role": "user", "content": "abc"}], tokenize=False, add_generation_prompt=True)
    assert chat == "<bos>" + sft_data.chat_prompt("abc")
    a1 = sft.answer_bpb(m, mtok, held["sinhala"])
    assert a1["finite"]
    seen = []
    real_generate = m.generate

    def spy(**kw):
        seen.append(kw)
        return real_generate(**kw)

    m.generate = spy
    outs = sft.generate(m, mtok, ["abc", held["sinhala"][0]["prompt"]], max_new_tokens=5)
    assert len(outs) == 2 and all(isinstance(o, str) for o in outs)
    # one prompt per call, never padded: padded rows came out garbled on the Kaggle GPU (DECISIONS.md #76)
    assert len(seen) == 2 and all(kw["input_ids"].shape[0] == 1 for kw in seen)
    assert all(bool(kw["attention_mask"].all()) for kw in seen)


def test_write_samples(tmp_path):
    from sfm.finetune.sft import write_samples

    prompts = [{"kind": "sinhala", "prompt": "a?"}, {"kind": "english", "prompt": "b?"}]
    write_samples(tmp_path / "s.md", prompts, {"m1": ["x", ""], "m2": ["y\nz", "w"]})
    md = (tmp_path / "s.md").read_text(encoding="utf-8")
    assert "## 2. [english] b?" in md and "(empty)" in md and "y  \nz" in md


@pytest.mark.torch
def test_answer_bpb_matches_a_direct_computation(tiny_sft):
    import math

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    from sfm.finetune import sft

    tmp, tok, _ = tiny_sft
    model = AutoModelForCausalLM.from_pretrained(tmp / "base", dtype=torch.float32)
    rows = sft_data.load_heldout(tmp / "data" / "heldout.jsonl")["sinhala"][:5]
    got = sft.answer_bpb(model, tok, rows, token_budget=64)  # small budget: several batches, padding
    ids = sft_data.special_ids(tok)
    total = 0.0
    for r, nll in zip(rows, got["per_text_nll"], strict=True):
        x, _, n_prompt = sft_data.encode_example(
            lambda t: tok.encode(t, add_special_tokens=False), ids, r["prompt"], r["answer"]
        )
        n_answer = len(tok.encode(r["answer"], add_special_tokens=False))
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([x])).logits[0]
        want = F.cross_entropy(
            logits[n_prompt - 1 : n_prompt - 1 + n_answer],
            torch.tensor(x[n_prompt : n_prompt + n_answer]),
            reduction="sum",
        ).item()
        assert nll == pytest.approx(want, rel=1e-4)
        total += want
    nbytes = sum(len(r["answer"].encode("utf-8")) for r in rows)
    assert got["bpb"] == pytest.approx(total / (math.log(2) * nbytes), rel=1e-4)


# ---------------------------------------------------------------- run driver and report (CPU)


class StubTok:
    """Character-level stand-in for the Gemma tokenizer (ids as in IDS)."""

    bos_token_id, eos_token_id, pad_token_id, unk_token_id = 2, 1, 0, 3

    def encode(self, text, add_special_tokens=True):
        return ([2] if add_special_tokens else []) + char_encode(text)

    def convert_tokens_to_ids(self, t):
        return {"<start_of_turn>": 105, "<end_of_turn>": 106}.get(t, 3)


def _aya_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    lang = {"sinhala": "Sinhala", "english": "English"}
    cols = {
        "inputs": [r["prompt"] for r in rows],
        "targets": [r["answer"] for r in rows],
        "language": [lang[r["lang"]] for r in rows],
    }
    pq.write_table(pa.table(cols), path)


def test_data_id_and_start_models():
    from sfm.finetune import sft_run

    runs = sft_run.load_runs()
    assert sft_run.data_id(runs, "t") == sft_run.data_id(runs, "t") != sft_run.data_id(runs, "u")
    other = json.loads(json.dumps(runs))
    other["data"]["romanized_share"] = 0.2
    assert sft_run.data_id(other, "t") != sft_run.data_id(runs, "t")
    main, gem = runs["runs"]["sft-main"], runs["runs"]["sft-gemma"]
    assert sft_run.start_name(main, runs) == "cpt-main" and sft_run.start_name(gem, runs) == runs["base_name"]
    assert sft_run.start_repo(main, runs, "u") == "u/sfm-gemma3-1b-si"
    assert sft_run.start_repo(gem, runs, "u") == "google/gemma-3-1b-pt"
    cfg = sft_run.data_config(runs)
    assert cfg.heldout_sinhala == runs["data"]["heldout_sinhala"] and cfg.block_size == 1024


def test_prepare_data_from_aya_files(tmp_path, monkeypatch):
    import huggingface_hub

    from sfm.finetune import sft_run

    rows = fixtures.instruction_rows(n_sinhala=50)
    train_rows = [r for r in rows if r["source"] == "aya-train"]
    _aya_parquet(tmp_path / "train-00000-of-00001.parquet", train_rows)
    _aya_parquet(tmp_path / "test-00000-of-00001.parquet", [r for r in rows if r["source"] == "aya-test"])
    seen = []

    def fake_download(repo, f, repo_type=None, revision=None, token=None):
        seen.append((repo, revision))
        return str(tmp_path / Path(f).name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(sft_run, "decontaminator", lambda evalsets, token: FakeDC("@@never@@"))
    runs = sft_run.load_runs()
    runs["data"] |= {"heldout_sinhala": 8, "block_size": 512}
    data, meta = sft_run.prepare_data(runs, StubTok(), tmp_path / "big", tmp_path, None, None)
    assert seen and all(r == (runs["data"]["aya_repo"], runs["data"]["aya_revision"]) for r in seen)
    assert meta["data_id"] == sft_run.data_id(runs, runs["base_model"]) and meta["blocks"] > 0
    assert meta["heldout_examples"]["english"] == sum(r["source"] == "aya-test" for r in rows)
    again, meta2 = sft_run.prepare_data(runs, StubTok(), tmp_path / "big", tmp_path, None, None)
    assert again == data and meta2 == meta and len(seen) == 2  # second call reads the local copy


def test_run_parallel_checks_its_arguments(tmp_path):
    from sfm.env import Deadline
    from sfm.finetune import sft_run

    with pytest.raises(ValueError):
        sft_run.run_parallel(["sft-main", "sft-main"], "u", None, tmp_path, Deadline(60), n_gpus=2)
    with pytest.raises(ValueError):
        sft_run.run_parallel(["sft-main", "nope"], "u", None, tmp_path, Deadline(60), n_gpus=2)
    with pytest.raises(RuntimeError, match="T4 x2"):
        sft_run.run_parallel(["sft-main", "sft-gemma"], "u", None, tmp_path, Deadline(60), n_gpus=1)


def test_run_parallel_runs_one_child_per_gpu(tmp_path, monkeypatch, capsys):
    import sys

    from sfm.env import Deadline
    from sfm.finetune import sft_run

    child = (
        "import json, os, sys; print('child on gpu', os.environ['CUDA_VISIBLE_DEVICES']); "
        "json.dump({'finished': True, 'gpu': os.environ['CUDA_VISIBLE_DEVICES']}, open(sys.argv[1], 'w'))"
    )
    cmd = sft_run.child_command("sft-main", tmp_path, 12.34, tmp_path / "s.json")
    assert cmd[1:3] == ["-m", "sfm.finetune.sft_run"] and "12.3" in cmd
    monkeypatch.setattr(sft_run, "child_command", lambda n, w, m, s: [sys.executable, "-c", child, str(s)])
    monkeypatch.setattr(sft_run, "_prefetch", lambda *a, **k: None)
    out = sft_run.run_parallel(["sft-main", "sft-gemma"], "u", "secret-value", tmp_path, Deadline(60), n_gpus=2)
    assert out == {"sft-main": {"finished": True, "gpu": "0"}, "sft-gemma": {"finished": True, "gpu": "1"}}
    printed = capsys.readouterr().out
    assert "[sft-gemma] child on gpu 1" in printed and "secret-value" not in printed


def _answers(rng, n, scale):
    nll = [float(x) for x in rng.uniform(5, 15, size=n) * scale]
    return {"bpb": 0.0, "texts": n, "per_text_nll": nll, "per_text_bytes": [20] * n}


def _fake_results(root):
    rng = np.random.default_rng(0)
    scales = {"gemma-3-1b-pt": 1.0, "sft-gemma": 0.7, "cpt-main": 0.8, "sft-main": 0.5}
    for run, start in (("sft-main", "cpt-main"), ("sft-gemma", "gemma-3-1b-pt")):
        d = root / run
        d.mkdir(parents=True)
        models = {}
        for m in (start, run):
            models[m] = {}
            for s in ("sinhala", "romanized", "mixed", "english"):
                r = _answers(np.random.default_rng(len(s)), 30, scales[m])
                r["bpb"] = sum(r["per_text_nll"]) / (np.log(2) * sum(r["per_text_bytes"]))
                models[m][s] = r
        (d / "answer_bpb.json").write_text(json.dumps({"models": models}), encoding="utf-8")
        prompts = [{"kind": "sinhala", "prompt": "a?"}, {"kind": "english", "prompt": "b?"}]
        samples = {"prompts": prompts, "answers": {start: ["x", "y"], run: ["z", "w"]}}
        (d / "samples.json").write_text(json.dumps(samples), encoding="utf-8")
        comp = {
            "base": start,
            "runs": {
                run: {
                    "sinhala": {
                        "a": 0.5,
                        "b": 0.52,
                        "delta": 0.02,
                        "ci": [0.01, 0.03],
                        "rel_delta": 0.04,
                        "n": 10,
                        "n_boot": 2000,
                    }
                }
            },
        }
        (d / "comparison.json").write_text(json.dumps(comp), encoding="utf-8")
    del rng


def test_sft_report_builds_tables_samples_and_chart(tmp_path):
    from sfm.finetune import sft_report

    _fake_results(tmp_path / "phase5")
    s = sft_report.build(tmp_path / "phase5", tmp_path / "out")
    assert set(s["answer_bpb"]) == {"gemma-3-1b-pt", "cpt-main", "sft-gemma", "sft-main"}
    cpt_after = [r for r in s["comparisons"] if r["measures"] == "CPT, after SFT"]
    assert len(cpt_after) == 4 and all(r["delta"] < 0 and r["ci_excludes_zero"] for r in cpt_after)
    assert {r["run"] for r in s["test_sets"]} == {"sft-main", "sft-gemma"}
    md = (tmp_path / "out" / "tables.md").read_text(encoding="utf-8")
    assert "| CPT, after SFT | sft-gemma | sft-main | sinhala |" in md
    samples = (tmp_path / "out" / "samples.md").read_text(encoding="utf-8")
    assert samples.index("**sft-main:**") < samples.index("**gemma-3-1b-pt:**")
    assert (tmp_path / "out" / "answer_bpb.png").stat().st_size > 10_000
    with pytest.raises(FileNotFoundError):
        sft_report.build(tmp_path / "out", tmp_path / "x")


def test_finished_before(tmp_path, monkeypatch):
    from sfm.finetune import sft_run

    runs = sft_run.load_runs()
    out = tmp_path / "sft-main"
    out.mkdir()
    main, gem = runs["runs"]["sft-main"], runs["runs"]["sft-gemma"]
    assert not sft_run.finished_before(out, gem, runs, "u", None)
    (out / "train_result.json").write_text(json.dumps({"finished": True}), encoding="utf-8")
    for f in ("answer_bpb.json", "samples.json"):
        (out / f).write_text("{}", encoding="utf-8")
    assert not sft_run.finished_before(out, gem, runs, "u", None)  # no test-set comparison yet
    (out / "comparison.json").write_text("{}", encoding="utf-8")
    assert sft_run.scored_before(out, gem, runs, "u", None)
    assert not sft_run.finished_before(out, gem, runs, "u", None)  # samples from the old, padded generation
    from sfm.finetune.sft import GENERATION

    (out / "samples.json").write_text(json.dumps({"generation": GENERATION}), encoding="utf-8")
    assert sft_run.finished_before(out, gem, runs, "u", None)
    monkeypatch.setattr(sft_run, "_hub_has_model", lambda repo, token: repo == "u/sfm-gemma3-1b-si-it")
    assert sft_run.finished_before(out, main, runs, "u", None)
    monkeypatch.setattr(sft_run, "_hub_has_model", lambda repo, token: False)
    assert not sft_run.finished_before(out, main, runs, "u", None)  # chat model not pushed yet


def test_rerun_regenerates_only_stale_samples(tmp_path, monkeypatch):
    import sfm.hub
    from sfm.finetune import sft_run

    res_root = tmp_path / "results"
    out = res_root / "phase5" / "sft-main"
    out.mkdir(parents=True)
    (out / "train_result.json").write_text(json.dumps({"finished": True}), encoding="utf-8")
    for f in ("answer_bpb.json", "samples.json", "comparison.json"):
        (out / f).write_text("{}", encoding="utf-8")
    setup = {"big": tmp_path / "big", "res_root": res_root, "res": res_root / "phase5", "results_repo": "u/r"}
    monkeypatch.setattr(sft_run, "_setup", lambda *a: {**setup, "evalsets": tmp_path})
    monkeypatch.setattr(sft_run, "_hub_has_model", lambda repo, token: True)
    calls, pushes = [], []
    monkeypatch.setattr(sft_run, "score_and_sample", lambda *a: calls.append(a))
    monkeypatch.setattr(sfm.hub, "push_folder", lambda *a, **k: pushes.append(k["allow_patterns"]))
    got = sft_run.run("sft-main", "u", None, tmp_path, deadline=None)
    assert got["resampled"] and len(calls) == 1 and len(pushes) == 1
    start, adapter, names, heldout = calls[0][:4]
    assert (start, adapter, names, heldout) == (
        "u/sfm-gemma3-1b-si",
        "u/sfm-sft-sft-main",
        ("cpt-main", "sft-main"),
        None,
    )
