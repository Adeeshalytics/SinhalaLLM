"""Phase 4: continued-pretraining data mix, tokenizer extension, trainer, stability check, report."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from sfm import fixtures
from sfm.eval.stats import paired_bpb_delta
from sfm.finetune.cpt_data import (
    STREAMS,
    MixConfig,
    _unit,
    build_mix,
    keep_probability,
    train_seed,
    validation_sets,
)
from sfm.romanize import make_mixed, make_romanized


def _char_encode(t: str) -> list[int]:
    return [ord(c) % 200 + 4 for c in t]


@pytest.fixture(scope="module")
def docs():
    corpus = fixtures.make_corpus(n_clean=80, seed=0)
    si = [(d["id"], d["text"]) for d in corpus if d["kind"] == "clean_si"]
    en = [(f"en{k}-{d['id']}", d["text"]) for k in range(30) for d in corpus if d["kind"] == "english"]
    return si, en


def _mix(docs, tmp_path, **kw):
    si, en = docs
    cfg = MixConfig(**{"total_tokens": 40_000, "block_size": 64, **kw})
    return build_mix(si, en, _char_encode, 2, 1, cfg, tmp_path, log_every=0), cfg


# ---------------------------------------------------------------- data mix


def test_mix_targets_shares_and_blocks(docs, tmp_path):
    meta, cfg = _mix(docs, tmp_path)
    assert meta["targets"] == {"sinhala": 30000, "romanized": 3000, "mixed": 3000, "english": 4000}
    assert not meta["short"]
    for s in STREAMS:  # each stream reaches its target, overshooting by at most one document
        assert meta["targets"][s] <= meta["tokens"][s] <= meta["targets"][s] * 1.5 + 3000
    blocks = np.load(tmp_path / "blocks.npy")
    source = np.load(tmp_path / "block_source.npy")
    assert blocks.dtype == np.uint32 and blocks.shape == (meta["blocks"], 64)
    assert len(source) == len(blocks)
    assert {STREAMS[k]: int((source == k).sum()) for k in range(4)} == meta["blocks_by_stream"]
    assert blocks.max() < 2**16 and (blocks == 2).any() and (blocks == 1).any()  # bos and eos present


def test_mix_is_deterministic(docs, tmp_path):
    _mix(docs, tmp_path / "a")
    _mix(docs, tmp_path / "b")
    assert np.array_equal(np.load(tmp_path / "a" / "blocks.npy"), np.load(tmp_path / "b" / "blocks.npy"))


def test_synthetic_streams_use_train_seeds_and_each_doc_once(docs, tmp_path):
    si, _ = docs
    seen: dict[str, str] = {}

    def spy(t: str) -> list[int]:
        seen[t] = t
        return _char_encode(t)

    build_mix(si, [], spy, 2, 1, MixConfig(total_tokens=40_000, english_share=0, block_size=64), tmp_path, log_every=0)
    used = {}
    for doc_id, text in si:
        forms = {
            "sinhala": text,
            "romanized": make_romanized(text, train_seed(doc_id)),
            "mixed": make_mixed(text, train_seed(doc_id)),
        }
        hits = [k for k, v in forms.items() if v in seen]
        assert len(hits) <= 1, doc_id  # a document feeds at most one stream
        if hits:
            used[doc_id] = hits[0]
    assert set(used.values()) == {"sinhala", "romanized", "mixed"}
    from sfm.eval.sets import eval_seed

    assert all(train_seed(i) != eval_seed(i) for i, _ in si)


def test_mix_zero_shares_and_bad_shares(docs, tmp_path):
    meta, _ = _mix(docs, tmp_path, romanized_share=0.0, english_share=0.0, total_tokens=20_000)
    assert meta["tokens"]["romanized"] == meta["tokens"]["mixed"] == meta["tokens"]["english"] == 0
    assert meta["blocks_by_stream"]["sinhala"] == meta["blocks"]
    with pytest.raises(ValueError):
        MixConfig(romanized_share=0.6, english_share=0.5).targets()


def test_mix_drops_documents_that_overlap_eval_text(docs, tmp_path):
    from sfm.decontam import Decontaminator

    si, en = docs
    dc = Decontaminator([si[0][1][:300]])
    meta = build_mix(si, en, _char_encode, 2, 1, MixConfig(total_tokens=40_000, block_size=64), tmp_path, decontam=dc)
    assert meta["removed"]["decontam"] >= 1


def test_keep_probability_spreads_and_caps():
    assert keep_probability(100, 1000, 2.0, safety=1.0) == 0.2
    assert keep_probability(10**9, 1000, 2.0) == 1.0
    kept = sum(_unit(f"keep:doc{i}") < 0.25 for i in range(4000))
    assert 900 < kept < 1100


def test_mix_short_when_corpus_runs_out(docs, tmp_path):
    meta, _ = _mix(docs, tmp_path, total_tokens=10_000_000)
    assert meta["short"]["sinhala"] > 0


def test_validation_sets_use_their_own_seeds(docs):
    si, en = docs
    v = validation_sets(si, en, n=5)
    assert set(v) == {"sinhala", "romanized_synth", "mixed_synth", "english"}
    from sfm.eval.sets import eval_seed

    for s, r in zip(v["sinhala"], v["romanized_synth"], strict=True):
        assert s["id"] == r["id"]
        assert r["text"] != make_romanized(s["text"], eval_seed(s["id"])) or len(s["text"]) < 20


# ---------------------------------------------------------------- statistics and report


def test_paired_bpb_delta():
    rng = np.random.default_rng(0)
    nll = rng.uniform(50, 100, 200).tolist()
    nb = rng.integers(100, 200, 200).tolist()
    same = paired_bpb_delta(nll, nb, nll, nb, n_boot=300)
    assert same["delta"] == 0 and same["ci"] == [0.0, 0.0]
    better = paired_bpb_delta(nll, nb, [x * 0.9 for x in nll], nb, n_boot=300)
    assert better["delta"] < 0 and better["ci"][1] < 0 and better["rel_delta"] == pytest.approx(-0.1, abs=1e-3)
    with pytest.raises(ValueError):
        paired_bpb_delta(nll, nb, nll, [x + 1 for x in nb])


def _fake_bpb(name: str, scale: float) -> dict:
    sets = {}
    for s, n in (("sinhala", 30), ("romanized_synth", 30), ("english", 20)):
        nb = [100 + i for i in range(n)]
        nll = [scale * b * 0.5 for b in nb]
        sets[s] = {"per_text_nll": nll, "per_text_bytes": nb, "bpb": sum(nll) / (math.log(2) * sum(nb))}
    return {"model": name, "sets": sets}


def test_cpt_report(tmp_path):
    from sfm.finetune import cpt_report

    d = tmp_path / "bpb"
    d.mkdir()
    for name, scale in (("base", 1.0), ("run", 0.8)):
        (d / f"bpb_{name}.json").write_text(json.dumps(_fake_bpb(name, scale)))
    log = tmp_path / "log.jsonl"
    rows = [{"step": i, "tokens": i * 1000, "loss": 5 - i * 0.1} for i in range(1, 20)]
    rows += [{"step": i, "tokens": i * 1000, "val_bpb": {"sinhala": 1 - i * 0.01, "english": 0.9}} for i in (0, 10)]
    log.write_text("\n".join(json.dumps(r) for r in rows))
    comps = cpt_report.main(
        ["--bpb-dir", str(d), "--base", "base", "--runs", "run", "--log", str(log), "--out", str(tmp_path / "o")]
    )
    assert comps["run"]["sinhala"]["rel_delta"] == pytest.approx(-0.2, abs=1e-3)
    md = (tmp_path / "o" / "comparison.md").read_text(encoding="utf-8")
    assert "| sinhala | 30 |" in md and "-20.0%" in md
    assert (tmp_path / "o" / "training_curves.png").exists()


# ---------------------------------------------------------------- tokenizer extension


@pytest.fixture(scope="module")
def tiny_tok(docs):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    si, en = docs
    texts = [t for _, t in si] + [make_romanized(t, 1) for _, t in si] + [t for _, t in en[:5]]
    return lambda: fixtures.tiny_hf_tokenizer(texts)


@pytest.fixture(scope="module")
def sp_model(docs, tmp_path_factory):
    pytest.importorskip("sentencepiece")
    from sfm.tokenizer import SPConfig, train_sentencepiece

    si, _ = docs
    lines = [line for _, t in si for line in t.split("\n")]
    return str(train_sentencepiece(lines, tmp_path_factory.mktemp("sp") / "sp", SPConfig(vocab_size=600)))


@pytest.mark.torch
def test_tokenizer_extension(docs, tiny_tok, sp_model):
    import torch

    from sfm.finetune.tokext import extend, select_new_tokens, sinhala_pieces
    from sfm.sinhala import is_sinhala_char

    pieces = sinhala_pieces(sp_model)
    assert pieces and all(len(p) >= 2 and all(is_sinhala_char(c) or c == "\u200d" for c in p) for p in pieces)
    tok = tiny_tok()
    new = select_new_tokens(pieces, tok, 12)
    assert new and not set(new) & set(tok.get_vocab())
    parts = {t: tok.encode(t, add_special_tokens=False) for t in new}
    assert all(len(p) >= 2 for p in parts.values())
    model = fixtures.tiny_gemma3(len(tok))
    old = model.get_input_embeddings().weight.detach().clone()
    ids = extend(tok, model, new)
    emb = model.get_input_embeddings().weight
    assert emb.shape[0] == len(tok) == old.shape[0] + len(new)
    for t, i in zip(new, ids, strict=True):
        assert tok.encode(t, add_special_tokens=False) == [i]
        assert torch.allclose(emb[i], old[parts[t]].mean(0), atol=1e-6)
    for _, text in docs[0][:10]:  # text still round-trips with the added tokens
        assert tok.decode(tok.encode(text, add_special_tokens=False)) == text


# ---------------------------------------------------------------- training


@pytest.fixture(scope="module")
def mix_dir(docs, tiny_tok, tmp_path_factory):
    si, en = docs
    tok = tiny_tok()
    out = tmp_path_factory.mktemp("mix")
    enc = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    build_mix(si, en, enc, tok.bos_token_id, tok.eos_token_id, MixConfig(total_tokens=30_000, block_size=64), out)
    return out


def _cfg(**kw):
    from sfm.finetune.cpt import CPTConfig

    base = dict(
        base_model="unused",
        lora_r=4,
        lora_alpha=8,
        batch_size=2,
        grad_accum=2,
        max_steps=12,
        eval_every=0,
        logging_steps=1,
        warmup_steps=2,
        lr=5e-3,
        ckpt_minutes=0,
        gradient_checkpointing=False,
        attn_implementation=None,
        lora_dropout=0.1,
    )
    return CPTConfig(**{**base, **kw})


@pytest.mark.torch
def test_cpt_resume_matches_uninterrupted_run(mix_dir, tiny_tok, tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    from safetensors.torch import load_file

    from sfm.finetune.cpt import train_cpt

    tok = tiny_tok()
    cfg = _cfg()
    a = train_cpt(cfg, mix_dir, tmp_path / "a", tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)))
    stopped = train_cpt(
        cfg, mix_dir, tmp_path / "b", tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)), stop_at_step=5
    )
    assert not stopped["finished"] and stopped["step"] == 5 and (tmp_path / "b" / "checkpoint-5").exists()
    b = train_cpt(cfg, mix_dir, tmp_path / "b", tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)))
    assert a["finished"] and b["finished"] and a["tokens"] == 12 * 2 * 2 * 64
    wa = load_file(tmp_path / "a" / "final" / "adapter_model.safetensors")
    wb = load_file(tmp_path / "b" / "final" / "adapter_model.safetensors")
    assert all(np.array_equal(wa[k].numpy(), wb[k].numpy()) for k in wa)

    def losses(p):
        return [r["loss"] for r in map(json.loads, (p / "log.jsonl").read_text().splitlines()) if "loss" in r]

    assert losses(tmp_path / "a") == losses(tmp_path / "b")


@pytest.mark.torch
def test_cpt_with_new_tokens_reloads_through_eval_loader(docs, mix_dir, tiny_tok, sp_model, tmp_path):
    pytest.importorskip("peft")
    import torch

    from sfm.eval.models import load_causal_lm
    from sfm.finetune.cpt import train_cpt
    from sfm.finetune.tokext import select_new_tokens, sinhala_pieces

    tok = tiny_tok()
    new = select_new_tokens(sinhala_pieces(sp_model), tok, 8)
    base = fixtures.tiny_gemma3(len(tok))
    base.save_pretrained(tmp_path / "base")
    model = fixtures.tiny_gemma3(len(tok))
    val = validation_sets(docs[0][:6], docs[1][:4], n=3)
    r = train_cpt(
        _cfg(lr=5e-2, eval_every=6), mix_dir, tmp_path / "run", tokenizer=tok, model=model, val_sets=val, new_tokens=new
    )
    assert r["new_token_ids"] == len(new)
    log = [json.loads(x) for x in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [x["step"] for x in log if "val_bpb" in x] == [0, 6, 12]
    final = tmp_path / "run" / "final"
    spec = {
        "name": "t",
        "repo_id": str(tmp_path / "base"),
        "dtype": "float32",
        "tokenizer": str(final),
        "resize_vocab": len(tok),
        "adapter": str(final),
    }
    loaded, ltok, info = load_causal_lm(spec, device="cpu")
    assert info["vocab"] == len(tok)
    ids = torch.tensor([[tok.bos_token_id] + ltok.encode(docs[0][1][1][:200])[:40]])
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=ids).logits
        got = loaded(input_ids=ids).logits
        with loaded.disable_adapter():
            plain = loaded(input_ids=ids).logits
    assert torch.allclose(ref, got, atol=1e-5)
    new_ids = tok.convert_tokens_to_ids(new)
    assert (got[0, -1, new_ids] - plain[0, -1, new_ids]).abs().max() > 1e-3  # tied output rows trained too


# ---------------------------------------------------------------- stability check


@pytest.mark.torch
def test_stability_check_runs_and_passes_on_cpu(mix_dir, tiny_tok, tmp_path):
    pytest.importorskip("peft")
    from sfm.finetune.cpt import stability_check

    tok = tiny_tok()
    # the real run's settings: eager attention and gradient checkpointing
    cfg = _cfg(
        lr=1e-2,
        grad_accum=1,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        attn_implementation="eager",
        gradient_checkpointing=True,
    )
    model = fixtures.tiny_gemma3(len(tok), attn_implementation="eager")
    assert model.config._attn_implementation == "eager"
    rep = stability_check(cfg, mix_dir, tmp_path / "stab", steps=16, tokenizer=tok, model=model)
    assert rep["passed"], rep["failures"]
    assert rep["amp"] == "fp32" and len(rep["forward"]) == 4
    assert all(b["loss_amp"] == b["loss_fp32"] for b in rep["forward"])
    assert len(rep["activations"]) == 15  # 2 layers x 7 projections + output layer
    assert json.loads((tmp_path / "stab" / "stability.json").read_text())["passed"]


def _report(**kw):
    base = {
        "amp": "fp16",
        "forward": [{"batch": 0, "loss_amp": 2.0, "loss_fp32": 2.01}],
        "activations": {"model.layers.0.mlp.down_proj": {"max": 100.0, "nonfinite": 0}},
        "losses": [(i, 3.0 - 0.01 * i) for i in range(1, 101)],
        "steps": 100,
        "skipped_steps": [1, 2, 3],
    }
    return {**base, **kw}


def test_assess_rules():
    from sfm.finetune.cpt import assess

    assert assess(_report()) == []
    assert any("2%" in f for f in assess(_report(forward=[{"batch": 0, "loss_amp": 2.1, "loss_fp32": 2.0}])))
    assert any("not finite" in f for f in assess(_report(forward=[{"batch": 0, "loss_amp": math.inf}])))
    bad = {"model.layers.3.mlp.down_proj": {"max": 0.0, "nonfinite": 5}}
    assert any("non-finite activations" in f for f in assess(_report(activations=bad)))
    assert any("skipped" in f for f in assess(_report(skipped_steps=list(range(1, 20)))))
    assert any("second half" in f for f in assess(_report(skipped_steps=[80])))
    assert any("go down" in f for f in assess(_report(losses=[(i, 3.0) for i in range(1, 101)])))
    assert any("not finite" in f for f in assess(_report(losses=[(1, 3.0), (2, math.nan)])))


def test_mitigation_modules():
    from sfm.finetune.cpt import mitigation_modules

    acts = {
        "model.layers.1.mlp.down_proj": {"max": 40000.0, "nonfinite": 0},
        "model.layers.1.mlp.up_proj": {"max": 20000.0, "nonfinite": 0},
        "model.layers.2.self_attn.o_proj": {"max": 10.0, "nonfinite": 3},
        "model.layers.3.mlp.down_proj": {"max": 100.0, "nonfinite": 0},
    }
    assert mitigation_modules(acts) == ["model.layers.1.mlp", "model.layers.2.self_attn"]


@pytest.mark.torch
def test_run_in_fp32_and_activation_monitor():
    import torch

    from sfm.finetune.cpt import ActivationMonitor, run_in_fp32

    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Sequential(torch.nn.Linear(4, 4)))
    x = torch.randn(2, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert net[1](x).dtype == torch.bfloat16
    run_in_fp32(net, ["1"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert net[1](x).dtype == torch.float32
        assert net[0](x).dtype == torch.bfloat16
    with torch.no_grad():
        net[0].weight[0, 0] = math.inf
    with ActivationMonitor(net) as mon:
        net(torch.ones(1, 4))
    assert mon.stats["0"]["nonfinite"] > 0 and mon.handles == []


# ---------------------------------------------------------------- orchestration (sfm.finetune.cpt_run)


def test_stability_ladder_order():
    from sfm.finetune.cpt_run import stability_ladder

    def make(results):
        calls = []

        def check(base, mods):
            calls.append((base, tuple(mods)))
            ok, suggest = results[(base, tuple(mods))]
            return {"passed": ok, "failures": [] if ok else ["x"], "suggested_fp32_modules": suggest}

        return check, calls

    check, calls = make({("g", ()): (True, [])})
    assert stability_ladder(check, "g", "q")["base_model"] == "g" and calls == [("g", ())]
    check, calls = make({("g", ()): (False, ["m.l1.mlp"]), ("g", ("m.l1.mlp",)): (True, [])})
    d = stability_ladder(check, "g", "q")
    assert d["base_model"] == "g" and d["fp32_modules"] == ["m.l1.mlp"] and len(d["attempts"]) == 2
    check, calls = make({("g", ()): (False, []), ("q", ()): (True, [])})
    assert stability_ladder(check, "g", "q")["base_model"] == "q" and calls == [("g", ()), ("q", ())]
    check, calls = make(
        {("g", ()): (False, ["a"]), ("g", ("a",)): (False, []), ("q", ()): (False, ["b"]), ("q", ("b",)): (False, [])}
    )
    d = stability_ladder(check, "g", "q")
    assert d["base_model"] is None and len(calls) == 4


def test_slug_is_a_safe_relative_name():
    from sfm.finetune.cpt_run import _slug

    assert _slug("google/gemma-3-1b-pt") == "google__gemma-3-1b-pt"
    for bad in ("C:\\Users\\x\\base", "/tmp/base", "../..", ""):
        s = _slug(bad)
        assert s and "/" not in s and "\\" not in s and ":" not in s and not s.startswith(".")


def test_cpt_run_configs():
    from sfm.finetune.cpt_run import cpt_config, load_runs, mix_config, tokenizer_name

    runs = load_runs()
    assert runs["base_model"] == "google/gemma-3-1b-pt" and runs["fallback_model"] == "Qwen/Qwen3-1.7B-Base"
    for name, r in runs["runs"].items():
        assert sum(mix_config(r).targets().values()) == pytest.approx(r["max_tokens"], abs=2), name
        assert r["compare_to"] == "base" or r["compare_to"] in runs["runs"]
    c = cpt_config(runs["runs"]["main"], "b", ["x"])
    assert c.base_model == "b" and c.max_tokens == 100_000_000 and c.fp32_modules == ["x"]
    assert tokenizer_name("b", []) == "b" and tokenizer_name("b", ["අ"]) != tokenizer_name("b", ["ආ"])
    # seed: default 1234 unless the run sets it; a seed-only repeat trains on the same mix (DECISIONS #64)
    base, s2 = runs["runs"]["abl-base"], runs["runs"]["abl-base-s2"]
    assert cpt_config(base, "b").seed == 1234 and cpt_config(s2, "b").seed not in (1234, None)
    assert mix_config(s2).mix_id("t") == mix_config(base).mix_id("t")
    same = lambda r: {k: v for k, v in r.items() if k not in ("seed", "compare_to")}  # noqa: E731
    assert same(s2) == same(base)
    assert s2["compare_to"] == "abl-base"


@pytest.mark.torch
def test_prepare_mix_builds_once_then_reuses(docs, tiny_tok, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sfm.eval.sets import build_sets, write_sets
    from sfm.finetune.cpt_run import prepare_mix

    si, en = docs
    corpus = tmp_path / "corpus"
    for split, rows in (("train", si[10:]), ("validation", si[:10])):
        (corpus / "data" / split).mkdir(parents=True)
        pq.write_table(
            pa.table({"id": [i for i, _ in rows], "text": [t for _, t in rows]}), corpus / "data" / split / "0.parquet"
        )
    nbytes = sum(len(t.encode()) for _, t in si[10:])
    (corpus / "stats.json").write_text(json.dumps({"by_split": {"train": {"bytes": nbytes}}}))
    eng = tmp_path / "en.parquet"
    pq.write_table(pa.table({"id": [i for i, _ in en], "text": [t for _, t in en]}), eng)
    write_sets(build_sets(si[:3], n=3), tmp_path / "evalsets")
    run = {"max_tokens": 20_000, "romanized_share": 0.15, "english_share": 0.10}
    tok = tiny_tok()
    args = (run, "base", tok, [], tmp_path / "work", corpus, tmp_path / "evalsets", None, None)
    d1, m1 = prepare_mix(*args, english_files=[str(eng)])
    assert m1["blocks"] > 0 and m1["tokenizer"] == "base" and m1["keep_prob"] <= 1.0
    mtime = (d1 / "blocks.npy").stat().st_mtime_ns
    d2, m2 = prepare_mix(*args, english_files=[str(eng)])
    assert d2 == d1 and (d2 / "blocks.npy").stat().st_mtime_ns == mtime and m2 == m1
    d3, m3 = prepare_mix(*args, check_only=True, english_files=[str(eng)])
    assert d3 != d1 and d3.name.endswith("-check") and m3["keep_prob"] == 1.0
    # with new tokens, the mix is tokenized with them, and the caller's tokenizer is left unchanged
    n_before = len(tok)
    new = ["\u0dc3\u0dd2\u0d82\u0dc4\u0dbd"]
    d4, m4 = prepare_mix(
        run, "base", tok, new, tmp_path / "work", corpus, tmp_path / "evalsets", None, None, english_files=[str(eng)]
    )
    assert len(tok) == n_before and d4 != d1 and "+1:" in m4["tokenizer"]


def test_stream_leak_rebuilds_mix_and_finds_leaked_sources(docs, tiny_tok, tmp_path):
    """sfm.eval.contamination.stream_leak: same streams as the real mix; leaked Romanized sources found."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sfm.eval import contamination as C
    from sfm.eval.sets import build_sets, load_sets, write_sets
    from sfm.finetune import cpt_data
    from sfm.finetune.cpt_run import prepare_mix

    si, en = docs
    write_sets(build_sets(si[:3], n=3), tmp_path / "evalsets")
    test = load_sets(tmp_path / "evalsets")["sinhala"]
    # every other train document carries a test paragraph
    train = [(i, t + ("\n" + test[k % len(test)]["text"] if k % 2 else "")) for k, (i, t) in enumerate(si[10:])]
    corpus = tmp_path / "corpus"
    for split, rows in (("train", train), ("validation", si[:10])):
        (corpus / "data" / split).mkdir(parents=True)
        pq.write_table(
            pa.table({"id": [i for i, _ in rows], "text": [t for _, t in rows]}), corpus / "data" / split / "0.parquet"
        )
    nbytes = sum(len(t.encode()) for _, t in train)
    (corpus / "stats.json").write_text(json.dumps({"by_split": {"train": {"bytes": nbytes}}}))
    eng = tmp_path / "en.parquet"
    pq.write_table(pa.table({"id": [i for i, _ in en], "text": [t for _, t in en]}), eng)
    run = {"max_tokens": 20_000, "romanized_share": 0.6, "english_share": 0.10}  # many Romanized docs
    tok = tiny_tok()
    _, real = prepare_mix(
        run, "base", tok, [], tmp_path / "w1", corpus, tmp_path / "evalsets", None, None, english_files=[str(eng)]
    )
    idx = C.WindowIndex([x["text"] for x in test])
    ids = [x["id"] for x in test]
    lk = C.stream_leak(run, "base", tok, [], corpus, tmp_path / "evalsets", tmp_path / "w2", idx, ids)
    assert C.same_streams(lk["meta"], real)  # English (left out here) does not change the other streams
    leaked = 0
    for s in ("romanized", "mixed"):
        st = lk["streams"][s]
        assert st["stream_docs"] == real["docs"][s] > 0 and st["leaked_docs"] <= st["stream_docs"]
        assert set(st["test_paragraphs"]) <= set(ids) and bool(st["test_paragraphs"]) == bool(st["leaked_docs"])
        leaked += st["leaked_docs"]
    assert 0 < leaked < lk["streams"]["romanized"]["stream_docs"] + lk["streams"]["mixed"]["stream_docs"]
    caught = sum(lk["streams"][s]["caught_after_romanizing"] for s in ("romanized", "mixed"))
    assert caught <= lk["meta"]["removed"]["decontam"]
    # the Sinhala-stream copies were caught by the eval-text check, the transliterated ones were not
    assert lk["meta"]["removed"]["decontam"] > 0
    assert cpt_data.make_romanized.__module__ == "sfm.romanize"  # patches undone


@pytest.mark.torch
def test_run_end_to_end_offline(docs, tiny_tok, tmp_path, monkeypatch):
    """The notebook-04 path (stability check -> mix -> train -> test BPB -> report) with Hub calls stubbed."""
    pytest.importorskip("peft")
    import pyarrow as pa
    import pyarrow.parquet as pq

    import sfm.hub
    from sfm.env import Deadline
    from sfm.eval import bpb
    from sfm.eval.sets import build_sets, write_sets
    from sfm.finetune import cpt_run

    si, en = docs
    corpus = tmp_path / "big" / "corpus"
    for split, rows in (("train", si[10:]), ("validation", si[:10])):
        (corpus / "data" / split).mkdir(parents=True)
        pq.write_table(
            pa.table({"id": [i for i, _ in rows], "text": [t for _, t in rows]}), corpus / "data" / split / "0.parquet"
        )
    (corpus / "stats.json").write_text(
        json.dumps({"by_split": {"train": {"bytes": sum(len(t.encode()) for _, t in si[10:])}}})
    )
    eng = tmp_path / "en.parquet"
    pq.write_table(pa.table({"id": [i for i, _ in en], "text": [t for _, t in en]}), eng)
    evalsets = tmp_path / "work" / "evalsets"
    write_sets(build_sets(si[:4], english_docs=en[:3], n=4), evalsets)
    base_dir = tmp_path / "base"
    tok = tiny_tok()
    fixtures.tiny_gemma3(len(tok)).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)
    res_root = tmp_path / "work" / "results"
    (res_root / "phase2" / "bpb").mkdir(parents=True)
    (tmp_path / "base_spec.json").write_text(
        json.dumps({"models": [{"name": "tinybase", "repo_id": str(base_dir), "dtype": "float32"}]})
    )
    bpb.main(
        ["--models", str(tmp_path / "base_spec.json"), "--evalsets", str(evalsets)]
        + ["--out", str(res_root / "phase2" / "bpb"), "--isolate", "no"]
    )
    runs = {
        "base_model": str(base_dir),
        "base_name": "tinybase",
        "fallback_model": str(base_dir),
        "fallback_name": "tinybase",
        "stability_steps": 2,
        "extension_sp_model": "unused",
        "runs": {
            "main": {
                "max_tokens": 8192,
                "romanized_share": 0.15,
                "english_share": 0.10,
                "new_tokens": 0,
                "compare_to": "base",
            }
        },
    }
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    paths = {
        "work": tmp_path / "work",
        "big": tmp_path / "big",
        "results_repo": "u/sfm-results",
        "res_root": res_root,
        "res": res_root / "phase4",
        "evalsets": evalsets,
        "corpus_dir": corpus,
    }
    pushed = []
    monkeypatch.setattr(cpt_run, "_setup", lambda *a, **k: paths)
    monkeypatch.setattr(
        sfm.hub, "push_folder", lambda *a, **k: pushed.append((a[1] if len(a) > 1 else k, k.get("allow_patterns")))
    )
    monkeypatch.setattr(sfm.hub, "pull_folder", lambda *a, **k: None)
    monkeypatch.setattr(cpt_run, "ENGLISH_TRAIN_FILES", [str(eng)])
    monkeypatch.setattr(cpt_run, "ENGLISH_VAL_FILE", str(eng))
    monkeypatch.setattr(cpt_run, "CHECK_MIX_TOKENS", 20_000)

    out = cpt_run.run("main", "u", None, tmp_path / "work", Deadline(600), runs_file=str(tmp_path / "runs.json"))
    assert out["finished"], out
    decision = json.loads((res_root / "phase4" / "stability" / "decision.json").read_text())
    assert decision["base_model"] == str(base_dir) and decision["attempts"][0]["passed"]
    assert (res_root / "phase4" / "bpb" / "bpb_cpt-main.json").exists()
    md = (res_root / "phase4" / "main" / "comparison.md").read_text(encoding="utf-8")
    assert "### cpt-main" in md and "| sinhala |" in md
    repos = [r for r, _ in pushed]
    assert "u/sfm-cpt-main" in repos and "u/sfm-results" in repos
    # results pushes carry only this run's files (and the shared decision), never other runs' copies
    allowed = {"phase4/main/**", "phase4/stability/**", "bpb_*.json"}
    assert all(set(pats) <= allowed for r, pats in pushed if r == "u/sfm-results"), pushed
    assert out["results_dir"] == str(res_root / "phase4" / "main")


def test_mix_samples_whole_corpus_not_its_first_files(tmp_path):
    """Kept documents are used in hash order, so a corpus grouped by source is sampled evenly."""
    from sfm.finetune.cpt_data import MixConfig, _unit, build_mix

    docs = [(f"d{i}", f"w{i} " * 50) for i in range(2000)]  # 51 tokens each with EOS
    used = []

    def encode(text):
        used.append(text)
        return list(range(len(text.split())))

    cfg = MixConfig(total_tokens=51 * 400, romanized_share=0.0, english_share=0.0, block_size=64)
    meta = build_mix(docs, [], encode, None, 1, cfg, tmp_path / "m", keep_prob=0.3, log_every=0)
    assert meta["short"] == {} and meta["corpus_docs_read"] == 2000 and meta["docs_used"] == len(used)
    ids = {t: d for d, t in docs}
    late = sum(int(ids[t][1:]) >= 1000 for t in used) / len(used)
    assert 0.4 < late < 0.6, late  # file order would give about 0.25
    ranks_used = {_unit(f"keep:{ids[t]}") for t in used}
    unused_kept = [u for d, _ in docs if (u := _unit(f"keep:{d}")) < 0.3 and u not in ranks_used]
    assert max(ranks_used) < min(unused_kept)  # the lowest hashes are the ones used


@pytest.mark.torch
def test_trainer_refuses_data_parallel(mix_dir, tiny_tok, tmp_path, monkeypatch):
    # With two visible GPUs the Trainer wraps the model in nn.DataParallel: every micro-batch
    # copies the model to each GPU and an optimizer step takes twice the blocks (DECISIONS.md #61).
    pytest.importorskip("accelerate")
    from transformers import TrainingArguments

    from sfm.finetune.cpt import BlockDataset, _callback_class, make_trainer

    monkeypatch.setattr(TrainingArguments, "n_gpu", property(lambda self: 2))
    cfg = _cfg()
    cb = _callback_class()(cfg, tmp_path, 1)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        make_trainer(cfg, fixtures.tiny_gemma3(len(tiny_tok())), BlockDataset(mix_dir), tmp_path, cb, 2)


@pytest.mark.torch
def test_resume_ignores_checkpoint_with_another_batch_size(mix_dir, tiny_tok, tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    from safetensors.torch import load_file

    from sfm.finetune.cpt import train_cpt

    tok = tiny_tok()
    cfg = _cfg()
    fresh = train_cpt(cfg, mix_dir, tmp_path / "a", tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)))
    train_cpt(cfg, mix_dir, tmp_path / "b", tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)), stop_at_step=5)
    state = tmp_path / "b" / "checkpoint-5" / "trainer_state.json"
    st = json.loads(state.read_text())
    assert st["train_batch_size"] == cfg.batch_size
    st["train_batch_size"] = 2 * cfg.batch_size  # as if trained on two GPUs under DataParallel
    state.write_text(json.dumps(st))
    b = train_cpt(cfg, mix_dir, tmp_path / "b", tokenizer=tok, model=fixtures.tiny_gemma3(len(tok)))
    assert b["finished"] and b["start_step"] == 0 and fresh["start_step"] == 0
    assert b["tokens_per_second"] > 0
    assert not (tmp_path / "b" / "checkpoint-5").exists()
    wa = load_file(tmp_path / "a" / "final" / "adapter_model.safetensors")
    wb = load_file(tmp_path / "b" / "final" / "adapter_model.safetensors")
    assert all(np.array_equal(wa[k].numpy(), wb[k].numpy()) for k in wa)

    def losses(p):
        return [r["loss"] for r in map(json.loads, (p / "log.jsonl").read_text().splitlines()) if "loss" in r]

    assert losses(tmp_path / "a") == losses(tmp_path / "b")


def test_parallel_pair_checks():
    from sfm.finetune.cpt_run import check_pair, load_runs

    runs = load_runs()
    check_pair(["abl-ro10", "abl-ro20"], runs, 2)
    check_pair(["abl-base", "abl-tokext"], runs, 2)  # same shares, different tokenizer: different mixes
    for names, err in (
        (["abl-ro10"], ValueError),
        (["abl-ro10", "abl-ro10"], ValueError),
        (["abl-ro10", "nope"], ValueError),
        (["abl-base", "abl-base-s2"], ValueError),  # the same mix folder
    ):
        with pytest.raises(err):
            check_pair(names, runs, 2)
    with pytest.raises(RuntimeError, match="T4 x2"):
        check_pair(["abl-ro10", "abl-ro20"], runs, 1)


CHILD = """
import json, os, sys
gpu = os.environ["CUDA_VISIBLE_DEVICES"]
print("child on gpu", gpu, "token set", bool(os.environ.get("HF_TOKEN")), "threads", os.environ["OMP_NUM_THREADS"])
if sys.argv[2] == "abl-ro20" and sys.argv[3] == "fail":
    sys.exit(3)
json.dump({"finished": True, "gpu": gpu, "user": os.environ["HF_USER"], "results_dir": "r"}, open(sys.argv[1], "w"))
"""


@pytest.mark.parametrize("fail", [False, True])
def test_run_parallel_one_process_per_gpu(tmp_path, monkeypatch, capsys, fail):
    import sys

    from sfm.env import Deadline
    from sfm.finetune import cpt_run

    minutes = []

    def cmd(name, work, mins, summary):
        minutes.append(mins)
        return [sys.executable, "-c", CHILD, str(summary), name, "fail" if fail else "ok"]

    monkeypatch.setattr(cpt_run, "child_command", cmd)
    monkeypatch.setattr(cpt_run, "_prefetch", lambda *a, **k: None)
    out = cpt_run.run_parallel(["abl-ro10", "abl-ro20"], "u", "secret-value", tmp_path, Deadline(600), n_gpus=2)
    assert out["abl-ro10"] == {"finished": True, "gpu": "0", "user": "u", "results_dir": "r"}
    if fail:
        assert out["abl-ro20"]["finished"] is False and out["abl-ro20"]["error"] == "exit code 3"
    else:
        assert out["abl-ro20"]["gpu"] == "1"
    printed = capsys.readouterr().out
    assert "[abl-ro10] child on gpu 0 token set True threads 2" in printed
    assert "[abl-ro20] child on gpu 1" in printed and "secret-value" not in printed
    assert "child on gpu 1" in (tmp_path / "parallel" / "abl-ro20" / "output.log").read_text(encoding="utf-8")
    assert all(590 < m < 600 for m in minutes)


def test_child_main_runs_one_run_and_writes_summary(tmp_path, monkeypatch):
    from sfm.finetune import cpt_run

    seen = {}

    def fake_run(name, hf_user, token, work, deadline, runs_file):
        seen.update(name=name, user=hf_user, token=token, work=work, minutes=deadline.max_minutes)
        return {"finished": True, "step": 5}

    monkeypatch.setattr(cpt_run, "run", fake_run)
    monkeypatch.setenv("HF_USER", "u")
    monkeypatch.setenv("HF_TOKEN", "t")
    summary = tmp_path / "s.json"
    argv = ["--run", "abl-ro0", "--work", str(tmp_path), "--max-minutes", "123.4", "--summary", str(summary)]
    cpt_run.main(argv)
    assert seen == {"name": "abl-ro0", "user": "u", "token": "t", "work": str(tmp_path), "minutes": 123.4}
    assert json.loads(summary.read_text()) == {"finished": True, "step": 5}
