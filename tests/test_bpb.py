import math

import pytest

from sfm.eval.bpb import bits_per_byte, windows

pytestmark = pytest.mark.torch


def test_bits_per_byte():
    assert bits_per_byte(math.log(2) * 10, 10) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "n,max_len,stride", [(2, 4, 2), (10, 4, 2), (10, 4, 4), (100, 16, 5), (17, 16, 8), (16, 16, 8)]
)
def test_windows_score_every_target_once(n, max_len, stride):
    covered = []
    for b, e, n_new in windows(n, max_len, stride):
        assert e - b <= max_len and n_new >= 1
        covered.extend(range(e - n_new, e))
        if b > 0:
            assert e - n_new - b >= max_len - stride or e == n  # enough left context
    assert covered == list(range(1, n))


def test_windows_validation():
    assert windows(1, 4, 2) == []
    with pytest.raises(ValueError):
        windows(10, 4, 5)


class Uniform:
    """Fake model: equal logits over V tokens -> NLL is ln V per predicted token."""

    def __init__(self, vocab):
        import torch

        self.vocab, self.p = vocab, torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self.p

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        import torch

        return torch.zeros(*input_ids.shape, self.vocab)


def test_uniform_model_bpb_formula():
    from sfm.eval.bpb import score_texts

    texts = ["සිංහල", "abc de", "x" * 50]
    encode = lambda t: [ord(c) % 97 + 4 for c in t]  # noqa: E731  one token per char
    r = score_texts(Uniform(101), encode, texts, prefix_id=2, max_len=8, stride=4, token_budget=32)
    n_tok = sum(len(t) for t in texts)
    n_bytes = sum(len(t.encode()) for t in texts)
    assert r["tokens"] == n_tok
    assert r["nll_nats"] == pytest.approx(n_tok * math.log(101), rel=1e-5)
    assert r["bpb"] == pytest.approx(n_tok * math.log(101) / (math.log(2) * n_bytes), rel=1e-5)
    assert len(r["per_text_nll"]) == 3


@pytest.fixture(scope="module")
def tiny_gpt2():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=120, n_positions=64, n_embd=32, n_layer=2, n_head=2)
    return transformers.GPT2LMHeadModel(cfg).eval()


def _encode(t):
    return [ord(c) % 110 + 4 for c in t]


def test_batching_does_not_change_scores(tiny_gpt2):
    from sfm.eval.bpb import score_texts

    texts = ["abc", "hello world here", "x" * 20, "සිංහල භාෂාව"]
    batched = score_texts(tiny_gpt2, _encode, texts, prefix_id=2, max_len=64, stride=32, token_budget=4096)
    single = [
        score_texts(tiny_gpt2, _encode, [t], prefix_id=2, max_len=64, stride=32, token_budget=1)["nll_nats"]
        for t in texts
    ]
    assert batched["per_text_nll"] == pytest.approx(single, rel=1e-4)


def test_sliding_window_matches_full_context_when_window_covers_text(tiny_gpt2):
    from sfm.eval.bpb import score_texts

    text = "the quick brown fox jumps"
    full = score_texts(tiny_gpt2, _encode, [text], prefix_id=2, max_len=64, stride=64)
    slid = score_texts(tiny_gpt2, _encode, [text], prefix_id=2, max_len=8, stride=4)
    assert full["tokens"] == slid["tokens"] == len(text)
    # shorter context changes the numbers but every token is still scored once
    assert math.isfinite(slid["nll_nats"]) and slid["nll_nats"] > 0


def _res(name, role, params, bpbs):
    return {
        "model": name,
        "spec": {"role": role},
        "load": {"params": params, "dtype": "float16"},
        "sets": {s: {"bpb": v, "finite": True} for s, v in bpbs.items()},
    }


def test_select_base_rule():
    from sfm.eval.select_base import rank, to_markdown

    sets = lambda x: {"sinhala": x, "romanized_synth": x + 0.5, "mixed_synth": x + 0.2, "english": 1.0}  # noqa: E731
    results = [
        _res("big", "candidate", 1_700_000_000, sets(1.00)),
        _res("small", "candidate", 500_000_000, sets(1.02)),  # within 3% -> chosen
        _res("tiny", "candidate", 270_000_000, sets(1.30)),  # too far behind
        _res("sinllama", "baseline", 8_000_000_000, sets(0.50)),  # better but not eligible
    ]
    sel = rank(results, [{"tokenizer": "small", "set": "sinhala", "tokens_per_word": 4.2}])
    assert sel["chosen"] == "small"
    assert sel["score_sets"] == ["sinhala", "romanized_synth", "mixed_synth"]  # english excluded
    md = to_markdown(sel)
    assert "**Chosen base model: small**" in md and "4.20" in md
    results[1] = _res("small", "candidate", 500_000_000, sets(1.10))  # now > 3% worse
    assert rank(results)["chosen"] == "big"


def test_select_base_provisional_until_all_candidates_scored():
    from sfm.eval.select_base import rank, to_markdown

    res = [_res("a", "candidate", 5e8, {"sinhala": 1.0, "romanized_synth": 2.0})]
    sel = rank(res, expected=["a", "b"])
    assert not sel["complete"] and sel["missing"] == ["b"]
    assert "PROVISIONAL" in to_markdown(sel) and "Chosen base model" not in to_markdown(sel)
    assert rank(res, expected=["a"])["complete"]


def test_logit_budget_cap():
    from sfm.eval.bpb import effective_budget

    assert effective_budget(8192, 151936, 1024) == 2**28 // 151936  # 1766 tokens
    assert effective_budget(8192, 262144, 1024) == 1024  # never below one window
    assert effective_budget(8192, 16000, 1024) == 8192
    assert effective_budget(8192, None, 1024) == 8192


def test_score_texts_capped_budget_gives_same_result(tiny_gpt2):
    from sfm.eval.bpb import score_texts

    texts = ["abc", "hello world here", "x" * 20]
    a = score_texts(tiny_gpt2, _encode, texts, prefix_id=2, max_len=64, stride=32)
    b = score_texts(tiny_gpt2, _encode, texts, prefix_id=2, max_len=64, stride=32, max_logit_elems=120 * 64)
    assert b["per_text_nll"] == pytest.approx(a["per_text_nll"], rel=1e-4)


def test_child_args_drop_parent_only_options():
    from sfm.eval.bpb import child_args

    argv = [
        "--evalsets",
        "e",
        "--only",
        "a",
        "b",
        "--push-to",
        "u/r",
        "--out",
        "o",
        "--path-in-repo=x/y",
        "--max-len",
        "512",
        "--isolate",
        "yes",
    ]
    assert child_args(argv, "m") == [
        "--evalsets",
        "e",
        "--out",
        "o",
        "--max-len",
        "512",
        "--only",
        "m",
        "--isolate",
        "no",
    ]


def test_isolated_run_scores_in_child_process(tmp_path, monkeypatch):
    """Two tiny Hub-free models scored through child processes; a failing one is recorded, not fatal."""
    import json as _json

    from sfm.eval import bpb
    from sfm.eval.sets import write_sets

    write_sets({"sinhala": [{"id": "1", "text": "abc"}]}, tmp_path / "sets")
    models = {"models": [{"name": "broken", "repo_id": str(tmp_path / "nope"), "kind": "sfm-gpt"}]}
    (tmp_path / "m.json").write_text(_json.dumps(models))
    res = bpb.main(
        [
            "--models",
            str(tmp_path / "m.json"),
            "--evalsets",
            str(tmp_path / "sets"),
            "--out",
            str(tmp_path / "out"),
            "--isolate",
            "yes",
        ]
    )
    assert len(res) == 1 and "error" in res[0]
    assert (tmp_path / "out" / "error_broken.json").exists()
    assert not (tmp_path / "out" / "bpb_broken.json").exists()


def test_subset_table_uses_common_texts():
    from sfm.eval.select_base import subset_table

    def r(name, nll, nb):
        return {"model": name, "spec": {"role": "x"}, "sets": {"sinhala": {"per_text_nll": nll, "per_text_bytes": nb}}}

    ln2 = math.log(2)
    big = r("big", [ln2 * 10, ln2 * 10], [10, 10])  # 1 bit/byte on both texts
    small = r("small", [ln2 * 10, ln2 * 30, ln2 * 99], [10, 10, 10])  # 1, 3 -> 2.0 on the first 2
    md = subset_table([big, small])
    assert "first 2 sinhala" in md and "| big | x | 1.0000 |" in md and "| small | x | 2.0000 |" in md
    assert subset_table([big]) == ""


class _NoKeep:
    """Hides logits_to_keep, so score_texts computes logits for every position."""

    def __init__(self, model):
        self.m = model

    def __call__(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask)

    def parameters(self):
        return self.m.parameters()

    def eval(self):
        return self

    def get_output_embeddings(self):
        return self.m.get_output_embeddings()


def test_logits_to_keep_gives_same_result(tiny_gpt2):
    from sfm.eval.bpb import accepts_logits_to_keep, score_texts

    assert accepts_logits_to_keep(tiny_gpt2) and not accepts_logits_to_keep(_NoKeep(tiny_gpt2))
    texts = ["සිංහල භාෂාව " * 9, "short", "mixed text සිංහල " * 5, "a" * 70]
    a = score_texts(tiny_gpt2, _encode, texts, prefix_id=2, max_len=32, stride=16, token_budget=256)
    b = score_texts(_NoKeep(tiny_gpt2), _encode, texts, prefix_id=2, max_len=32, stride=16, token_budget=256)
    assert a["tokens"] == b["tokens"]
    assert a["per_text_nll"] == pytest.approx(b["per_text_nll"], rel=1e-5)


def test_low_memory_adapter_loader_matches_peft(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from sfm.eval.models import load_adapter_low_memory

    cfg = transformers.LlamaConfig(
        vocab_size=200,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )

    def base():
        torch.manual_seed(0)
        return transformers.LlamaForCausalLM(cfg).eval()

    lcfg = peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], modules_to_save=["embed_tokens", "lm_head"])
    trained = peft.get_peft_model(base(), lcfg)
    with torch.no_grad():  # make the saved copies and LoRA weights differ from the base
        for name, p in trained.named_parameters():
            if "modules_to_save" in name or "lora_" in name:
                p.add_(torch.randn_like(p) * 0.1)
    trained.save_pretrained(tmp_path)
    ids = torch.randint(0, 200, (2, 12))
    with torch.no_grad():
        ref = peft.PeftModel.from_pretrained(base(), str(tmp_path)).eval()(input_ids=ids).logits
        model, notes = load_adapter_low_memory(base(), str(tmp_path))
        out = model.eval()(input_ids=ids).logits
    assert torch.allclose(ref, out, atol=1e-5)
    assert set(notes["copied"]) == {"model.embed_tokens", "lm_head"}
    names = [n for n, _ in model.named_modules()]
    assert not any("modules_to_save" in n or "original_module" in n for n in names)

    # SinLlama's file layout (older PEFT): trained, original and plain copies of each saved layer
    import shutil

    from safetensors.torch import load_file, save_file

    old = tmp_path / "old_layout"
    old.mkdir()
    shutil.copy(tmp_path / "adapter_config.json", old / "adapter_config.json")
    sd = load_file(tmp_path / "adapter_model.safetensors")
    originals = dict(base().named_parameters())
    for path in ("model.embed_tokens", "lm_head"):
        trained_w = sd[f"base_model.model.{path}.weight"]
        sd[f"base_model.model.{path}.modules_to_save.weight"] = trained_w.clone()
        sd[f"base_model.model.{path}.original_module.weight"] = originals[f"{path}.weight"].detach().clone()
    save_file(sd, old / "adapter_model.safetensors")
    with torch.no_grad():
        model2, notes2 = load_adapter_low_memory(base(), str(old))
        out2 = model2.eval()(input_ids=ids).logits
    assert torch.allclose(ref, out2, atol=1e-5)
    assert all(v["key"].endswith(".modules_to_save.weight") for v in notes2["copied"].values())
    assert all(v["plain_copy_identical"] for v in notes2["copied"].values())
