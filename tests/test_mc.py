"""Phase 6: multiple-choice loading and log-likelihood scoring (CPU; torch tests use a tiny Gemma 3)."""

from __future__ import annotations

import json

import pytest

from sfm import fixtures
from sfm.eval import mc


def enc(text: str) -> list[int]:
    """One id per character in 3..62 (a tiny model has a 64-token vocabulary)."""
    return [3 + (ord(c) % 60) for c in text]


def _belebele_row(i: int, ans: str = "2") -> dict:
    return {
        "link": "https://x",
        "question_number": i,
        "flores_passage": f"passage {i} " * 8,
        "question": f"q{i}?",
        "mc_answer1": "alpha",
        "mc_answer2": "beta",
        "mc_answer3": "gamma",
        "mc_answer4": "delta",
        "correct_answer_num": ans,
        "dialect": "sin_Sinh",
        "ds": "2023-05-03",
    }


def test_load_belebele(tmp_path):
    p = tmp_path / "sin_Sinh.jsonl"
    p.write_text("".join(json.dumps(_belebele_row(i, a)) + "\n" for i, a in [(1, "2"), (2, "4")]), encoding="utf-8")
    items = mc.load_belebele(p, "belebele_sin_Sinh")
    assert [it["answer"] for it in items] == [1, 3]
    assert items[0]["id"] == "belebele_sin_Sinh/0000"
    assert items[0]["context"] == ("passage 1 " * 8) + "\nQuestion: q1?\nAnswer:"
    assert items[0]["choices"] == ["alpha", "beta", "gamma", "delta"]


def test_load_mmlu_skips_fewshot(tmp_path):
    row = {"q_no": 7, "subject": "science", "category": "stem", "question": "Q?", "choices": list("abcd"), "answer": 4}
    (tmp_path / "science_stem_easy_f_1.json").write_text(json.dumps([row]), encoding="utf-8")
    (tmp_path / "Geography_easy_fewshot.json").write_text(json.dumps([row, row]), encoding="utf-8")
    items = mc.load_mmlu(sorted(tmp_path.glob("*.json")))
    assert len(items) == 1
    it = items[0]
    assert (it["id"], it["answer"], it["subject"], it["context"]) == (
        "science_stem_easy_f_1/7",
        3,
        "science",
        "Question: Q?\nAnswer:",
    )


def test_pick_and_ties():
    # per byte option 1 (-2/2 = -1) beats option 0 (-3/1); the total-score case is below
    assert mc.pick([-3.0, -2.0, -9.0, -9.0], [1, 2, 1, 1], "byte") == 1
    assert mc.pick([-3.0, -4.0, -9.0, -9.0], [1, 8, 1, 1], "byte") == 1
    assert mc.pick([-3.0, -4.0, -9.0, -9.0], [1, 8, 1, 1], "sum") == 0
    assert mc.pick([-1.0, -1.0, -1.0, -1.0], [1, 1, 1, 1], "byte") == 0  # ties -> lowest number
    assert mc.pick([0.0, -5.0, -5.0, -5.0], [0, 1, 1, 1], "byte") == 1  # an empty option is never picked
    rows = [{"logprob": [-1.0, -2.0, -3.0, -4.0], "n_bytes": [1, 1, 1, 1], "answer": a} for a in (0, 1)]
    assert mc.correct(rows) == [1, 0]
    assert mc.summarize(rows) == {"n": 2, "acc_byte": 0.5, "acc_sum": 0.5}


def test_encode_item_truncates_left():
    item = {"id": "x", "context": "abcdefghij" * 3, "choices": ["xy", "z", "", "uvw"]}
    ctx, opts = mc.encode_item(item, enc, prefix_id=2, max_len=12)
    assert ctx[0] == 2 and len(ctx) + 4 <= 12  # " uvw" is 4 tokens
    assert ctx[1:] == enc(item["context"])[-(len(ctx) - 1) :]
    assert opts[2] == [] and opts[0] == enc(" xy")
    with pytest.raises(ValueError):
        mc.encode_item(item, enc, prefix_id=2, max_len=5)


def _items(n: int, ctx_chars: int) -> list[dict]:
    return [
        {
            "id": f"t/{i}",
            "answer": i % 4,
            "context": ("context words " * 40)[: ctx_chars + i],
            "choices": ["one", "second option", "x", "four four"],
        }
        for i in range(n)
    ]


@pytest.mark.torch
@pytest.mark.parametrize("ctx_chars", [20, 150])  # 150 > the tiny model's 64-token sliding window
def test_cache_matches_full(ctx_chars):
    pytest.importorskip("transformers")
    model = fixtures.tiny_gemma3(64)
    items = _items(5, ctx_chars)
    full = mc.score_items(model, enc, items, prefix_id=2, max_len=256, method="full")
    cache = mc.score_items(model, enc, items, prefix_id=2, max_len=256, method="cache")
    for a, b in zip(full["rows"], cache["rows"], strict=True):
        assert a["logprob"] == pytest.approx(b["logprob"], abs=1e-3)
    auto = mc.score_items(model, enc, items, prefix_id=2, max_len=256, method="auto")
    assert auto["method"] == "cache" and auto["method_check"]["max_rel_diff"] < 1e-3


@pytest.mark.torch
def test_full_matches_bpb_scorer():
    """The option score equals what the Phase 2 BPB scorer gives for the same tokens."""
    pytest.importorskip("transformers")
    from sfm.eval.bpb import score_texts

    model = fixtures.tiny_gemma3(64)
    item = {"id": "a", "answer": 0, "context": "ctx", "choices": ["abc", "d", "ef", "ghij"]}
    res = mc.score_items(model, enc, [item], prefix_id=2, method="full")
    whole = score_texts(model, enc, ["ctx abc"], 2, max_len=64, stride=32)["nll_nats"]
    head = score_texts(model, enc, ["ctx"], 2, max_len=64, stride=32)["nll_nats"]
    assert res["rows"][0]["logprob"][0] == pytest.approx(-(whole - head), abs=1e-3)
    assert res["rows"][0]["n_bytes"] == [4, 2, 3, 5]


@pytest.mark.torch
def test_auto_uses_full_without_kv_cache():
    torch = pytest.importorskip("torch")

    class NoCache(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(64, 64)

        def forward(self, input_ids, attention_mask=None):
            return self.emb(input_ids)

    res = mc.score_items(NoCache(), enc, _items(2, 10), prefix_id=2, method="auto")
    assert res["method"] == "full" and res["method_check"] is None
    assert all(len(r["logprob"]) == 4 for r in res["rows"])


@pytest.mark.torch
def test_cache_path_under_peft():
    """sft-gemma is scored as Gemma + a LoRA adapter (PeftModel): the shared-context path must still be used."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(fixtures.tiny_gemma3(64), LoraConfig(r=4, target_modules=["q_proj", "v_proj"])).eval()
    res = mc.score_items(model, enc, _items(4, 120), prefix_id=2, max_len=256, method="auto")
    assert res["method"] == "cache", res["method_check"]
