import json
import math

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from sfm.gpt.data import Batches, eval_windows, tokenize_split  # noqa: E402
from sfm.gpt.generate import filter_logits, generate  # noqa: E402
from sfm.gpt.model import (  # noqa: E402
    GPT,
    GPTConfig,
    apply_rope,
    expected_params,
    manual_attention,
    preset,
    rope_cache,
)
from sfm.gpt.train import TrainConfig, export_model, load_model, lr_at, train  # noqa: E402


def tiny(**kw):
    return GPTConfig(**{"vocab_size": 97, "n_layer": 2, "n_head": 2, "d_model": 32, "ctx_len": 32, **kw})


@pytest.mark.parametrize("cfg", [tiny(), tiny(tie_embeddings=False), preset("small", vocab_size=16000)])
def test_param_count_matches_formula(cfg):
    assert GPT(cfg).num_params() == expected_params(cfg)


def test_small_preset_size():
    n = GPT(preset("small", vocab_size=16000)).num_params()
    assert 15e6 < n < 20e6


def test_initial_loss_is_ln_vocab():
    torch.manual_seed(0)
    m = GPT(tiny(vocab_size=500))
    x, y = torch.randint(0, 500, (4, 32)), torch.randint(0, 500, (4, 32))
    _, loss = m(x, targets=y)  # random targets (with tied weights, targets == inputs would score lower)
    assert abs(loss.item() - math.log(500)) < 0.3


def test_sdpa_matches_manual_attention():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 10, 8) for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(manual_attention(q, k, v), ref, atol=1e-5)
    m1 = GPT(tiny(use_sdpa=True)).eval()
    m2 = GPT(tiny(use_sdpa=False)).eval()
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 97, (2, 20))
    assert torch.allclose(m1(x), m2(x), atol=1e-4)


def test_causal_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    m = GPT(tiny()).eval()
    x = torch.randint(0, 97, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 97
    assert torch.allclose(m(x)[0, :10], m(y)[0, :10], atol=1e-5)
    assert not torch.allclose(m(x)[0, 10:], m(y)[0, 10:])


def test_rope_is_relative_and_norm_preserving():
    cos, sin = rope_cache(64, 8, 10000.0)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(i, j):
        qi = apply_rope(q, cos[i : i + 1], sin[i : i + 1])
        kj = apply_rope(k, cos[j : j + 1], sin[j : j + 1])
        return (qi * kj).sum().item()

    assert score(5, 2) == pytest.approx(score(40, 37), abs=1e-4)  # depends only on i - j
    rq = apply_rope(q, cos[7:8], sin[7:8])
    assert rq.norm().item() == pytest.approx(q.norm().item(), rel=1e-5)


def test_tied_embeddings_share_storage():
    m = GPT(tiny())
    assert m.lm_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()


def test_overfits_one_batch():
    torch.manual_seed(0)
    m = GPT(tiny())
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 97, (4, 32))
    for _ in range(150):
        _, loss = m(x[:, :-1], targets=x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_lr_schedule():
    c = TrainConfig(lr=1e-3, min_lr=1e-4, warmup_steps=10)
    assert lr_at(0, c, 100) == pytest.approx(1e-4)
    assert lr_at(9, c, 100) == pytest.approx(1e-3)
    assert lr_at(100, c, 100) == pytest.approx(1e-4)
    assert 1e-4 < lr_at(55, c, 100) < 1e-3


def test_filter_logits():
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0]])
    assert torch.isinf(filter_logits(logits, top_k=2)).tolist() == [[True, False, False, True]]
    probs = torch.softmax(logits, -1)  # [.09, .64, .24, .03]
    kept = ~torch.isinf(filter_logits(logits, top_p=0.7))
    assert kept.tolist() == [[False, True, True, False]]
    assert probs[kept].sum() > 0.7


def test_generate_greedy_deterministic_and_stops_at_eos():
    torch.manual_seed(0)
    m = GPT(tiny())
    a = generate(m, [1, 2, 3], max_new_tokens=50, temperature=0)  # longer than ctx_len: context is cropped
    assert len(a) == 50 and a == generate(m, [1, 2, 3], max_new_tokens=50, temperature=0)
    assert generate(m, [1, 2, 3], 10, seed=1) == generate(m, [1, 2, 3], 10, seed=1)
    first = a[0]
    assert generate(m, [1, 2, 3], 10, temperature=0, eos_id=first) == []


class CharTok:
    vocab_size, bos_id, eos_id = 300, 2, 3

    def encode(self, t):
        return [ord(c) % 290 + 5 for c in t]


def test_tokenize_split_and_batches(tmp_path):
    stats = tokenize_split([("a", "abc"), ("b", "de")], CharTok(), tmp_path / "train.bin")
    arr = np.memmap(tmp_path / "train.bin", dtype=np.uint16, mode="r")
    assert stats == {"docs": 2, "tokens": 7, "bytes": 5}
    with pytest.raises(ValueError, match="no documents"):
        tokenize_split([], CharTok(), tmp_path / "empty.bin")
    assert arr[3] == 3 and arr[6] == 3  # EOS after each document
    toks = np.arange(1000, dtype=np.uint16)
    b = Batches(toks, 4, 16, seed=7)
    x, y = b.get(5)
    assert x.shape == (4, 16) and (y == x + 1).all()
    assert (b.get(5)[0] == Batches(toks, 4, 16, seed=7).get(5)[0]).all()
    assert not (b.get(5)[0] == b.get(6)[0]).all()
    assert list(eval_windows(toks, 100, 3)) == [0, 100, 200]


def _token_dir(tmp_path, n=20000):
    d = tmp_path / "tokens"
    d.mkdir()
    rng = np.random.default_rng(0)
    pattern = np.tile(np.arange(5, 45, dtype=np.uint16), n // 40)  # learnable: a repeating sequence
    pattern.tofile(d / "train.bin")
    pattern[:4000].tofile(d / "validation.bin")
    meta = {"vocab_size": 97, "eos_id": 3, "splits": {"validation": {"tokens": 4000, "bytes": 8000}}}
    (d / "meta.json").write_text(json.dumps(meta))
    del rng
    return d


def _cfg():
    return TrainConfig(
        preset="tiny",
        model_overrides={"ctx_len": 32},
        batch_size=4,
        grad_accum=2,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=5,
        eval_every=10,
        eval_windows=8,
        max_tokens=4 * 2 * 32 * 40,
        ckpt_minutes=1000,
    )


def test_train_learns_and_exports(tmp_path):
    d = _token_dir(tmp_path)
    res = train(_cfg(), d, tmp_path / "run", max_minutes=30, device="cpu")
    assert res["finished"] and res["step"] == 40
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    losses = [r["loss"] for r in log if "loss" in r]
    vals = [r for r in log if "val_loss" in r]
    assert losses[-1] < losses[0] - 1.0
    assert vals and "val_bpb" in vals[-1]
    m = load_model(tmp_path / "run" / "final")
    m2 = load_model(tmp_path / "run" / "ckpt.pt")
    x = torch.randint(0, 97, (1, 10))
    assert torch.allclose(m(x), m2(x))


def test_resume_matches_uninterrupted_run(tmp_path):
    d = _token_dir(tmp_path)
    full = train(_cfg(), d, tmp_path / "full", max_minutes=30, device="cpu")
    # interrupted after 20 of 40 steps, then the same command again
    first = train(_cfg(), d, tmp_path / "part", max_minutes=30, device="cpu", stop_at_step=20)
    assert first["step"] == 20 and not first["finished"]
    second = train(_cfg(), d, tmp_path / "part", max_minutes=30, device="cpu")
    assert second["step"] == 40 and second["sessions"] == 2
    a = load_model(tmp_path / "full" / "ckpt.pt")
    b = load_model(tmp_path / "part" / "ckpt.pt")
    for (k, va), vb in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
        assert torch.allclose(va, vb, atol=1e-5), k
    assert full["tokens_seen"] == second["tokens_seen"]


def test_export_roundtrip(tmp_path):
    m = GPT(tiny())
    export_model(m, tmp_path / "e")
    assert json.loads((tmp_path / "e" / "config.json").read_text())["d_model"] == 32
    m2 = load_model(tmp_path / "e")
    x = torch.randint(0, 97, (1, 8))
    assert torch.allclose(m.eval()(x), m2(x))


def test_works_with_bpb_scorer():
    from sfm.eval.bpb import score_texts

    m = GPT(tiny())
    r = score_texts(
        m, lambda t: [ord(c) % 90 + 5 for c in t], ["hello world", "x" * 70], prefix_id=3, max_len=32, stride=16
    )
    assert r["finite"] and r["tokens"] == 81


def test_report(tmp_path):
    from sfm.gpt.report import curves_chart, smooth, summary

    log = [
        {"step": i, "loss": 9 - i / 50, "tokens": i * 1000, "tok_per_s": 100, "loss_scale": 65536.0} for i in range(200)
    ]
    log += [{"step": 100, "val_loss": 7.0, "val_bpb": 1.1, "tokens": 100000}, {"step": 1, "samples": {"a": "b"}}]
    assert smooth([1, 2, 3, 4], 2) == [1, 1.5, 2.5, 3.5]
    s = summary(log)
    assert s["final_val_bpb"] == 1.1 and s["last_samples"] == {"a": "b"} and s["fp16_overflow_skips"] == 0
    assert curves_chart(log, tmp_path / "c.png").stat().st_size > 5000
