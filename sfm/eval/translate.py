"""FLORES+ translation, English <-> Sinhala, scored with chrF++ (sacrebleu, word order 2).

Rules (pre-registered): 300 devtest sentences chosen by a hash of their id; 5 fixed examples from
dev (also by hash, at most 200 characters each); prompt lines `English: ...` / `Sinhala: ...` with a
blank line between examples; greedy decoding, one prompt per call (never padded, DECISIONS #76), at
most 200 new tokens, the output cut at its first newline. The same prompt for every model.
95% CIs: percentile bootstrap over sentences (corpus chrF++ recomputed on each resample).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

LABEL = {"eng": "English", "sin": "Sinhala"}
DIRECTIONS = ("eng-sin", "sin-eng")
N_SENTENCES = 300
N_SHOTS = 5
MAX_SHOT_CHARS = 200
GENERATION = {"do_sample": False, "max_new_tokens": 200, "batch_size": 1, "stop": "first newline"}


def _key(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def load_flores(path: str | Path) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r["text"] for r in (json.loads(x) for x in f if x.strip())}


def pick_sentences(eng: dict[int, str], sin: dict[int, str], n: int = N_SENTENCES, ns: str = "flores") -> list[dict]:
    ids = sorted(set(eng) & set(sin), key=lambda i: _key(f"{ns}:{i}"))[:n]
    return [{"id": i, "eng": eng[i], "sin": sin[i]} for i in ids]


def pick_shots(eng: dict[int, str], sin: dict[int, str], k: int = N_SHOTS) -> list[dict]:
    short = {i: t for i, t in eng.items() if len(t) <= MAX_SHOT_CHARS and len(sin.get(i, "x" * 999)) <= MAX_SHOT_CHARS}
    return pick_sentences(short, sin, k, ns="shot")


def few_shot_prompt(shots: list[dict], src: str, direction: str) -> str:
    s, t = direction.split("-")
    head = "".join(f"{LABEL[s]}: {x[s]}\n{LABEL[t]}: {x[t]}\n\n" for x in shots)
    return f"{head}{LABEL[s]}: {src}\n{LABEL[t]}:"


def first_line(text: str) -> str:
    return text.strip().split("\n")[0].strip()


def translate(model, tok, prompts: list[str], prefix_id: int, max_new_tokens: int = 200) -> list[str]:
    """Greedy continuation of each prompt, one at a time, cut at the first newline."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Newline(StoppingCriteria):
        def __init__(self, start: int):
            self.start = start

        def __call__(self, input_ids, scores, **kwargs):
            return "\n" in tok.decode(input_ids[0, self.start :].tolist())

    device = next(model.parameters()).device
    hf = getattr(tok, "tok", None)
    pad = hf.pad_token_id if hf is not None and hf.pad_token_id is not None else prefix_id
    outs = []
    for p in prompts:
        ids = torch.tensor([[prefix_id] + tok.encode(p)], device=device)
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad,
                stopping_criteria=StoppingCriteriaList([Newline(ids.shape[1])]),
            )
        outs.append(first_line(tok.decode(gen[0, ids.shape[1] :].tolist())))
    return outs


def _sc(m, stats: list[float]) -> float:
    return float(m._compute_score_from_stats(stats).score)


def _stats(hyps: list[str], refs: list[str]):
    from sacrebleu.metrics import CHRF

    m = CHRF(word_order=2)
    return m, np.asarray(m._extract_corpus_statistics(hyps, [refs]), dtype=float)


def chrf_with_ci(hyps: list[str], refs: list[str], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Corpus chrF++ and a percentile bootstrap CI over sentences."""
    m, st = _stats(hyps, refs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hyps), size=(n_boot, len(hyps)))
    boots = [_sc(m, st[i].sum(0).tolist()) for i in idx]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    score = _sc(m, st.sum(0).tolist())
    return {"chrf++": round(score, 2), "ci": [round(float(lo), 2), round(float(hi), 2)], "n": len(hyps)}


def paired_chrf_delta(hyps_a: list[str], hyps_b: list[str], refs: list[str], n_boot: int = 1000, seed: int = 0) -> dict:
    """chrF++(b) - chrF++(a) on the same sentences, paired bootstrap."""
    m, sa = _stats(hyps_a, refs)
    _, sb = _stats(hyps_b, refs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(refs), size=(n_boot, len(refs)))
    d = [_sc(m, sb[i].sum(0).tolist()) - _sc(m, sa[i].sum(0).tolist()) for i in idx]
    lo, hi = np.quantile(d, [0.025, 0.975])
    a, b = _sc(m, sa.sum(0).tolist()), _sc(m, sb.sum(0).tolist())
    return {
        "a": round(a, 2),
        "b": round(b, 2),
        "delta": round(b - a, 2),
        "ci": [round(float(lo), 2), round(float(hi), 2)],
    }


def evaluate(model, tok, info: dict, sents: list[dict], shots: list[dict], direction: str) -> dict:
    from sfm.eval.bpb import prefix_token

    s, t = direction.split("-")
    prompts = [few_shot_prompt(shots, x[s], direction) for x in sents]
    t0 = time.time()
    hyps = translate(model, tok, prompts, info.get("prefix_id", prefix_token(tok)), GENERATION["max_new_tokens"])
    refs = [x[t] for x in sents]
    return {
        "direction": direction,
        "generation": GENERATION,
        "shot_ids": [x["id"] for x in shots],
        "seconds": round(time.time() - t0, 1),
        **chrf_with_ci(hyps, refs),
        "rows": [{"id": x["id"], "hyp": h, "ref": r} for x, h, r in zip(sents, hyps, refs, strict=True)],
    }
