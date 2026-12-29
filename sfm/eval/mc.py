"""Multiple-choice accuracy by log-likelihood (Belebele, SinhalaMMLU), zero-shot.

Scoring rules (pre-registered in research/phase6_preregistration.md):
  * Prompt: Belebele `{passage}\\nQuestion: {question}\\nAnswer:`, SinhalaMMLU `Question: {question}\\nAnswer:`;
    English labels for every language and every model (the chat models get the same raw prompt).
  * Each option is scored as the continuation `" " + option` after the model's BOS (else EOS) and
    the prompt. Stored per option: total log-probability, tokens, UTF-8 bytes of the continuation.
  * Primary metric `acc_byte`: the option with the highest log-probability per byte. Also `acc_sum`:
    the highest total log-probability. Ties go to the lowest option number.
  * A prompt longer than the model window is cut from the left (the BOS stays).

Two scoring paths with the same result: `full` runs prompt + option as one sequence per option;
`cache` runs the prompt once and repeats its KV cache for the options (about 3x fewer tokens on
Belebele). `auto` checks `cache` against `full` on the first items and uses `full` if they differ
or the model has no KV cache (SinhalaGPT).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

N_CHOICES = 4
BELEBELE_FILES = {
    "belebele_sin_Sinh": "data/sin_Sinh.jsonl",
    "belebele_sin_Latn": "data/sin_Latn.jsonl",
    "belebele_eng_Latn": "data/eng_Latn.jsonl",
}
MMLU_SET = "sinhala_mmlu"
TASKS = (*BELEBELE_FILES, MMLU_SET)
CHECK_ITEMS = 4  # items scored both ways by method="auto"


def belebele_prompt(passage: str, question: str) -> str:
    return f"{passage}\nQuestion: {question}\nAnswer:"


def mmlu_prompt(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def load_belebele(path: str | Path, set_name: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(x for x in f if x.strip()):
            r = json.loads(line)
            items.append(
                {
                    "id": f"{set_name}/{i:04d}",
                    "set": set_name,
                    "context": belebele_prompt(r["flores_passage"], r["question"]),
                    "choices": [r[f"mc_answer{k}"] for k in range(1, N_CHOICES + 1)],
                    "answer": int(r["correct_answer_num"]) - 1,
                }
            )
    return items


def load_mmlu(paths: list[str | Path]) -> list[dict]:
    """SinhalaMMLU JSON files (lists of {q_no, subject, question, choices, answer 1-4}); few-shot files skipped."""
    items = []
    for p in sorted(Path(x) for x in paths):
        if "fewshot" in p.name:
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            if len(r["choices"]) != N_CHOICES:
                raise ValueError(f"{p.name} q{r['q_no']}: {len(r['choices'])} choices")
            items.append(
                {
                    "id": f"{p.stem}/{r['q_no']}",
                    "set": MMLU_SET,
                    "subject": r["subject"],
                    "context": mmlu_prompt(r["question"]),
                    "choices": list(r["choices"]),
                    "answer": int(r["answer"]) - 1,
                }
            )
    return items


def encode_item(item: dict, encode: Callable[[str], list[int]], prefix_id: int, max_len: int):
    """(context ids with the prefix token, [option ids]); the context is cut from the left to fit max_len."""
    ctx = [prefix_id] + encode(item["context"])
    opts = [encode(" " + c) if c else [] for c in item["choices"]]
    longest = max(len(o) for o in opts)
    room = max_len - longest
    if room < 2:
        raise ValueError(f"{item['id']}: an option of {longest} tokens does not fit in {max_len}")
    if len(ctx) > room:
        ctx = [ctx[0]] + ctx[len(ctx) - room + 1 :]
    return ctx, opts


def pick(logprob: list[float], n_bytes: list[int], norm: str = "byte") -> int:
    """Predicted option: highest log-probability per byte (norm="byte") or in total ("sum"); ties -> lowest."""
    if norm == "byte":
        scores = [lp / b if b else -math.inf for lp, b in zip(logprob, n_bytes, strict=True)]
    elif norm == "sum":
        scores = [lp if b else -math.inf for lp, b in zip(logprob, n_bytes, strict=True)]
    else:
        raise ValueError(norm)
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def correct(rows: list[dict], norm: str = "byte") -> list[int]:
    return [int(pick(r["logprob"], r["n_bytes"], norm) == r["answer"]) for r in rows]


# ---------------------------------------------------------------- scoring


def _score_full(model, jobs: list[tuple[list[int], int]], token_budget: int) -> list[float]:
    """Total log-probability of the last n tokens of each id list, batched under a token budget."""
    import torch
    import torch.nn.functional as F

    from sfm.eval.bpb import accepts_logits_to_keep, effective_budget, output_vocab

    device = next(model.parameters()).device
    longest_job = max(len(ids) for ids, _ in jobs)
    budget = effective_budget(token_budget, output_vocab(model), longest_job)
    keep_ok = accepts_logits_to_keep(model)
    order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][0]))
    out_lp = [0.0] * len(jobs)
    i = 0
    with torch.no_grad():
        while i < len(order):
            batch = [order[i]]
            i += 1
            while i < len(order) and len(jobs[order[i]][0]) * (len(batch) + 1) <= budget:
                batch.append(order[i])
                i += 1
            longest = max(len(jobs[j][0]) for j in batch)
            inp = torch.zeros((len(batch), longest), dtype=torch.long)
            att = torch.zeros((len(batch), longest), dtype=torch.long)
            for r, j in enumerate(batch):
                ids = jobs[j][0]
                inp[r, : len(ids)] = torch.tensor(ids)
                att[r, : len(ids)] = 1
            inp, att = inp.to(device), att.to(device)
            off = min(len(jobs[j][0]) - 1 - jobs[j][1] for j in batch) if keep_ok else 0
            extra = {"logits_to_keep": longest - off} if keep_ok else {}
            out = model(input_ids=inp, attention_mask=att, **extra)
            logits = out.logits if hasattr(out, "logits") else out
            for r, j in enumerate(batch):
                ids, n = jobs[j]
                pred = logits[r, len(ids) - 1 - n - off : len(ids) - 1 - off].float()
                out_lp[j] = -F.cross_entropy(pred, inp[r, len(ids) - n : len(ids)], reduction="sum").item()
            del out, logits, inp, att
    return out_lp


def _score_cached(model, ctx: list[int], opts: list[list[int]]) -> list[float]:
    """Run the context once, repeat its KV cache for the options, score each option."""
    import torch

    device = next(model.parameters()).device
    live = [k for k, o in enumerate(opts) if o]
    res = [0.0] * len(opts)
    if not live:
        return res
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ctx], device=device), use_cache=True, logits_to_keep=1)
        first = torch.log_softmax(out.logits[0, -1].float(), -1)
        cache = out.cache if getattr(out, "cache", None) is not None else out.past_key_values
        cache.batch_repeat_interleave(len(live))
        longest = max(len(opts[k]) for k in live)
        inp = torch.zeros((len(live), longest), dtype=torch.long)
        att = torch.zeros((len(live), len(ctx) + longest), dtype=torch.long)
        att[:, : len(ctx)] = 1
        for r, k in enumerate(live):
            inp[r, : len(opts[k])] = torch.tensor(opts[k])
            att[r, len(ctx) : len(ctx) + len(opts[k])] = 1
        out2 = model(
            input_ids=inp.to(device), attention_mask=att.to(device), use_cache=True, **{_cache_arg(model): cache}
        )
        lp = torch.log_softmax(out2.logits.float(), -1)
        for r, k in enumerate(live):
            o = opts[k]
            total = first[o[0]].item()
            if len(o) > 1:
                total += (
                    lp[r, torch.arange(len(o) - 1, device=lp.device), torch.tensor(o[1:], device=lp.device)]
                    .sum()
                    .item()
                )
            res[k] = total
        del out, out2, lp, cache
    return res


def _cache_arg(model) -> str | None:
    """The forward() argument that takes a KV cache: `cache` (transformers >= 5.x) or `past_key_values`."""
    import inspect

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        params = inspect.signature(base.forward).parameters
    except (TypeError, ValueError, AttributeError):
        return None
    return next((a for a in ("cache", "past_key_values") if a in params), None)


def _has_kv_cache(model) -> bool:
    return _cache_arg(model) is not None


def _agree(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) / (1.0 + abs(y)) for x, y in zip(a, b, strict=True))


def score_items(
    model,
    encode: Callable[[str], list[int]],
    items: list[dict],
    prefix_id: int,
    max_len: int = 1024,
    method: str = "auto",
    token_budget: int = 8192,
    tolerance: float = 2e-3,
) -> dict:
    """Score every option of every item. Returns {"method", "method_check", "rows": [...]}."""
    encoded = [encode_item(it, encode, prefix_id, max_len) for it in items]
    check = None
    if method == "auto":
        method = "full"
        if _has_kv_cache(model):
            k = min(CHECK_ITEMS, len(items))
            try:
                diffs = []
                for ctx, opts in encoded[:k]:
                    full = _score_full(model, [(ctx + o, len(o)) for o in opts if o], token_budget)
                    cached = [x for x, o in zip(_score_cached(model, ctx, opts), opts, strict=True) if o]
                    diffs.append(_agree(cached, full))
                check = {"items": k, "max_rel_diff": max(diffs) if diffs else 0.0, "tolerance": tolerance}
                method = "cache" if check["max_rel_diff"] <= tolerance else "full"
            except Exception as e:  # cache API differs in this transformers version
                check = {"items": k, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    rows = []
    if method == "full":
        jobs, where = [], []
        for i, (ctx, opts) in enumerate(encoded):
            for k, o in enumerate(opts):
                if o:
                    jobs.append((ctx + o, len(o)))
                    where.append((i, k))
        lps = _score_full(model, jobs, token_budget) if jobs else []
        per = [[0.0] * len(opts) for _, opts in encoded]
        for (i, k), lp in zip(where, lps, strict=True):
            per[i][k] = lp
    elif method == "cache":
        per = [_score_cached(model, ctx, opts) for ctx, opts in encoded]
    else:
        raise ValueError(method)
    for it, (ctx, opts), lp in zip(items, encoded, per, strict=True):
        row = {
            "id": it["id"],
            "answer": it["answer"],
            "logprob": [round(x, 5) for x in lp],
            "n_tokens": [len(o) for o in opts],
            "n_bytes": [len((" " + c).encode("utf-8")) if c else 0 for c in it["choices"]],
            "ctx_tokens": len(ctx),
        }
        if "subject" in it:
            row["subject"] = it["subject"]
        rows.append(row)
    return {"method": method, "method_check": check, "rows": rows}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "acc_byte": round(sum(correct(rows, "byte")) / max(n, 1), 4),
        "acc_sum": round(sum(correct(rows, "sum")) / max(n, 1), 4),
    }


def evaluate(model, tok, info: dict, items: list[dict], method: str = "auto", max_len: int = 1024) -> dict:
    """Score one task for a loaded model; the result file's content."""
    from sfm.eval.bpb import prefix_token

    if info.get("ctx_len"):
        max_len = min(max_len, info["ctx_len"])
    t0 = time.time()
    res = score_items(model, tok.encode, items, info.get("prefix_id", prefix_token(tok)), max_len, method)
    res["seconds"] = round(time.time() - t0, 1)
    res["max_len"] = max_len
    res.update(summarize(res["rows"]))
    return res
