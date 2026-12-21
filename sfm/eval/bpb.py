"""Bits-per-byte (BPB): a tokenizer-independent language-modelling score.

    BPB = total negative log-likelihood in nats / (ln 2 * total UTF-8 bytes of the text)

Perplexity is per token, and models with different tokenizers split the same text into different
numbers of tokens, so perplexities are not comparable. Dividing the *total* NLL by the number of
bytes normalises by the text itself, so any two models can be compared on the same text.

Scoring details:
  * Each text gets one prefix token (the model's BOS, or EOS if it has no BOS), so the first
    real token is also predicted and every byte of the text is covered.
  * Texts longer than `max_len` tokens use sliding windows: window starts advance by `stride`,
    and each window scores only tokens not scored before, with at least max_len - stride tokens
    of left context. Every token is scored exactly once (tested).
  * Windows are batched under a token budget, further capped so batch_tokens x vocab stays under
    `max_logit_elems` (2^28, ~1 GiB in float32): Qwen's 152K and Gemma's 262K vocabularies make
    full logits large, and models often upcast them to float32. On a CUDA out-of-memory error the
    budget is halved and the set is rescored. Log-probabilities are computed in float32.

    python -m sfm.eval.bpb --models configs/models.json --only qwen2.5-0.5b --evalsets work/evalsets \
        --out work/results/bpb
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

LN2 = math.log(2)
MAX_LOGIT_ELEMS = 2**28


def output_vocab(model) -> int | None:
    """Size of the output layer (logits per position), or None if unknown."""
    try:
        emb = model.get_output_embeddings()
        if emb is not None:
            return int(emb.weight.shape[0])
    except (AttributeError, NotImplementedError):
        pass
    cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
    return getattr(cfg, "vocab_size", None)


def accepts_logits_to_keep(model) -> bool:
    """True if model(...) takes `logits_to_keep` (Hugging Face causal LMs, also under a PEFT wrapper)."""
    import inspect

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        return "logits_to_keep" in inspect.signature(getattr(base, "forward", base)).parameters
    except (TypeError, ValueError):
        return False


def effective_budget(token_budget: int, vocab: int | None, max_len: int, max_logit_elems: int = MAX_LOGIT_ELEMS) -> int:
    """Token budget per batch, capped by logits memory; never below one full window."""
    if vocab:
        token_budget = min(token_budget, max_logit_elems // vocab)
    return max(token_budget, max_len)


def bits_per_byte(nll_nats: float, n_bytes: int) -> float:
    return nll_nats / (LN2 * n_bytes)


def windows(n_ids: int, max_len: int, stride: int) -> list[tuple[int, int, int]]:
    """Windows (begin, end, n_new) over ids[0:n_ids], where ids[0] is the prefix token.

    Window ids[begin:end] scores its last n_new targets; over all windows targets 1..n_ids-1
    are each scored exactly once.
    """
    if not 0 < stride <= max_len:
        raise ValueError("need 0 < stride <= max_len")
    if n_ids < 2:
        return []
    spans, begin, prev_end = [], 0, 1
    while True:
        end = min(begin + max_len, n_ids)
        spans.append((begin, end, end - prev_end))
        prev_end = end
        if end == n_ids:
            return spans
        begin += stride


def score_texts(
    model,
    encode: Callable[[str], list[int]],
    texts: list[str],
    prefix_id: int,
    max_len: int = 1024,
    stride: int = 512,
    token_budget: int = 8192,
    device=None,
    max_logit_elems: int = MAX_LOGIT_ELEMS,
) -> dict:
    """Sum of NLL (nats) over all tokens of all texts, plus per-text values for bootstrap CIs."""
    import torch
    import torch.nn.functional as F

    device = device or next(model.parameters()).device
    token_budget = effective_budget(token_budget, output_vocab(model), max_len, max_logit_elems)
    keep_ok = accepts_logits_to_keep(model)  # logits only for scored positions: up to half the memory
    jobs = []  # (text index, window ids, n_new)
    n_tokens = [0] * len(texts)
    for ti, text in enumerate(texts):
        ids = [prefix_id] + encode(text)
        n_tokens[ti] = len(ids) - 1
        for b, e, n_new in windows(len(ids), max_len, stride):
            jobs.append((ti, ids[b:e], n_new))
    jobs.sort(key=lambda j: len(j[1]))

    nll = [0.0] * len(texts)
    model.eval()
    i = 0
    with torch.no_grad():
        while i < len(jobs):
            longest = len(jobs[i][1])
            batch = [jobs[i]]
            i += 1
            while i < len(jobs) and len(jobs[i][1]) * (len(batch) + 1) <= token_budget:
                batch.append(jobs[i])
                longest = len(jobs[i][1])
                i += 1
            inp = torch.zeros((len(batch), longest), dtype=torch.long)
            att = torch.zeros((len(batch), longest), dtype=torch.long)
            for r, (_, ids, _) in enumerate(batch):
                inp[r, : len(ids)] = torch.tensor(ids)
                att[r, : len(ids)] = 1
            inp, att = inp.to(device), att.to(device)
            # first position whose logits any row needs; logits_to_keep=k returns positions longest-k..longest-1
            off = min(len(ids) - 1 - n_new for _, ids, n_new in batch) if keep_ok else 0
            extra = {"logits_to_keep": longest - off} if keep_ok else {}
            out = model(input_ids=inp, attention_mask=att, **extra)
            logits = out.logits if hasattr(out, "logits") else out
            for r, (ti, ids, n_new) in enumerate(batch):
                n = len(ids)
                pred = logits[r, n - 1 - n_new - off : n - 1 - off].float()
                target = inp[r, n - n_new : n]
                nll[ti] += F.cross_entropy(pred, target, reduction="sum").item()
            del out, logits, inp, att

    n_bytes = [len(t.encode("utf-8")) for t in texts]
    total_nll, total_bytes = sum(nll), sum(n_bytes)
    return {
        "nll_nats": total_nll,
        "bytes": total_bytes,
        "tokens": sum(n_tokens),
        "bpb": bits_per_byte(total_nll, total_bytes),
        "nll_per_token": total_nll / max(sum(n_tokens), 1),
        "finite": math.isfinite(total_nll),
        "per_text_nll": nll,
        "per_text_bytes": n_bytes,
    }


def prefix_token(tok) -> int:
    for attr in ("bos_id", "eos_id"):
        v = getattr(tok, attr, None)
        if v is not None and v >= 0:
            return v
    raise ValueError(f"{tok.name}: tokenizer has neither BOS nor EOS")


def evaluate_model(
    spec: dict,
    sets: dict[str, list[dict]],
    max_len: int,
    stride: int,
    token_budget: int,
    max_texts: int | None,
    token: str | None,
) -> dict:
    from sfm.eval.models import load_causal_lm

    model, tok, info = load_causal_lm(spec, token)
    mem = _gpu_mem_gb()
    if mem is not None:
        info["gpu_mem_after_load_gb"] = mem
        print(f"[bpb] {spec['name']}: {mem:.2f} GB on the GPU after loading")
    if info.get("ctx_len") and info["ctx_len"] < max_len:  # models with a short context (SinhalaGPT: 512)
        max_len, stride = info["ctx_len"], min(stride, info["ctx_len"] // 2)
    prefix = info.get("prefix_id", prefix_token(tok))
    result = {"model": spec["name"], "spec": spec, "load": info, "max_len": max_len, "stride": stride, "sets": {}}
    for sname, items in sets.items():
        texts = [x["text"] for x in items][: spec.get("max_texts") or max_texts]
        t0 = time.time()
        r = _score_with_oom_retry(
            model, tok, texts, prefix, max_len, stride, token_budget, spec.get("max_logit_elems", MAX_LOGIT_ELEMS)
        )
        r["seconds"] = round(time.time() - t0, 1)
        r["texts"] = len(texts)
        result["sets"][sname] = r
        print(f"[bpb] {spec['name']:<20} {sname:<20} BPB={r['bpb']:.4f} tokens={r['tokens']:,} ({r['seconds']}s)")
        if not r["finite"]:
            break
    del model
    _free_gpu()
    return result


def _score_with_oom_retry(model, tok, texts, prefix, max_len, stride, token_budget, max_logit_elems=MAX_LOGIT_ELEMS):
    import torch

    budget = token_budget
    while True:
        try:
            r = score_texts(model, tok.encode, texts, prefix, max_len, stride, budget, max_logit_elems=max_logit_elems)
            r["token_budget"] = budget
            return r
        except torch.cuda.OutOfMemoryError:
            _free_gpu()
            if budget <= max_len:
                raise
            budget = max(max_len, budget // 2)
            print(f"[bpb] out of memory: retrying with token budget {budget}")


def _free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _gpu_mem_gb() -> float | None:
    try:
        import torch

        return round(torch.cuda.memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    except ImportError:
        return None


def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def child_args(argv: list[str], name: str) -> list[str]:
    """The parent's arguments for one model: drop --only/--push-to/--path-in-repo/--isolate and their values."""
    drop = {"--only", "--push-to", "--path-in-repo", "--isolate"}
    child, skip = [], False
    for x in argv:
        if x.startswith("--"):
            skip = x.split("=")[0] in drop
        if not skip:
            child.append(x)
    return [*child, "--only", name, "--isolate", "no"]


def _run_isolated(argv: list[str], spec: dict, path: Path, err_path: Path) -> dict:
    """Score one model in a child process (same arguments, --only <name>, no push); read its result file."""
    import os
    import subprocess

    cmd = [sys.executable, "-m", "sfm.eval.bpb", *child_args(argv, spec["name"])]
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    proc = subprocess.run(cmd, env=env, check=False)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if err_path.exists():
        return json.loads(err_path.read_text(encoding="utf-8"))
    res = {"model": spec["name"], "spec": spec, "error": f"child process exited with code {proc.returncode}"}
    print(f"[bpb] {spec['name']}: FAILED {res['error']}")
    return res


def main(argv: list[str] | None = None) -> list[dict]:
    from sfm.env import get_secret
    from sfm.eval.sets import load_sets

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="configs/models.json")
    p.add_argument("--only", nargs="*", default=None, help="model names to run (default: all enabled)")
    p.add_argument("--evalsets", required=True)
    p.add_argument("--sets", nargs="*", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--token-budget", type=int, default=8192)
    p.add_argument("--max-texts", type=int, default=None)
    p.add_argument("--push-to", default=None, help="HF dataset repo: upload results after each model")
    p.add_argument("--path-in-repo", default="phase2/bpb")
    p.add_argument(
        "--isolate",
        choices=["auto", "yes", "no"],
        default="auto",
        help="score each model in its own process (auto: when a GPU is present), so every model "
        "starts with an empty GPU",
    )
    a = p.parse_args(argv)

    token = get_secret("HF_TOKEN")
    specs = json.loads(Path(a.models).read_text(encoding="utf-8"))["models"]
    specs = [s for s in specs if (a.only is None and s.get("enabled", True)) or (a.only and s["name"] in a.only)]
    if any(s.get("dtype") == "4bit" for s in specs) or any(s.get("adapter") for s in specs):
        from sfm.env import ensure_packages

        ensure_packages({"bitsandbytes": "bitsandbytes>=0.46.1", "peft": "peft>=0.13"})
    sets = load_sets(a.evalsets, a.sets)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    isolate = a.isolate == "yes" or (a.isolate == "auto" and len(specs) > 1 and _has_cuda())
    results = []
    for spec in specs:
        path = out / f"bpb_{spec['name']}.json"
        err_path = out / f"error_{spec['name']}.json"
        if path.exists():
            print(f"[bpb] {spec['name']}: result exists, skipped")
            results.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        if isolate:
            res = _run_isolated(argv if argv is not None else sys.argv[1:], spec, path, err_path)
            if "error" not in res and a.push_to:
                from sfm.hub import push_folder

                push_folder(
                    out,
                    a.push_to,
                    a.path_in_repo,
                    token=token,
                    message=f"BPB {spec['name']}",
                    allow_patterns=["bpb_*.json"],
                    delete_patterns=[err_path.name],  # a stale failure record from an earlier run
                )
            results.append(res)
            continue
        try:
            res = evaluate_model(spec, sets, a.max_len, a.stride, a.token_budget, a.max_texts, token)
            if spec.get("dtype") == "float16" and not all(r["finite"] for r in res["sets"].values()):
                print(f"[bpb] {spec['name']}: non-finite loss in float16, rerunning in float32")
                res = evaluate_model(
                    {**spec, "dtype": "float32"}, sets, a.max_len, a.stride, a.token_budget, a.max_texts, token
                )
        except Exception as e:  # gated/missing model: record the error and continue with the others
            res = {"model": spec["name"], "spec": spec, "error": f"{type(e).__name__}: {str(e)[:500]}"}
            print(f"[bpb] {spec['name']}: FAILED {res['error']}")
        _free_gpu()  # after the except block, so the traceback no longer holds the failed model
        if "error" in res:
            err_path.write_text(json.dumps(res), encoding="utf-8")
        else:
            err_path.unlink(missing_ok=True)
            path.write_text(json.dumps(res), encoding="utf-8")
            if a.push_to:
                from sfm.hub import push_folder

                push_folder(
                    out,
                    a.push_to,
                    a.path_in_repo,
                    token=token,
                    message=f"BPB {spec['name']}",
                    allow_patterns=["bpb_*.json"],
                    delete_patterns=[err_path.name],  # a stale failure record from an earlier run
                )
        results.append(res)
    return results


if __name__ == "__main__":
    main()
