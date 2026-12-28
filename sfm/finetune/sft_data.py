"""Instruction data for Phase 5: Aya rows -> cleaned, split, decontaminated, chat-formatted, packed.

Source: `CohereLabs/aya_dataset` (apache-2.0; docs/DATA_SOURCES.md), human-written prompt/answer
pairs. We use its Sinhala rows and its English rows; Aya's own test split has English rows but no
Sinhala ones, so the Sinhala held-out set is ours.

Steps (`build_sft_data`), each deterministic (no RNG state: choices come from hashes of the text):
  1. clean: strip, drop empty rows, drop exact duplicate (prompt, answer) pairs and keep at most
     `max_per_prompt` answers per identical prompt (some prompts, e.g. "tell a folk tale", repeat
     dozens of times);
  2. split: `heldout_sinhala` Sinhala rows are held out, chosen by a hash of the *prompt*, so all
     answers to one prompt land on the same side;
  3. decontaminate: drop any row whose prompt or answer shares a 50-character window with the
     benchmarks (Belebele, FLORES+, SinhalaMMLU) or our frozen test sets (sfm.decontam);
  4. script variants (training only): a `romanized_share` of the Sinhala training rows get an extra
     copy with prompt and answer romanized by sfm.romanize, a `mixed_share` an extra mixed-script
     copy (as in Phase 4; DECISIONS.md #5). Held-out rows get romanized and mixed versions too,
     which form the synthetic held-out sets;
  5. format with Gemma's chat turns and tokenize; the loss covers the answer and its end-of-turn
     token only (labels are -100 elsewhere);
  6. pack the examples, in a hash order, into blocks of `block_size` tokens (padding the rest), so
     training reuses the fixed-shape block pipeline of Phase 4. Examples longer than a block are
     dropped and counted.

The chat format is Gemma's (the base tokenizer has the turn tokens as single tokens):

    <bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{answer}<end_of_turn>\n
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

IGNORE = -100
SOT, EOT = "<start_of_turn>", "<end_of_turn>"
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'user' %}<start_of_turn>user\n{{ m['content'] }}<end_of_turn>\n"
    "{% elif m['role'] == 'assistant' %}<start_of_turn>model\n{{ m['content'] }}<end_of_turn>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)
LANGUAGES = {"Sinhala": "sinhala", "English": "english"}


@dataclass
class SFTDataConfig:
    heldout_sinhala: int = 500
    max_per_prompt: int = 3
    romanized_share: float = 0.15
    mixed_share: float = 0.10
    block_size: int = 1024
    seed: int = 1234


def _h(*parts: str) -> int:
    """A stable 64-bit hash (not Python's salted hash())."""
    return int.from_bytes(hashlib.sha1("\x1f".join(parts).encode("utf-8")).digest()[:8], "big")


def _unit(*parts: str) -> float:
    return _h(*parts) / 2**64


def aya_rows(paths: Iterable[str | Path]) -> list[dict]:
    """Sinhala and English rows of the Aya parquet files, as {prompt, answer, lang, source}."""
    import pyarrow.parquet as pq

    rows = []
    for p in paths:
        split = "test" if "test-" in Path(p).name else "train"
        t = pq.read_table(p, columns=["inputs", "targets", "language"]).to_pylist()
        for r in t:
            lang = LANGUAGES.get(r["language"])
            if lang:
                rows.append({"prompt": r["inputs"], "answer": r["targets"], "lang": lang, "source": f"aya-{split}"})
    return rows


def clean(rows: list[dict], max_per_prompt: int) -> tuple[list[dict], dict]:
    out, seen, per_prompt = [], set(), {}
    removed = {"empty": 0, "duplicate_pair": 0, "prompt_cap": 0}
    for r in rows:
        p, a = (r["prompt"] or "").strip(), (r["answer"] or "").strip()
        if not p or not a:
            removed["empty"] += 1
            continue
        if (p, a) in seen:
            removed["duplicate_pair"] += 1
            continue
        seen.add((p, a))
        n = per_prompt.get(p, 0)
        if n >= max_per_prompt:
            removed["prompt_cap"] += 1
            continue
        per_prompt[p] = n + 1
        out.append({**r, "prompt": p, "answer": a})
    return out, removed


def split_heldout(rows: list[dict], n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out about `n` Sinhala rows from aya-train, choosing whole prompts by hash.

    Prompts are taken in hash order until `n` rows are held out, so every answer to one prompt stays
    on one side. English rows of Aya's test split are held out as they are; other English rows train,
    except those whose prompt also occurs in the held-out rows (Aya's English test and train splits
    share some prompts), which are dropped.
    """
    si = [r for r in rows if r["lang"] == "sinhala" and r["source"] == "aya-train"]
    prompts = sorted({r["prompt"] for r in si}, key=lambda p: _h(str(seed), "heldout", p))
    count = {}
    for r in si:
        count[r["prompt"]] = count.get(r["prompt"], 0) + 1
    chosen, total = set(), 0
    for p in prompts:
        if total >= n:
            break
        chosen.add(p)
        total += count[p]
    train, held = [], []
    for r in rows:
        if r["source"] == "aya-test" or (r["lang"] == "sinhala" and r["prompt"] in chosen):
            held.append(r)
        else:
            train.append(r)
    held_prompts = {r["prompt"] for r in held}
    return [r for r in train if r["prompt"] not in held_prompts], held


def decontaminate(rows: list[dict], dc) -> tuple[list[dict], int]:
    kept = [r for r in rows if not (dc.matches(r["prompt"]) or dc.matches(r["answer"]))]
    return kept, len(rows) - len(kept)


def script_variants(rows: list[dict], cfg: SFTDataConfig, training: bool) -> list[dict]:
    """Romanized and mixed copies of Sinhala rows: a share of them for training, all of them held out."""
    from sfm.romanize import make_mixed, make_romanized

    out = []
    for r in rows:
        if r["lang"] != "sinhala":
            continue
        u = _unit(str(cfg.seed), "variant", r["prompt"], r["answer"])
        seed = _h(str(cfg.seed), "noise", r["prompt"], r["answer"]) % 2**31
        if not training or u < cfg.romanized_share:
            p, a = make_romanized(r["prompt"], seed), make_romanized(r["answer"], seed + 1)
            out.append({**r, "prompt": p, "answer": a, "lang": "romanized"})
        if not training or cfg.romanized_share <= u < cfg.romanized_share + cfg.mixed_share:
            p, a = make_mixed(r["prompt"], seed + 2), make_mixed(r["answer"], seed + 3)
            out.append({**r, "prompt": p, "answer": a, "lang": "mixed"})
    return out


def chat_prompt(prompt: str) -> str:
    """The text before the answer, as a string (inference). The tokenizer adds <bos> itself."""
    return f"{SOT}user\n{prompt}{EOT}\n{SOT}model\n"


def encode_example(
    encode: Callable[[str], list[int]], ids: dict[str, int], prompt: str, answer: str
) -> tuple[list[int], list[int], int]:
    """Token ids and labels of one example, built turn by turn (special tokens by id).

    Returns (input_ids, labels, n_prompt): labels are IGNORE for the prompt, the answer tokens and
    the closing end-of-turn token for the answer, IGNORE for the final newline.
    """
    head = [ids["bos"], ids["sot"], *encode(f"user\n{prompt}"), ids["eot"], *encode("\n"), ids["sot"]]
    head += encode("model\n")
    body = [*encode(answer), ids["eot"]]
    tail = encode("\n")
    x = head + body + tail
    y = [IGNORE] * len(head) + body + [IGNORE] * len(tail)
    return x, y, len(head)


def special_ids(tokenizer) -> dict[str, int]:
    out = {
        "bos": tokenizer.bos_token_id,
        "sot": tokenizer.convert_tokens_to_ids(SOT),
        "eot": tokenizer.convert_tokens_to_ids(EOT),
        "pad": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    unk = getattr(tokenizer, "unk_token_id", None)
    for k in ("sot", "eot"):
        if out[k] is None or out[k] == unk:
            raise ValueError(f"the tokenizer has no single token for {SOT if k == 'sot' else EOT}")
    return out


def pack(examples: list[tuple[list[int], list[int]]], block: int, pad_id: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy packing in the given order. Returns (input_ids, labels, examples dropped as too long)."""
    xs, ys, cur_x, cur_y, dropped = [], [], [], [], 0
    for x, y in examples:
        if len(x) > block:
            dropped += 1
            continue
        if len(cur_x) + len(x) > block:
            xs.append(cur_x)
            ys.append(cur_y)
            cur_x, cur_y = [], []
        cur_x, cur_y = cur_x + x, cur_y + y
    if cur_x:
        xs.append(cur_x)
        ys.append(cur_y)
    X = np.full((len(xs), block), pad_id, dtype=np.int32)
    Y = np.full((len(xs), block), IGNORE, dtype=np.int32)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        X[i, : len(x)], Y[i, : len(y)] = x, y
    return X, Y, dropped


def build_sft_data(
    rows: list[dict],
    encode: Callable[[str], list[int]],
    ids: dict[str, int],
    cfg: SFTDataConfig,
    out: str | Path,
    decontam=None,
) -> dict:
    """Write `blocks.npy`, `labels.npy`, `heldout.jsonl` and `meta.json` to `out`. Returns meta."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {"config": asdict(cfg), "rows_in": {}}
    for r in rows:
        meta["rows_in"][r["lang"]] = meta["rows_in"].get(r["lang"], 0) + 1
    rows, removed = clean(rows, cfg.max_per_prompt)
    train, held = split_heldout(rows, cfg.heldout_sinhala, cfg.seed)
    removed["heldout_prompt"] = len(rows) - len(train) - len(held)
    if decontam is not None:
        train, removed["decontam_train"] = decontaminate(train, decontam)
        held, removed["decontam_heldout"] = decontaminate(held, decontam)
    held_prompts = {r["prompt"] for r in held}
    leaked = [r for r in train if r["prompt"] in held_prompts]
    assert not leaked, f"{len(leaked)} training rows share a prompt with the held-out set"
    train = train + script_variants(train, cfg, training=True)
    held = held + script_variants(held, cfg, training=False)

    order = sorted(range(len(train)), key=lambda i: _h(str(cfg.seed), "order", train[i]["prompt"], train[i]["answer"]))
    examples = []
    for i in order:
        x, y, _ = encode_example(encode, ids, train[i]["prompt"], train[i]["answer"])
        examples.append((x, y))
    X, Y, dropped = pack(examples, cfg.block_size, ids["pad"])
    n_answer = int((Y != IGNORE).sum())
    np.save(out / "blocks.npy", X)
    np.save(out / "labels.npy", Y)
    with open(out / "heldout.jsonl", "w", encoding="utf-8") as f:
        for r in held:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    count = lambda rs: {k: sum(r["lang"] == k for r in rs) for k in ("sinhala", "romanized", "mixed", "english")}  # noqa: E731
    meta |= {
        "removed": removed,
        "train_examples": count(train),
        "heldout_examples": count(held),
        "dropped_too_long": dropped,
        "blocks": int(X.shape[0]),
        "block_size": cfg.block_size,
        "tokens": int(X.size),
        "answer_tokens": n_answer,
        "real_tokens": int(sum(len(x) for x, _ in examples if len(x) <= cfg.block_size)),
        "dropped_tokens": int(sum(len(x) for x, _ in examples if len(x) > cfg.block_size)),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_heldout(path: str | Path) -> dict[str, list[dict]]:
    """Held-out rows by set name: sinhala, romanized, mixed (synthetic) and english (Aya test)."""
    sets: dict[str, list[dict]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            sets.setdefault(r["lang"], []).append(r)
    return sets
