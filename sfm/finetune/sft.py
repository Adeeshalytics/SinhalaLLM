"""Phase 5: instruction tuning (SFT) with LoRA, adapter merging, answer scoring and generation.

Training reuses the Phase 4 loop (sfm.finetune.cpt.train_cpt): the packed instruction blocks of
sfm.finetune.sft_data come with a `labels.npy` that masks everything but the answers, and
`BlockDataset` reads it. So SFT gets the same fp16 + GradScaler handling, time-based checkpoints,
Hub pushes and exact resume as CPT. Settings: `sft_config`.

Merging (`merge_adapter`) runs on the CPU in float32 and saves float32 weights. bf16 keeps 8
mantissa bits, so many of the small weight changes a LoRA adapter makes would round away when
merged; float32 keeps them (DECISIONS.md #73). `merge_check` compares the merged model's logits with
the base model + adapter.

Answer BPB (`answer_bpb`): bits per byte of the answer text given the chat-formatted prompt, the
held-out measure of Phase 5. Both SFT runs share Gemma's tokenizer, but BPB keeps the number
comparable with everything else in the project.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from sfm.finetune.cpt import CPTConfig
from sfm.finetune.sft_data import CHAT_TEMPLATE, chat_prompt, encode_example, special_ids

LN2 = math.log(2)


def sft_config(train: dict, base_model: str, n_blocks: int, seed: int = 1234) -> CPTConfig:
    """Training settings of an SFT run: `train` is the "train" block of configs/sft_runs.json."""
    grad_accum = train["grad_accum"]
    steps = max(1, math.ceil(n_blocks * train["epochs"] / grad_accum))
    return CPTConfig(
        base_model=base_model,
        lora_r=train["lora_r"],
        lora_alpha=train["lora_alpha"],
        lr=train["lr"],
        warmup_steps=train["warmup_steps"],
        grad_accum=grad_accum,
        batch_size=1,
        max_steps=steps,
        eval_every=0,
        seed=seed,
    )


def merge_adapter(base: str, adapter: str, out: str | Path, token: str | None = None, chat: bool = False) -> Path:
    """Merge a LoRA adapter into its base model (float32, CPU) and save model + tokenizer to `out`.

    With chat=True the saved tokenizer gets Gemma's chat template (sfm.finetune.sft_data), so
    `apply_chat_template` and the GGUF converter know the turn format.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, token=token, attn_implementation="eager")
    model = PeftModel.from_pretrained(model, adapter, token=token).merge_and_unload()
    model.config.use_cache = True
    model.save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(adapter if Path(adapter).is_dir() else base, token=token)
    if chat:
        tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(out)
    del model
    return out


def merge_check(base: str, adapter: str, merged: str | Path, texts: list[str], token: str | None = None) -> dict:
    """Max |logit difference| between the merged model and base + adapter, on the CPU in float32."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(merged))
    kw = {"dtype": torch.float32, "attn_implementation": "eager"}
    a = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, token=token, **kw), adapter, token=token)
    b = AutoModelForCausalLM.from_pretrained(str(merged), **kw)
    worst, scale = 0.0, 0.0
    with torch.no_grad():
        for t in texts:
            ids = torch.tensor([tok.encode(t)])
            la, lb = a(input_ids=ids).logits, b(input_ids=ids).logits
            worst = max(worst, float((la - lb).abs().max()))
            scale = max(scale, float(la.abs().max()))
    del a, b
    return {"max_abs_logit_diff": worst, "max_abs_logit": scale, "texts": len(texts)}


def answer_bpb(model, tokenizer, rows: list[dict], token_budget: int = 8192) -> dict:
    """NLL of each answer's text tokens given its chat prompt; BPB over the answers' UTF-8 bytes.

    The end-of-turn token is not scored (it is not text). Per-row values allow paired bootstrap CIs.
    """
    import torch
    import torch.nn.functional as F

    ids = special_ids(tokenizer)

    def enc(t: str) -> list[int]:
        return tokenizer.encode(t, add_special_tokens=False)

    jobs = []
    for i, r in enumerate(rows):
        x, _, n_prompt = encode_example(enc, ids, r["prompt"], r["answer"])
        n_answer = len(enc(r["answer"]))
        jobs.append((i, x[: n_prompt + n_answer], n_prompt, n_answer))
    jobs.sort(key=lambda j: len(j[1]))
    from sfm.eval.bpb import effective_budget, output_vocab

    longest_job = max((len(j[1]) for j in jobs), default=1)
    token_budget = max(effective_budget(token_budget, output_vocab(model), longest_job), longest_job)
    device = next(model.parameters()).device
    nll = [0.0] * len(rows)
    model.eval()
    k = 0
    with torch.no_grad():
        while k < len(jobs):
            batch = [jobs[k]]
            k += 1
            while k < len(jobs) and len(jobs[k][1]) * (len(batch) + 1) <= token_budget:
                batch.append(jobs[k])
                k += 1
            longest = max(len(j[1]) for j in batch)
            inp = torch.full((len(batch), longest), ids["pad"], dtype=torch.long)
            att = torch.zeros((len(batch), longest), dtype=torch.long)
            for r, (_, x, _, _) in enumerate(batch):
                inp[r, : len(x)] = torch.tensor(x)
                att[r, : len(x)] = 1
            logits = model(input_ids=inp.to(device), attention_mask=att.to(device)).logits
            for r, (i, _x, n_prompt, n_answer) in enumerate(batch):
                pred = logits[r, n_prompt - 1 : n_prompt - 1 + n_answer].float()
                target = inp[r, n_prompt : n_prompt + n_answer].to(pred.device)
                nll[i] = F.cross_entropy(pred, target, reduction="sum").item()
            del logits
    n_bytes = [len(r["answer"].encode("utf-8")) for r in rows]
    return {
        "bpb": sum(nll) / (LN2 * max(sum(n_bytes), 1)),
        "texts": len(rows),
        "nll_nats": sum(nll),
        "bytes": sum(n_bytes),
        "per_text_nll": nll,
        "per_text_bytes": n_bytes,
        "finite": all(math.isfinite(v) for v in nll),
    }


GENERATION = {"do_sample": False, "max_new_tokens": 256, "batch_size": 1}  # recorded in samples.json


def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 256) -> list[str]:
    """Greedy answers to single-turn prompts in the chat format; stops at <end_of_turn> or <eos>.

    One prompt per call, never padded: in the first Kaggle run the left-padded rows of a batch came out
    garbled on the GPU (a junk first token on every model), while unpadded prompts were fine (DECISIONS.md #76).
    """
    import torch

    ids = special_ids(tokenizer)
    stop = [ids["eot"], tokenizer.eos_token_id]
    device = next(model.parameters()).device
    outs = []
    for p in prompts:
        enc = tokenizer([chat_prompt(p)], return_tensors="pt").to(device)  # adds <bos>
        with torch.no_grad():
            gen = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop,
                pad_token_id=ids["pad"],
            )
        outs.append(tokenizer.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip())
    return outs


def write_samples(path: str | Path, prompts: list[dict], answers: dict[str, list[str]]) -> None:
    """Markdown of each prompt with every model's answer, for reading (not a score)."""
    lines = [
        "# Phase 5 sample answers (greedy decoding, max 256 new tokens)",
        "",
        "Prompts from `configs/sft_prompts.json`, written for this check, not taken from any test set.",
        "A reading aid only: the measured results are the held-out answer BPB.",
    ]
    for i, p in enumerate(prompts):
        lines += ["", f"## {i + 1}. [{p['kind']}] {p['prompt']}"]
        for model, ans in answers.items():
            lines += ["", f"**{model}:**", "", ans[i].replace("\n", "  \n") or "(empty)"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_prompts(path: str | Path = "configs/sft_prompts.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["prompts"]
