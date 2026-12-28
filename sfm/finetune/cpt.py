"""Continued pretraining (CPT) of the base model with LoRA (Phase 4).

    python -m sfm.finetune.cpt --data work/mix --out work/cpt --max-minutes 660 --push-to <user>/sfm-cpt

Model: the base model (configs: DECISIONS.md #42) with LoRA (r=64, alpha=128) on every linear
layer of the transformer blocks. Options: train the whole embedding matrix (`train_embeddings`),
train only the rows of tokens added by sfm.finetune.tokext (`new_tokens`), 4-bit base weights
(QLoRA) or full fine-tuning (`method="full"`, small models only).

Precision on a T4 (no bf16): the frozen base weights stay in float32 and the forward pass runs
under float16 autocast with a GradScaler. Matrix products run in fp16, but the residual stream,
norms and softmax stay in fp32, which is what keeps Gemma 3 (trained in bf16) from overflowing.
`fp32_modules` runs named blocks fully in fp32: the mitigation the stability check falls back to.

Training uses the Hugging Face Trainer on packed blocks from sfm.finetune.cpt_data, with:
  - a checkpoint every `ckpt_minutes` and before the deadline, pushed to `<repo>/checkpoint/`;
    rerunning the same command pulls it and resumes (optimizer, scheduler, data order, RNG);
  - bits per byte on small per-script validation sets every `eval_every` steps (log.jsonl);
  - at the end, the adapter (and tokenizer) in `<out>/final`, pushed to the repo root.

`stability_check` runs the fp16 check that Phase 4 starts with (DECISIONS.md #44, #51).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from sfm.finetune.cpt_data import load_blocks, steps_for

FP16_MAX = 65504.0


@dataclass
class CPTConfig:
    base_model: str = "google/gemma-3-1b-pt"
    base_dtype: str = "float32"  # float32 | float16 | 4bit
    attn_implementation: str | None = "eager"  # Gemma 3 is trained with eager attention
    method: str = "lora"  # lora | full
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    target_modules: str | list = "all-linear"
    train_embeddings: bool = False  # whole embedding (and tied output layer) trainable
    lr: float = 2e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    batch_size: int = 1
    grad_accum: int = 32  # 1 x 32 x 1024 = 32,768 tokens per optimizer step
    max_tokens: int = 100_000_000
    max_steps: int | None = None  # overrides max_tokens (tests, stability check)
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    eval_every: int = 200  # optimizer steps; 0 = never
    logging_steps: int = 10
    ckpt_minutes: float = 30.0
    seed: int = 1234
    precision: str = "auto"  # auto | fp16 | bf16 | fp32
    fp32_modules: list = field(default_factory=list)  # e.g. ["model.layers.7.mlp"]
    gradient_checkpointing: bool = True

    def tokens_per_step(self, block_size: int) -> int:
        return self.batch_size * self.grad_accum * block_size

    def total_steps(self, block_size: int) -> int:
        return self.max_steps or steps_for(self.max_tokens, self.batch_size, self.grad_accum, block_size)


def amp_mode(cfg: CPTConfig) -> str | None:
    """'fp16', 'bf16' or None (fp32). 'auto' follows sfm.env.amp_dtype() on a GPU, fp32 on CPU."""
    import torch

    if cfg.precision == "fp32" or not torch.cuda.is_available():
        return None
    if cfg.precision in ("fp16", "bf16"):
        return cfg.precision
    from sfm.env import amp_dtype

    return "bf16" if amp_dtype() == torch.bfloat16 else "fp16"


def load_tokenizer(name: str, token: str | None = None):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, token=token)


def load_base(cfg: CPTConfig, token: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict = {"token": token}
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    if cfg.base_dtype == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = torch.float32
    else:
        kwargs["dtype"] = {"float32": torch.float32, "float16": torch.float16}[cfg.base_dtype]
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    model.config.use_cache = False
    return model


def run_in_fp32(model, names: list[str]) -> list[str]:
    """Run each named submodule without autocast, on fp32 inputs (the fp16 overflow mitigation)."""
    import torch

    done = []
    for name in names:
        module = model.get_submodule(name)
        if getattr(module, "_sfm_fp32", False):
            continue
        orig = module.forward

        def forward(*args, _orig=orig, **kwargs):
            dev = next((a.device.type for a in args if torch.is_tensor(a)), "cuda")
            with torch.autocast(device_type=dev, enabled=False):
                args = tuple(a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args)
                kwargs = {
                    k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in kwargs.items()
                }
                return _orig(*args, **kwargs)

        module.forward = forward
        module._sfm_fp32 = True
        done.append(name)
    return done


def build_model(cfg: CPTConfig, tokenizer, token: str | None = None, new_tokens: list[str] | None = None, model=None):
    """Base model (+ tokenizer extension) + LoRA. Returns (model, new_token_ids)."""
    model = model if model is not None else load_base(cfg, token)
    new_ids: list[int] = []
    if new_tokens:
        from sfm.finetune.tokext import extend

        new_ids = extend(tokenizer, model, new_tokens)
    if cfg.fp32_modules:
        run_in_fp32(model, cfg.fp32_modules)
    if cfg.method == "full":
        model.train()
        return model, new_ids
    from peft import LoraConfig, get_peft_model

    if cfg.base_dtype == "4bit":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    lcfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
        modules_to_save=["embed_tokens"] if cfg.train_embeddings else None,
        trainable_token_indices={"embed_tokens": new_ids} if (new_ids and not cfg.train_embeddings) else None,
    )
    model = get_peft_model(model, lcfg)
    return model, new_ids


class ActivationMonitor:
    """Records max |output| and non-finite counts of every Linear layer while active."""

    def __init__(self, model):
        self.model = model
        self.stats: dict[str, dict] = {}
        self.handles = []

    @staticmethod
    def clean(name: str) -> str:
        for prefix in ("base_model.model.",):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        return name.replace(".base_layer", "")

    def __enter__(self):
        import torch

        for name, m in self.model.named_modules():
            if isinstance(m, torch.nn.Linear) and "lora_" not in name:
                key = self.clean(name)

                def hook(_m, _inp, out, key=key):
                    if not torch.is_tensor(out):
                        return
                    o = out.detach()
                    finite = torch.isfinite(o)
                    s = self.stats.setdefault(key, {"max": 0.0, "nonfinite": 0, "dtype": str(o.dtype)})
                    s["nonfinite"] += int((~finite).sum())
                    if finite.any():
                        s["max"] = max(s["max"], float(o[finite].abs().max()))

                self.handles.append(m.register_forward_hook(hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


def mitigation_modules(activations: dict[str, dict], threshold: float = 2.0**14) -> list[str]:
    """Blocks (parents of Linear layers) whose outputs overflowed or came within 4x of the fp16 limit."""
    out = []
    for name, s in activations.items():
        if s["nonfinite"] > 0 or s["max"] >= threshold:
            parent = name.rsplit(".", 1)[0]
            if parent not in out:
                out.append(parent)
    return sorted(out)


class BlockDataset:
    """Packed blocks; labels equal the inputs, or come from `labels.npy` when the folder has one
    (Phase 5 instruction data: -100 outside the answers, sfm.finetune.sft_data)."""

    def __init__(self, data_dir: str | Path):
        self.blocks = load_blocks(data_dir)
        lp = Path(data_dir) / "labels.npy"
        self.labels = np.load(lp, mmap_mode="r") if lp.exists() else None
        if self.labels is not None and self.labels.shape != self.blocks.shape:
            raise ValueError(f"labels {self.labels.shape} do not match blocks {self.blocks.shape}")

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int) -> dict:
        import torch

        x = torch.from_numpy(np.asarray(self.blocks[i], dtype=np.int64))
        y = x.clone() if self.labels is None else torch.from_numpy(np.asarray(self.labels[i], dtype=np.int64))
        return {"input_ids": x, "labels": y}


def _encode_fn(tokenizer):
    return lambda t: tokenizer.encode(t, add_special_tokens=False)


def evaluate_bpb(model, tokenizer, val_sets: dict[str, list[dict]], max_len: int = 1024) -> dict[str, float]:
    """BPB per validation set (same protocol as sfm.eval.bpb: BOS prefix, sliding windows)."""
    import torch

    from sfm.eval.bpb import score_texts

    prefix = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    was_training = model.training
    out = {}
    with torch.no_grad():
        for name, items in val_sets.items():
            r = score_texts(model, _encode_fn(tokenizer), [x["text"] for x in items], prefix, max_len, max_len // 2)
            out[name] = round(r["bpb"], 4)
    model.train(was_training)
    return out


def _callback_class():
    from transformers import TrainerCallback

    from sfm.env import Every

    class SFMCallback(TrainerCallback):
        def __init__(
            self,
            cfg,
            out,
            tokens_per_step,
            deadline=None,
            push_to=None,
            val_sets=None,
            tokenizer=None,
            stop_at_step=None,
        ):
            self.cfg, self.out, self.tps = cfg, Path(out), tokens_per_step
            self.stop_at_step = stop_at_step
            self.deadline, self.push_to = deadline, push_to
            self.val_sets, self.tokenizer = val_sets, tokenizer
            self.every = Every(cfg.ckpt_minutes) if cfg.ckpt_minutes else None
            self.trainer = None
            self.stopped = False
            self.skipped: list[int] = []
            self.losses: list[tuple[int, float]] = []
            self.log_path = self.out / "log.jsonl"
            self.start_step, self.t0 = 0, time.time()

        def write(self, rec: dict) -> None:
            self.out.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        def _eval(self, model, step: int) -> None:
            if not self.val_sets:
                return
            t0 = time.time()
            res = evaluate_bpb(model, self.tokenizer, self.val_sets)
            self.write(
                {"step": step, "tokens": step * self.tps, "val_bpb": res, "eval_seconds": round(time.time() - t0)}
            )
            print(f"[cpt] step {step} val BPB {json.dumps(res)}")

        def on_train_begin(self, args, state, control, model=None, **kw):
            self.start_step, self.t0 = state.global_step, time.time()
            if state.global_step == 0 and self.cfg.eval_every:
                self._eval(model, 0)

        def on_step_end(self, args, state, control, model=None, **kw):
            acc = getattr(self.trainer, "accelerator", None)
            if acc is not None and acc.optimizer_step_was_skipped:
                self.skipped.append(state.global_step)
                self.write({"step": state.global_step, "skipped": True})
            done = state.global_step - self.start_step
            if done == 10 or (done > 10 and state.global_step % 100 == 0):
                rate = done * self.tps / max(time.time() - self.t0, 1e-9)
                hours = (state.max_steps - state.global_step) * self.tps / rate / 3600
                print(f"[cpt] step {state.global_step}: {rate:,.0f} tokens/s this session, about {hours:.1f} h to go")
            if self.cfg.eval_every and state.global_step % self.cfg.eval_every == 0:
                self._eval(model, state.global_step)
            if self.every is not None and self.every():
                control.should_save = True
            out_of_time = self.deadline is not None and self.deadline.should_stop()
            if self.stop_at_step is not None and state.global_step >= self.stop_at_step:
                out_of_time = True  # tests: simulate the session ending here
            if out_of_time and state.global_step < state.max_steps:
                print(f"[cpt] deadline: stopping at step {state.global_step}")
                control.should_save = True
                control.should_training_stop = True
                self.stopped = True

        def on_log(self, args, state, control, logs=None, **kw):
            logs = dict(logs or {})
            if "loss" in logs:
                self.losses.append((state.global_step, float(logs["loss"])))
            self.write({"step": state.global_step, "tokens": state.global_step * self.tps, **logs})

        def on_save(self, args, state, control, **kw):
            ckpt = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if self.log_path.exists():
                shutil.copy(self.log_path, ckpt / "log.jsonl")
            (ckpt / "cpt_config.json").write_text(json.dumps(asdict(self.cfg), indent=1), encoding="utf-8")
            if self.push_to:
                from sfm.hub import push_folder

                push_folder(
                    ckpt,
                    self.push_to,
                    "checkpoint",
                    repo_type="model",
                    message=f"checkpoint step {state.global_step}",
                    delete_patterns=["*"],
                    squash=True,
                )
                print(f"[cpt] checkpoint step {state.global_step} pushed to {self.push_to}")

    return SFMCallback


def latest_checkpoint(out: str | Path) -> Path | None:
    cks = sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def stale_checkpoint(ckpt: str | Path, cfg: CPTConfig) -> str | None:
    """Why `ckpt` cannot be resumed with `cfg`, or None if it can."""
    state = json.loads((Path(ckpt) / "trainer_state.json").read_text(encoding="utf-8"))
    got = state.get("train_batch_size")
    if got is not None and got != cfg.batch_size:
        return f"it took {got} blocks per micro-batch, not {cfg.batch_size} (several GPUs under DataParallel)"
    return None


def pull_checkpoint(repo: str, out: str | Path, token: str | None = None) -> Path | None:
    """Fetch `<repo>/checkpoint/` into `<out>/checkpoint-<step>`; None if there is none."""
    from sfm.hub import pull_folder

    out = Path(out)
    try:
        got = pull_folder(repo, "checkpoint", out / "_hub", repo_type="model", token=token)
    except Exception as e:  # noqa: BLE001  (no repo yet, offline: start fresh, but say so)
        print(f"[cpt] no checkpoint pulled from {repo}: {type(e).__name__}: {e}")
        return None
    if got is None or not (got / "trainer_state.json").exists():
        return None
    step = json.loads((got / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    dest = out / f"checkpoint-{step}"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(got), dest)
    if (dest / "log.jsonl").exists():  # continue the log where the checkpoint left it
        shutil.copy(dest / "log.jsonl", out / "log.jsonl")
    return dest


def make_trainer(cfg: CPTConfig, model, dataset, out: Path, callback, max_steps: int):
    from transformers import Trainer, TrainingArguments

    amp = amp_mode(cfg)
    args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": cfg.min_lr_ratio},
        warmup_steps=cfg.warmup_steps,
        max_steps=max_steps,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        logging_steps=cfg.logging_steps,
        logging_first_step=True,
        save_strategy="no",  # saving is time-based, from the callback
        save_total_limit=1,
        report_to="none",
        fp16=amp == "fp16",
        bf16=amp == "bf16",
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.gradient_checkpointing else None,
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        disable_tqdm=True,
        optim="adamw_torch",
    )
    if args.n_gpu > 1:  # see sfm.env.use_one_gpu and DECISIONS.md #61
        raise RuntimeError(
            f"{args.n_gpu} GPUs are visible: the Trainer would use nn.DataParallel, which copies the model "
            "every micro-batch and doubles the blocks per optimizer step. Set CUDA_VISIBLE_DEVICES=0 before "
            "CUDA is first used (sfm.env.use_one_gpu)."
        )
    trainer = Trainer(model=model, args=args, train_dataset=dataset, callbacks=[callback])
    callback.trainer = trainer
    return trainer


def train_cpt(
    cfg: CPTConfig,
    data_dir: str | Path,
    out: str | Path,
    tokenizer=None,
    val_sets: dict | None = None,
    max_minutes: float | None = None,
    push_to: str | None = None,
    token: str | None = None,
    new_tokens: list[str] | None = None,
    model=None,
    stop_at_step: int | None = None,
) -> dict:
    """Train (or resume) and, when finished, write `<out>/final`. Returns a summary dict."""
    from sfm.env import Deadline, set_seed

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(cfg.base_model, token)
    dataset = BlockDataset(data_dir)
    block = dataset.blocks.shape[1]
    max_steps = cfg.total_steps(block)
    tps = cfg.tokens_per_step(block)
    if max_steps * cfg.batch_size * cfg.grad_accum > len(dataset):
        print(f"[cpt] note: {max_steps} steps need more blocks than the {len(dataset):,} built; blocks repeat")
    resume = latest_checkpoint(out)
    if resume is None and push_to:
        resume = pull_checkpoint(push_to, out, token)
    why = stale_checkpoint(resume, cfg) if resume is not None else None
    if why:  # e.g. the first main session, which ran on two GPUs (DECISIONS.md #61)
        print(f"[cpt] not resuming from {resume.name}: {why}; starting again from step 0")
        for old in out.glob("checkpoint-*"):
            shutil.rmtree(old)
        (out / "log.jsonl").unlink(missing_ok=True)
        resume = None
    if resume is not None:
        print(f"[cpt] resuming from {resume}")
    model, new_ids = build_model(cfg, tokenizer, token, new_tokens, model=model)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    deadline = Deadline(max_minutes, margin_minutes=min(10.0, max_minutes / 4)) if max_minutes else None
    cb = _callback_class()(cfg, out, tps, deadline, push_to, val_sets, tokenizer, stop_at_step)
    trainer = make_trainer(cfg, model, dataset, out, cb, max_steps)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    seconds = time.time() - t0
    step = trainer.state.global_step
    finished = step >= max_steps and not cb.stopped
    result = {
        "finished": finished,
        "step": step,
        "start_step": cb.start_step,
        "max_steps": max_steps,
        "tokens": step * tps,
        "tokens_per_step": tps,
        "skipped_steps": cb.skipped,
        "seconds": round(seconds),
        "tokens_per_second": round((step - cb.start_step) * tps / max(seconds, 1e-9), 1),
        "new_token_ids": len(new_ids),
    }
    if finished:
        final = out / "final"
        trainer.save_model(str(final))
        tokenizer.save_pretrained(str(final))
        (final / "cpt_config.json").write_text(json.dumps(asdict(cfg), indent=1), encoding="utf-8")
        if cb.log_path.exists():
            shutil.copy(cb.log_path, final / "log.jsonl")
        if val_sets and cfg.eval_every and step % cfg.eval_every:
            cb._eval(model, step)
            shutil.copy(cb.log_path, final / "log.jsonl")
        if push_to:
            from sfm.hub import push_folder

            push_folder(final, push_to, "", repo_type="model", message="final adapter", squash=True)
        result["final_dir"] = str(final)
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


# ---------------------------------------------------------------- stability check (DECISIONS #44, #51)

CRITERIA = {
    "max_rel_loss_diff": 0.02,  # fp16-autocast vs fp32 forward loss, per batch
    "max_skipped_share": 0.10,  # optimizer steps skipped by the GradScaler
}


def assess(report: dict) -> list[str]:
    """Pre-registered pass rules. Returns the list of failures (empty = passed)."""
    fails = []
    for b in report["forward"]:
        if not math.isfinite(b["loss_amp"]):
            fails.append(f"forward loss not finite under {report['amp']} (batch {b['batch']})")
        elif b.get("loss_fp32") is not None and abs(b["loss_amp"] - b["loss_fp32"]) > CRITERIA[
            "max_rel_loss_diff"
        ] * abs(b["loss_fp32"]):
            fails.append(f"forward loss differs from fp32 by more than 2% (batch {b['batch']})")
    bad = sorted(n for n, s in report["activations"].items() if s["nonfinite"])
    if bad:
        fails.append(f"non-finite activations in {len(bad)} layers, e.g. {bad[:3]}")
    losses = [v for _, v in report["losses"]]
    if not losses or not all(math.isfinite(v) for v in losses):
        fails.append("training loss not finite")
    steps = report["steps"]
    skipped = report["skipped_steps"]
    if len(skipped) > CRITERIA["max_skipped_share"] * steps:
        fails.append(f"{len(skipped)} of {steps} optimizer steps skipped (fp16 overflow)")
    if any(s > steps / 2 for s in skipped):
        fails.append("optimizer steps still skipped in the second half")
    if len(losses) >= 4 and all(math.isfinite(v) for v in losses):
        q = max(1, len(losses) // 4)
        if sum(losses[-q:]) / q >= sum(losses[:q]) / q:
            fails.append("loss did not go down")
    return fails


def stability_check(
    cfg: CPTConfig,
    data_dir: str | Path,
    out: str | Path,
    steps: int = 100,
    compare_batches: int = 4,
    token: str | None = None,
    tokenizer=None,
    new_tokens: list[str] | None = None,
    model=None,
) -> dict:
    """Short fp16 run: forward losses vs fp32, activation ranges, `steps` optimizer steps. No Hub push."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").unlink(missing_ok=True)  # the callback appends; start this check's log afresh
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(cfg.base_model, token)
    model, _ = build_model(cfg, tokenizer, token, new_tokens, model=model)
    cuda = torch.cuda.is_available()
    if cuda and cfg.base_dtype != "4bit":
        model.to("cuda")
    device = next(model.parameters()).device
    amp = amp_mode(cfg)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp)
    blocks = load_blocks(data_dir)
    x = torch.from_numpy(np.asarray(blocks[:compare_batches], dtype=np.int64)).to(device)
    forward = []
    model.eval()
    with ActivationMonitor(model) as mon, torch.no_grad():
        for i in range(len(x)):
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp is not None):
                loss_amp = float(model(input_ids=x[i : i + 1], labels=x[i : i + 1]).loss)
            forward.append({"batch": i, "loss_amp": loss_amp})
    if cfg.base_dtype == "float32":
        with torch.no_grad():
            for i, b in enumerate(forward):
                b["loss_fp32"] = float(model(input_ids=x[i : i + 1], labels=x[i : i + 1]).loss)
    model.train()

    # warmup capped at a quarter of the check, so it reaches the full learning rate
    run = CPTConfig(
        **{
            **asdict(cfg),
            "max_steps": steps,
            "warmup_steps": min(cfg.warmup_steps, steps // 4),
            "eval_every": 0,
            "ckpt_minutes": 0,
            "logging_steps": 1,
        }
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    dataset = BlockDataset(data_dir)
    block = dataset.blocks.shape[1]
    cb = _callback_class()(run, out, run.tokens_per_step(block))
    trainer = make_trainer(run, model, dataset, out, cb, steps)
    t0 = time.time()
    trainer.train()
    seconds = time.time() - t0
    report = {
        "base_model": cfg.base_model,
        "amp": amp or "fp32",
        "base_dtype": cfg.base_dtype,
        "fp32_modules": cfg.fp32_modules,
        "steps": steps,
        "forward": forward,
        "activations": mon.stats,
        "max_activation": max((s["max"] for s in mon.stats.values()), default=0.0),
        "losses": cb.losses,
        "skipped_steps": cb.skipped,
        "seconds": round(seconds, 1),
        "tokens_per_second": round(steps * run.tokens_per_step(block) / seconds, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "criteria": CRITERIA,
    }
    report["failures"] = assess(report)
    report["passed"] = not report["failures"]
    report["suggested_fp32_modules"] = mitigation_modules(mon.stats)
    slim = {**report, "activations": {k: v for k, v in mon.stats.items() if v["nonfinite"] or v["max"] >= 2.0**12}}
    (out / "stability.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")
    del trainer, model
    import gc

    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return report


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder from sfm.finetune.cpt_data (blocks.npy)")
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=None, help="JSON file with CPTConfig fields")
    p.add_argument("--val-sets", default=None, help="folder of validation sets (sfm.eval.sets layout)")
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--push-to", default=None)
    p.add_argument("--stability-steps", type=int, default=0, help="run only the stability check")
    a = p.parse_args(argv)
    from sfm.env import get_secret

    fields = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else {}
    cfg = CPTConfig(**fields)
    token = get_secret("HF_TOKEN")
    if a.stability_steps:
        rep = stability_check(cfg, a.data, a.out, a.stability_steps, token=token)
        print(json.dumps({k: rep[k] for k in ("passed", "failures", "tokens_per_second", "peak_gpu_gb")}))
        return rep
    val = None
    if a.val_sets:
        from sfm.eval.sets import load_sets

        val = load_sets(a.val_sets)
    res = train_cpt(cfg, a.data, a.out, val_sets=val, max_minutes=a.max_minutes, push_to=a.push_to, token=token)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from sfm.env import use_one_gpu

    use_one_gpu()
    main()
