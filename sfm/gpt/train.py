"""Resumable training loop for SinhalaGPT.

    python -m sfm.gpt.train --tokens work/tokens --out work/gpt --preset small --max-tokens 400e6 \
        --max-minutes 660 --push-to <user>/sfm-sinhalagpt

* Mixed precision from `sfm.env.amp_dtype()`: fp16 + GradScaler on T4/P100, bf16 on Ampere+, fp32 on CPU.
* AdamW (decay on matrices only), linear warmup then cosine decay to `min_lr`, gradient clipping.
* Gradient accumulation: one optimiser step = batch_size x grad_accum windows of ctx_len tokens.
* Checkpoint (model, optimiser, scaler, step, log) every `--ckpt-minutes`, at the end, and before the
  deadline; pushed to the Hub when `--push-to` is set. On start, the latest checkpoint is loaded
  from `--out`, else pulled from the Hub, so rerunning the same command continues the run.
  Batches depend only on (seed, step) (see `sfm.gpt.data.Batches`), so a resumed run sees exactly
  the data an uninterrupted run would have seen.
* Logs to `<out>/log.jsonl` (and TensorBoard if installed): train loss, lr, grad norm, tokens/s,
  validation loss and validation bits per byte, and samples from fixed prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from sfm.env import Deadline, Every, amp_dtype, set_seed
from sfm.gpt.data import Batches, eval_windows, load_tokens

SAMPLE_PROMPTS = ["ශ්‍රී ලංකාව", "අද උදේ", "මම හෙට", "සිංහල භාෂාව"]


@dataclass
class TrainConfig:
    preset: str = "small"
    model_overrides: dict = field(default_factory=dict)
    batch_size: int = 32
    grad_accum: int = 4
    max_tokens: float = 400e6  # total training tokens; sets max_steps
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 300
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_windows: int = 200
    sample_every: int = 1000
    ckpt_minutes: float = 30.0
    seed: int = 1337
    compile: bool = False

    def tokens_per_step(self, ctx_len: int) -> int:
        return self.batch_size * self.grad_accum * ctx_len

    def max_steps(self, ctx_len: int) -> int:
        return max(1, int(self.max_tokens // self.tokens_per_step(ctx_len)))


def lr_at(step: int, cfg: TrainConfig, max_steps: int) -> float:
    """Linear warmup to lr, then cosine decay to min_lr at max_steps."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def build_model(cfg: TrainConfig, vocab_size: int):
    from sfm.gpt.model import GPT, preset

    return GPT(preset(cfg.preset, vocab_size=vocab_size, **cfg.model_overrides))


@dataclass
class State:
    step: int = 0
    tokens_seen: int = 0
    train_minutes: float = 0.0
    best_val_loss: float = float("inf")
    sessions: int = 0


def save_checkpoint(path: Path, model, opt, scaler, state: State, tcfg: TrainConfig) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    raw = getattr(model, "_orig_mod", model)
    torch.save(
        {
            "model": raw.state_dict(),
            "model_config": raw.cfg.to_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "state": asdict(state),
            "train_config": asdict(tcfg),
        },
        tmp,
    )
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the last good checkpoint


def load_model(path: str | Path, device="cpu"):
    """Load a SinhalaGPT from a training checkpoint or an exported folder (config.json + model.safetensors)."""
    import torch

    from sfm.gpt.model import GPT, GPTConfig

    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        cfg = GPTConfig(**json.loads((path / "config.json").read_text(encoding="utf-8")))
        model = GPT(cfg)
        sd = load_file(str(path / "model.safetensors"))
        sd["lm_head.weight"] = sd.get("lm_head.weight", sd["tok_emb.weight"])
        model.load_state_dict(sd)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = GPT(GPTConfig(**ck["model_config"]))
        model.load_state_dict(ck["model"])
    return model.to(device).eval()


def export_model(model, out_dir: Path, extra: dict | None = None) -> Path:
    """config.json + model.safetensors (tied lm_head stored once)."""
    from safetensors.torch import save_file

    raw = getattr(model, "_orig_mod", model)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in raw.state_dict().items()}
    if raw.cfg.tie_embeddings:
        sd.pop("lm_head.weight", None)
    save_file(sd, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps(raw.cfg.to_dict(), indent=1), encoding="utf-8")
    if extra:
        (out_dir / "training.json").write_text(json.dumps(extra, indent=1), encoding="utf-8")
    return out_dir


def evaluate(model, tokens: np.ndarray, ctx_len: int, n_windows: int, batch_size: int, device, autocast) -> float:
    """Mean next-token loss (nats) over a fixed set of validation windows."""
    import torch

    starts = eval_windows(tokens, ctx_len, n_windows)
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            win = np.stack([tokens[s : s + ctx_len + 1] for s in starts[i : i + batch_size]]).astype(np.int64)
            x = torch.from_numpy(win[:, :-1]).to(device)
            y = torch.from_numpy(win[:, 1:]).to(device)
            with autocast():
                _, loss = model(x, targets=y)
            total += loss.item() * y.numel()
            count += y.numel()
    model.train()
    return total / max(count, 1)


def _pull_checkpoint(repo: str, out: Path) -> bool:
    from sfm.hub import pull_folder

    try:
        got = pull_folder(repo, "checkpoint", out.parent / "_hub", repo_type="model")
    except Exception as e:  # noqa: BLE001  (offline, no access: start fresh, but say so)
        print(f"[train] could not pull checkpoint from {repo}: {type(e).__name__}: {e}")
        return False
    if got is None or not (got / "ckpt.pt").exists():
        return False
    out.mkdir(parents=True, exist_ok=True)
    for f in got.iterdir():
        os.replace(f, out / f.name)
    return True


def _push(out: Path, repo: str | None, message: str) -> None:
    if not repo:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    files = [p for p in ("ckpt.pt", "log.jsonl", "train_config.json") if (out / p).exists()]
    for name in files:
        api.upload_file(
            path_or_fileobj=str(out / name),
            path_in_repo=f"checkpoint/{name}",
            repo_id=repo,
            repo_type="model",
            commit_message=message,
        )


def train(
    tcfg: TrainConfig,
    tokens_dir: str | Path,
    out: str | Path,
    max_minutes: float = 660,
    push_to: str | None = None,
    tokenizer_spec: str | None = None,
    max_steps: int | None = None,
    device: str | None = None,
    stop_at_step: int | None = None,
) -> dict:
    """Train (or continue training) to max_steps. `stop_at_step` simulates an interrupted session."""
    import torch

    tokens_dir, out = Path(tokens_dir), Path(out)
    meta = json.loads((tokens_dir / "meta.json").read_text(encoding="utf-8"))
    train_tok = load_tokens(tokens_dir / "train.bin")
    val_tok = load_tokens(tokens_dir / "validation.bin") if (tokens_dir / "validation.bin").exists() else None
    val_bytes_per_token = (
        meta["splits"]["validation"]["bytes"] / meta["splits"]["validation"]["tokens"]
        if "validation" in meta.get("splits", {})
        else None
    )
    deadline = Deadline(max_minutes, margin_minutes=min(10.0, max_minutes * 0.1))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(tcfg.seed)

    ckpt = out / "ckpt.pt"
    if not ckpt.exists() and push_to:
        if _pull_checkpoint(push_to, out):
            print(f"[train] pulled checkpoint from {push_to}")
    model = build_model(tcfg, meta["vocab_size"]).to(device)
    ctx = model.cfg.ctx_len
    total_steps = max_steps or tcfg.max_steps(ctx)
    dtype = amp_dtype() if device.type == "cuda" else torch.float32
    use_scaler = dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    opt = torch.optim.AdamW(
        model.param_groups(tcfg.weight_decay), lr=tcfg.lr, betas=(tcfg.beta1, tcfg.beta2), fused=device.type == "cuda"
    )
    state = State()
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        state = State(**ck["state"])
        print(f"[train] resumed at step {state.step:,} ({state.tokens_seen / 1e6:.1f}M tokens)")
    state.sessions += 1
    (out).mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(
        json.dumps(
            {
                "train": asdict(tcfg),
                "model": model.cfg.to_dict(),
                "max_steps": total_steps,
                "tokens": meta,
                "params": model.num_params(),
                "amp_dtype": str(dtype),
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    def autocast():
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32)

    fwd = torch.compile(model) if tcfg.compile else model
    batches = Batches(train_tok, tcfg.batch_size, ctx, seed=tcfg.seed)
    tok_sp = None
    if tokenizer_spec:
        from sfm.tokenizer import load_tokenizer

        tok_sp = load_tokenizer(tokenizer_spec)
    log_f = (out / "log.jsonl").open("a", encoding="utf-8")
    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        tb = SummaryWriter(str(out / "tb"))
    except Exception:  # noqa: BLE001  tensorboard is optional
        pass

    def log(rec: dict) -> None:
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()
        if tb:
            for k, v in rec.items():
                if isinstance(v, (int, float)) and k != "step":
                    tb.add_scalar(k, v, rec["step"])

    def checkpoint(reason: str) -> None:
        save_checkpoint(ckpt, model, opt, scaler, state, tcfg)
        log_f.flush()
        _push(out, push_to, f"step {state.step} ({reason})")
        print(f"[train] checkpoint at step {state.step:,} ({reason})")

    print(
        f"[train] {model.num_params() / 1e6:.1f}M params, {total_steps:,} steps x "
        f"{tcfg.tokens_per_step(ctx):,} tokens, amp={dtype}, device={device}"
    )
    ckpt_timer = Every(tcfg.ckpt_minutes)
    model.train()
    t_last, tok_last = time.time(), state.tokens_seen
    stopped = "done"
    while state.step < total_steps:
        if deadline.should_stop():
            stopped = "deadline"
            break
        if stop_at_step is not None and state.step >= stop_at_step:
            stopped = "stop_at_step"
            break
        lr = lr_at(state.step, tcfg, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(tcfg.grad_accum):
            x, y = batches.get(state.step * tcfg.grad_accum + micro)
            x, y = torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)
            with autocast():
                _, loss = fwd(x, targets=y)
            loss = loss / tcfg.grad_accum
            loss_sum += loss.item()
            (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip))
        if scaler:
            scaler.step(opt)  # skips the update if gradients overflowed
            scaler.update()
        else:
            opt.step()
        state.step += 1
        state.tokens_seen += tcfg.tokens_per_step(ctx)

        if state.step % 10 == 0 or state.step == 1:
            dt = time.time() - t_last
            rec = {
                "step": state.step,
                "loss": round(loss_sum, 4),
                "lr": lr,
                "grad_norm": round(gnorm, 3),
                "tokens": state.tokens_seen,
                "tok_per_s": round((state.tokens_seen - tok_last) / max(dt, 1e-9)),
            }
            if scaler:
                rec["loss_scale"] = scaler.get_scale()
            log(rec)
            t_last, tok_last = time.time(), state.tokens_seen
            if state.step % 100 == 0:
                print(
                    f"[train] step {state.step:,}/{total_steps:,} loss {loss_sum:.3f} lr {lr:.2e} "
                    f"{rec['tok_per_s']:,} tok/s, {deadline.remaining_minutes():.0f} min left"
                )
        if val_tok is not None and (state.step % tcfg.eval_every == 0 or state.step == total_steps):
            vl = evaluate(model, val_tok, ctx, tcfg.eval_windows, tcfg.batch_size, device, autocast)
            rec = {"step": state.step, "val_loss": round(vl, 4), "tokens": state.tokens_seen}
            if val_bytes_per_token:
                rec["val_bpb"] = round(vl / (math.log(2) * val_bytes_per_token), 4)
            state.best_val_loss = min(state.best_val_loss, vl)
            log(rec)
            print(
                f"[train] step {state.step:,} val loss {vl:.4f}"
                + (f" bpb {rec['val_bpb']:.4f}" if "val_bpb" in rec else "")
            )
        if tok_sp and (state.step % tcfg.sample_every == 0 or state.step == total_steps):
            from sfm.gpt.generate import complete

            samples = {p: complete(model, tok_sp, p, max_new_tokens=40, seed=0) for p in SAMPLE_PROMPTS}
            log({"step": state.step, "samples": samples})
            model.train()
        if ckpt_timer():
            checkpoint("timer")
    state.train_minutes += deadline.elapsed_minutes()
    checkpoint(stopped)
    finished = state.step >= total_steps
    if finished:
        final = export_model(
            model,
            out / "final",
            {"state": asdict(state), "train": asdict(tcfg), "max_steps": total_steps, "tokens": meta},
        )
        if tokenizer_spec and tokenizer_spec.startswith("sp:"):
            import shutil

            shutil.copy(tokenizer_spec[3:], final / "tokenizer.model")  # export folder is self-contained
        if push_to:
            from sfm.hub import push_folder

            push_folder(final, push_to, "final", repo_type="model", message="final model")
    log_f.close()
    if tb:
        tb.close()
    return {"finished": finished, "stopped": stopped, **asdict(state), "max_steps": total_steps}


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True, help="folder with train.bin, validation.bin, meta.json")
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=None, help="JSON file with TrainConfig fields")
    p.add_argument("--preset", default=None)
    p.add_argument("--max-tokens", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="override (tests / smoke)")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=660)
    p.add_argument("--push-to", default=None)
    p.add_argument("--tokenizer", default=None, help="sp:<path> for samples during training")
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    fields = json.loads(Path(a.config).read_text(encoding="utf-8")) if a.config else {}
    for k in ("preset", "max_tokens", "batch_size", "grad_accum"):
        if getattr(a, k) is not None:
            fields[k] = getattr(a, k)
    res = train(TrainConfig(**fields), a.tokens, a.out, a.max_minutes, a.push_to, a.tokenizer, a.max_steps, a.device)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
