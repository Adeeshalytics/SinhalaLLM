"""Runtime environment helpers: secrets, platform detection, deadlines, seeding.

Works the same on Kaggle, Colab and a laptop, so notebooks and scripts never
hard-code where secrets come from.
"""

from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass, field


def runtime() -> str:
    """Return 'kaggle', 'colab' or 'local'."""
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.isdir("/kaggle/working"):
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules:
        return "colab"
    return "local"


def get_secret(name: str, default: str | None = None, required: bool = False) -> str | None:
    """Look up a secret: environment variable, then Kaggle secrets, then Colab userdata.

    The value is never printed or logged.
    """
    value = os.environ.get(name) or None
    if value is None:
        try:  # Kaggle
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

            value = UserSecretsClient().get_secret(name) or None
        except Exception:
            value = None
    if value is None:
        try:  # Colab
            from google.colab import userdata  # type: ignore[import-not-found]

            value = userdata.get(name) or None
        except Exception:
            value = None
    if value is None:
        value = default
    if value is None and required:
        raise RuntimeError(
            f"Secret {name!r} not found. Set it as an environment variable, a Kaggle secret "
            f"(Add-ons > Secrets) or a Colab secret. See docs/RUNBOOK.md."
        )
    return value


def hf_login(token: str | None = None) -> str:
    """Log in to the Hugging Face Hub and return the username."""
    from huggingface_hub import HfApi, login

    token = token or get_secret("HF_TOKEN", required=True)
    login(token=token, add_to_git_credential=False)
    return HfApi(token=token).whoami()["name"]


@dataclass
class Deadline:
    """Wall-clock budget for a job, so GPU runs stop cleanly before Kaggle kills them.

    `max_minutes` is the total budget; `margin_minutes` is reserved for the final
    checkpoint + Hub upload. Use `should_stop()` in the training loop.
    """

    max_minutes: float
    margin_minutes: float = 10.0
    start: float = field(default_factory=time.monotonic)

    def elapsed_minutes(self) -> float:
        return (time.monotonic() - self.start) / 60.0

    def remaining_minutes(self) -> float:
        return self.max_minutes - self.elapsed_minutes()

    def should_stop(self) -> bool:
        return self.remaining_minutes() <= self.margin_minutes


class Every:
    """Fires at most once per `minutes` (e.g. checkpoint every 30 minutes)."""

    def __init__(self, minutes: float):
        self.seconds = minutes * 60.0
        self.last = time.monotonic()

    def __call__(self) -> bool:
        now = time.monotonic()
        if now - self.last >= self.seconds:
            self.last = now
            return True
        return False


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch if they are installed."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def use_one_gpu() -> bool:
    """Show this process only the first GPU, unless CUDA_VISIBLE_DEVICES is already set.

    Kaggle's "GPU T4 x2" shows two GPUs, and the Hugging Face Trainer then wraps the model in
    nn.DataParallel: each micro-batch copies the whole model to the second GPU and an optimizer
    step takes twice the configured blocks (DECISIONS.md #61). Takes effect only if called before
    CUDA is first used in the process. Returns True if it set the variable.
    """
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return False
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return False  # too late; sfm.finetune.cpt refuses to train on several GPUs
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    return True


def has_native_bf16(capability: tuple[int, int]) -> bool:
    """bf16 tensor cores need compute capability >= 8.0 (Ampere). T4 is 7.5, P100 is 6.0.

    Do not use `torch.cuda.is_bf16_supported()` for this: recent torch returns True on a T4
    (verified on Kaggle, torch 2.11) because bf16 can be emulated, which is much slower.
    """
    return tuple(capability) >= (8, 0)


def amp_dtype():
    """Mixed-precision dtype for this GPU: bf16 on Ampere+, else fp16 (use with GradScaler)."""
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if has_native_bf16(torch.cuda.get_device_capability(0)) else torch.float16


def device_report() -> dict:
    """Summary of the compute available, for logs and notebook headers."""
    info: dict = {"runtime": runtime(), "python": sys.version.split()[0]}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            cap = torch.cuda.get_device_capability(0)
            info["compute_capability"] = f"{cap[0]}.{cap[1]}"
            info["bf16_native"] = has_native_bf16(cap)
            info["amp_dtype"] = "bfloat16" if info["bf16_native"] else "float16"
            # torch>=2.x reports True on T4 because bf16 can be emulated; kept for reference only.
            info["torch_says_bf16"] = torch.cuda.is_bf16_supported()
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        info["torch"] = None
    return info


def ensure_packages(requirements: dict[str, str]) -> list[str]:
    """Install missing packages on Kaggle/Colab ({import name: pip requirement}); returns what was installed.

    Kaggle keeps running whichever copy of a notebook the owner imported, so packages a job needs are
    installed by the repo code (always fresh) rather than only by a notebook cell. Must run before
    `transformers` is imported: it checks for optional packages such as bitsandbytes once, at import.
    Locally nothing is installed; a missing package raises later with its own message.
    """
    import importlib.util
    import subprocess
    import sys

    missing = {k: v for k, v in requirements.items() if importlib.util.find_spec(k) is None}
    if not missing or runtime() not in ("kaggle", "colab"):
        return []
    if "transformers" in sys.modules:
        print("[env] warning: transformers is already imported; it may not see newly installed packages")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing.values()], check=True)
    importlib.invalidate_caches()
    print(f"[env] installed {', '.join(missing.values())}")
    return list(missing.values())
