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


def device_report() -> dict:
    """Summary of the compute available, for logs and notebook headers."""
    info: dict = {"runtime": runtime(), "python": sys.version.split()[0]}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["bf16"] = torch.cuda.is_bf16_supported()
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        info["torch"] = None
    return info
