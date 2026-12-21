# %%
# ---- bootstrap: clone/update the repo, install the package, read secrets, log in to the Hub ----
import os
import subprocess
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation between models


def sh(cmd: str) -> None:
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO_DIR = os.path.join(WORK, "sfm")
if not os.path.isdir(REPO_DIR):
    sh(f"git clone --depth 1 -b {BRANCH} {REPO_URL} {REPO_DIR}")
else:
    sh(f"git -C {REPO_DIR} pull --ff-only")
sh(f"{sys.executable} -m pip install -q -e {REPO_DIR} --no-deps -r {REPO_DIR}/requirements-dev.txt")
sys.path.insert(0, REPO_DIR)
os.chdir(REPO_DIR)

from sfm.env import Deadline, device_report, get_secret, hf_login  # noqa: F401 (used by later cells)

deadline = Deadline(MAX_MINUTES, margin_minutes=5)
HF_USER = get_secret("HF_USER", required=True)
HF_TOKEN = get_secret("HF_TOKEN", required=True)
_whoami = hf_login(HF_TOKEN)
print(
    "HF login OK as",
    _whoami,
    "| commit:",
    subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
)
if _whoami != HF_USER:
    print(f"WARNING: HF_USER secret is {HF_USER!r} but the token belongs to {_whoami!r}")
