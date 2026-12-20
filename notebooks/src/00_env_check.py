# %% [markdown]
# # 00 · Environment check
#
# Run this once on Kaggle (Accelerator: **GPU T4 x2** or **P100**, Internet: **on**) to confirm
# that the GPU, your secrets (`HF_TOKEN`, `HF_USER`) and Hugging Face write access all work.
# It also runs the CPU test suite from the repo. Nothing here uses GPU quota for long: about 3 minutes.
#
# Every later notebook starts with the same CONFIG and bootstrap cells.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"  # your GitHub repo
BRANCH = "main"
MAX_MINUTES = 20  # this notebook stops itself well before this
CREATE_SCRATCH_REPO = True  # creates a private HF dataset <HF_USER>/sfm-scratch to test write access

# %% [include] _bootstrap

# %%
# ---- hardware ----
import json

print(json.dumps(device_report(), indent=2))
sh("nvidia-smi || echo 'no GPU attached'")
sh("df -h /kaggle/working 2>/dev/null || df -h .")
sh("free -g || true")

# %%
# ---- fp16 sanity on GPU (T4 has no bf16) ----
import torch

if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        y = x @ x
    from sfm.env import amp_dtype

    print("fp16 autocast matmul OK:", y.dtype, "| training will use:", amp_dtype())
else:
    print("No GPU: set Accelerator to GPU in the notebook settings for GPU phases.")

# %%
# ---- Hugging Face write access ----
from huggingface_hub import HfApi

if CREATE_SCRATCH_REPO:
    api = HfApi()
    repo_id = f"{HF_USER}/sfm-scratch"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=json.dumps(device_report()).encode(),
        path_in_repo="env_check.json",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="env check",
    )
    print("HF write OK:", f"https://huggingface.co/datasets/{repo_id}")

# %%
# ---- CPU test suite + smoke ----
sh(f"cd {REPO_DIR} && {sys.executable} -m pytest -q")
sh(f"cd {REPO_DIR} && {sys.executable} -m sfm.smoke")
print(f"done in {deadline.elapsed_minutes():.1f} min")
