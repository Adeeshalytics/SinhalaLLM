# %% [markdown]
# # 02b · Base-model BPB baselines and base-model choice (GPU)
#
# **Kaggle settings:** Accelerator **GPU T4 x2** (one GPU is used), Internet **On**, secrets
# `HF_TOKEN` and `HF_USER` attached. **Needs:** notebook 02a finished (`<HF_USER>/sfm-evalsets`).
# Optional: accept the Gemma licence (https://huggingface.co/google/gemma-3-1b-pt and
# https://huggingface.co/google/gemma-3-270m); Gemma models are skipped without it.
#
# Scores every model in `configs/models.json` with bits-per-byte on each eval set, including
# SinLlama (8B, 4-bit) and its Llama-3-8B base for reference. Results are pushed after each model,
# so a rerun continues where the last session stopped. Expected time: 2–3 GPU hours.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
MAX_LEN, STRIDE = 1024, 512
ONLY = None  # e.g. ["qwen2.5-0.5b"] to run a subset

# %% [include] _bootstrap

# %%
# ---- extra packages: 4-bit loading (bitsandbytes) and the SinLlama adapter (peft) ----
sh(f"{sys.executable} -m pip install -q 'bitsandbytes>=0.46.1' 'peft>=0.13'")
import bitsandbytes
import peft

print("bitsandbytes", bitsandbytes.__version__, "| peft", peft.__version__)

# %%
# ---- inputs and resume ----
import json

from sfm.hub import pull_folder

EVALSETS_REPO = f"{HF_USER}/sfm-evalsets"
RESULTS_REPO = f"{HF_USER}/sfm-results"
assert pull_folder(EVALSETS_REPO, "evalsets", WORK) is not None, "run notebook 02a first"
pull_folder(RESULTS_REPO, "phase2", os.path.join(WORK, "results"))  # earlier results -> models are skipped
BPB_DIR = os.path.join(WORK, "results", "phase2", "bpb")
print(json.dumps(device_report()))

# %%
# ---- BPB for every model (skips models already done; pushes after each) ----
from sfm.eval import bpb

args = [
    "--evalsets",
    os.path.join(WORK, "evalsets"),
    "--out",
    BPB_DIR,
    "--max-len",
    str(MAX_LEN),
    "--stride",
    str(STRIDE),
    "--push-to",
    RESULTS_REPO,
    "--path-in-repo",
    "phase2/bpb",
]
if ONLY:
    args += ["--only", *ONLY]
results = bpb.main(args)
for r in results:
    if "error" in r:
        print("FAILED:", r["model"], r["error"][:300])

# %%
# ---- base-model choice (rule fixed in sfm/eval/select_base.py before any results) ----
from IPython.display import Markdown, display

from sfm.eval import select_base
from sfm.hub import push_folder

tokeval = os.path.join(WORK, "results", "phase2", "tokenizers", "tokenizer_eval.json")
sel = select_base.main(
    ["--bpb-dir", BPB_DIR, "--tokeval", tokeval, "--out", os.path.join(WORK, "results", "phase2", "selection.md")]
)
push_folder(os.path.join(WORK, "results"), RESULTS_REPO, message="Phase 2 BPB + selection")
display(Markdown(open(os.path.join(WORK, "results", "phase2", "selection.md"), encoding="utf-8").read()))
print(f"done in {deadline.elapsed_minutes():.1f} min")
