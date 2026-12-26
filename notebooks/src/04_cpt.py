# %% [markdown]
# # 04 · Continued pretraining of the base model (GPU)
#
# **Kaggle settings:** Accelerator **GPU T4 x2** (one GPU is used), Internet **On**, secrets
# `HF_TOKEN` and `HF_USER` attached. **Needs:** notebooks 01 and 02a finished (corpus, eval sets);
# the Gemma licence accepted on the Hub.
#
# Continues pretraining Gemma-3-1B with LoRA on a mix of Sinhala (75%), synthetic Romanized and
# mixed-script Sinhala (15%) and English (10%). The first session starts with a ~30-minute fp16
# stability check that decides the base model and precision (rules written down in DECISIONS.md
# before any run). Checkpoints go to the private repo `<HF_USER>/sfm-cpt-<RUN>` every 30 minutes;
# when a session ends, run the notebook again and it continues. When training is done, the notebook
# scores the model on the frozen test sets and compares it with the base model.
#
# **Runs** (configs/cpt_runs.json): `main` (100M tokens, several sessions), then the ablations
# `abl-base`, `abl-ro0`, `abl-ro10`, `abl-ro20`, `abl-en0`, `abl-en5`, `abl-tokext` (20M tokens each), and
# `abl-base-s2` (abl-base with another seed, to measure training noise; DECISIONS.md #64).
# Run `abl-base` before the other ablations: they are compared with it.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
RUN = "main"  # a key of configs/cpt_runs.json

# %% [include] _bootstrap

# %%
# ---- run (or continue) the CPT run: stability check, data mix, training, test-set BPB ----
import json

from sfm.finetune.cpt_run import run

print(json.dumps(device_report()))
summary = run(RUN, HF_USER, HF_TOKEN, WORK, deadline)
print(json.dumps({k: v for k, v in summary.items() if k != "comparison"}, indent=1))

# %%
# ---- results ----
from IPython.display import Image, Markdown, display

RES = os.path.join(WORK, "results", "phase4", RUN)
if summary["finished"]:
    if os.path.exists(f"{RES}/comparison.md"):
        display(Markdown(open(f"{RES}/comparison.md", encoding="utf-8").read()))
    if os.path.exists(f"{RES}/training_curves.png"):
        display(Image(f"{RES}/training_curves.png"))
else:
    print("NOT FINISHED: the checkpoint is on the Hub. Run this notebook again to continue.")
print(f"done in {deadline.elapsed_minutes():.1f} min")
