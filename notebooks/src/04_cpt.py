# %% [markdown]
# # 04 · Continued pretraining of the base model (GPU)
#
# **Kaggle settings:** Accelerator **GPU T4 x2** (one GPU per run), Internet **On**, secrets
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
#
# **Two runs at once:** set `RUN2` to a second run and each trains on its own T4, in its own process
# (DECISIONS.md #65). Their output lines start with `[run name]`. Leave `RUN2 = ""` for one run.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
RUN = "main"  # a key of configs/cpt_runs.json
RUN2 = ""  # optional: a second run at the same time on the second T4, e.g. "abl-ro20"

# %% [include] _bootstrap

# %%
# ---- run (or continue) the CPT run(s): stability check, data mix, training, test-set BPB ----
import json

from sfm.finetune.cpt_run import run, run_parallel

if RUN2:
    summaries = run_parallel([RUN, RUN2], HF_USER, HF_TOKEN, WORK, deadline)
else:
    print(json.dumps(device_report()))
    summaries = {RUN: run(RUN, HF_USER, HF_TOKEN, WORK, deadline)}
for name, summary in summaries.items():
    print(name, json.dumps({k: v for k, v in summary.items() if k != "comparison"}, indent=1))

# %%
# ---- results ----
from IPython.display import Image, Markdown, display

for name, summary in summaries.items():
    RES = summary.get("results_dir")
    if summary["finished"]:
        display(Markdown(f"## {name}"))
        if os.path.exists(f"{RES}/comparison.md"):
            display(Markdown(open(f"{RES}/comparison.md", encoding="utf-8").read()))
        if os.path.exists(f"{RES}/training_curves.png"):
            display(Image(f"{RES}/training_curves.png"))
    elif summary.get("error"):
        print(f"{name} FAILED ({summary['error']}): paste the output above to Claude.")
    else:
        print(f"{name} NOT FINISHED: the checkpoint is on the Hub. Run this notebook again to continue.")
print(f"done in {deadline.elapsed_minutes():.1f} min")
