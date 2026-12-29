# %% [markdown]
# # 06 · Evaluation on the GPU: multiple-choice accuracy and translation
#
# **Kaggle settings:** Accelerator **GPU T4 x2** (one model per GPU at a time), Internet **On**,
# secrets `HF_TOKEN` and `HF_USER` attached. **Needs:** notebook 05 finished (the models it scores).
# The SinhalaMMLU and FLORES+ terms must be accepted once on their Hub pages with the same account
# as `HF_TOKEN` (done in Phase 1).
#
# `STEP = "week1"` scores zero-shot multiple-choice accuracy (Belebele in Sinhala script, Romanized
# and English; SinhalaMMLU) for Gemma-3-1B, the continued-pretraining model and the two
# instruction-tuned models: about 40 minutes. `STEP = "week2"` scores the same tests for
# Llama-3-8B, SinLlama and SinhalaGPT, then FLORES+ translation for the four 1B models: about
# 3 hours. Each finished model x test is saved to `<HF_USER>/sfm-results/phase6/` at once; if the
# session stops, run the notebook again and it continues where it stopped.
# Scoring rules: research/phase6_preregistration.md.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
STEP = "week1"  # "week1" or "week2"

# %% [include] _bootstrap

# %%
# ---- score (two models at a time, one per GPU) ----
import json

from sfm.eval.run import run

JOBS = {"week1": [("mc", "mc_week1")], "week2": [("mc", "mc_week2"), ("translate", "translate")]}[STEP]
status = {}
for kind, suite in JOBS:
    status[f"{kind}/{suite}"] = run(kind, None, suite, None, HF_USER, HF_TOKEN, WORK, deadline)
print(json.dumps(status, indent=1))

# %%
# ---- results so far (every model x test on the Hub, not only this session's) ----
from IPython.display import Image, Markdown, display

from sfm.eval.run import pull_results, report
from sfm.hub import push_folder

for job in status.values():
    for name, st in job.items():
        if not st.get("done"):
            print(f"{name} NOT FINISHED ({st.get('error') or st.get('reason', '')}): run this notebook again.")
pull_results(HF_USER, HF_TOKEN, WORK)
summary = report(f"{WORK}/results")
push_folder(
    f"{WORK}/results",
    f"{HF_USER}/sfm-results",
    token=HF_TOKEN,
    message="Phase 6 summary",
    allow_patterns=["phase6/summary/*"],
)
SUM = f"{WORK}/results/phase6/summary"
display(Markdown(open(f"{SUM}/tables.md", encoding="utf-8").read()))
if summary["mc"]:
    display(Image(f"{SUM}/mc_accuracy.png"))
print(f"done in {deadline.elapsed_minutes():.1f} min")
