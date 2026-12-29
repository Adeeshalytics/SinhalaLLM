# %% [markdown]
# # 06a · Real Romanized Sinhala (CPU, no GPU quota)
#
# **Kaggle settings:** Accelerator **None**, Internet **On**, secrets `HF_TOKEN` and `HF_USER`
# attached. **Needs:** notebooks 04 and 05 finished (the models it scores).
#
# Builds the real Romanized test sets from SwaBhasha comments typed by people (test-only), drops
# any comment whose Sinhala version shares text with the training corpus, and scores bits per
# byte on the comments as typed and in Sinhala script for Gemma-3-1B, the continued-pretraining
# models with 0%, 10%, 15% and 20% synthetic Romanized text, and the two instruction-tuned models.
# This answers whether synthetic Romanized training helps on real Singlish. Runs on the CPU, so
# it costs no GPU quota. Expected time: about 2-3 hours; if the session stops, run it again and it
# continues with the models not yet scored.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660

# %% [include] _bootstrap

# %%
# ---- build the sets (once) and score every model ----
from sfm.eval.run import realrom

print(device_report())
realrom(HF_USER, HF_TOKEN, WORK)

# %%
# ---- results (with any GPU results already on the Hub) ----
from IPython.display import Markdown, display

from sfm.eval.run import pull_results, report
from sfm.hub import push_folder

pull_results(HF_USER, HF_TOKEN, WORK)
report(f"{WORK}/results")
push_folder(
    f"{WORK}/results",
    f"{HF_USER}/sfm-results",
    token=HF_TOKEN,
    message="Phase 6 summary",
    allow_patterns=["phase6/summary/*"],
)
print(open(f"{WORK}/results/phase6/realrom/sets/manifest.json", encoding="utf-8").read()[:2000])
display(Markdown(open(f"{WORK}/results/phase6/summary/tables.md", encoding="utf-8").read()))
print(f"done in {deadline.elapsed_minutes():.1f} min")
