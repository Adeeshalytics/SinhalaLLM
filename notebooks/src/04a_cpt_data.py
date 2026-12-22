# %% [markdown]
# # 04a · Training mixes for continued pretraining (CPU, no GPU quota)
#
# **Kaggle settings:** Accelerator **None**, Internet **On**, secrets `HF_TOKEN` and `HF_USER`
# attached. **Needs:** notebooks 01 and 02a finished; the Gemma licence accepted on the Hub.
#
# Builds the packed training mix of every Phase 4 run (configs/cpt_runs.json) with the Gemma
# tokenizer and caches it in the private dataset `<HF_USER>/sfm-cpt-data`, so notebook 04 spends
# its GPU time training instead of tokenizing. Mixes already in the cache are skipped, so a rerun
# continues. Expected time: about 45 minutes of CPU (the first run took 28.5).

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
RUNS = None  # None = every run in configs/cpt_runs.json, or e.g. ["main"]

# %% [include] _bootstrap

# %%
# ---- build and cache the mixes ----
import json

from sfm.finetune.cpt_run import build_mixes

summary = build_mixes(HF_USER, HF_TOKEN, WORK, RUNS)
print(json.dumps(summary, indent=1))
print(f"done in {deadline.elapsed_minutes():.1f} min")
