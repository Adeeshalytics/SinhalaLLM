# %% [markdown]
# # 05a · Instruction data and the merged start model (CPU, no GPU quota)
#
# **Kaggle settings:** Accelerator **None**, Internet **On**, secrets `HF_TOKEN` and `HF_USER`
# attached. **Needs:** notebook 04 finished for `main` (the adapter `<HF_USER>/sfm-cpt-main`); the
# Gemma, FLORES+ and SinhalaMMLU terms accepted on the Hub (already done for Phases 1 and 4).
#
# Two CPU jobs that notebook 05 would otherwise do on GPU time:
# 1. the instruction data: the Sinhala and English rows of `CohereLabs/aya_dataset` (pinned revision),
#    cleaned, 500 Sinhala rows held out, decontaminated against the benchmarks and the frozen eval
#    sets, with synthetic Romanized and mixed-script copies, in Gemma's chat format; cached in
#    `<HF_USER>/sfm-cpt-data/sft/`;
# 2. Gemma-3-1B with the Phase 4 main adapter merged in (float32), checked against base + adapter
#    and saved to the private model repo `<HF_USER>/sfm-gemma3-1b-si`.
# Both are skipped when they already exist. Expected time: about 15 minutes.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 120

# %% [include] _bootstrap

# %%
# ---- build (or find) the data and the merged start model ----
import json

from sfm.finetune.sft_run import prepare

summary = prepare(HF_USER, HF_TOKEN, WORK)
print(json.dumps(summary, indent=1))
print(f"done in {deadline.elapsed_minutes():.1f} min")
