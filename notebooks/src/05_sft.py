# %% [markdown]
# # 05 · Instruction tuning (GPU)
#
# **Kaggle settings:** Accelerator **GPU T4 x2** (one GPU per run), Internet **On**, secrets
# `HF_TOKEN` and `HF_USER` attached. **Needs:** notebook 05a finished (it saves GPU time; without
# it this notebook does the same work first).
#
# Trains two LoRA adapters on the same Aya instruction data, one per T4 (DECISIONS.md #71-#74):
# - `sft-main` starts from Gemma-3-1B + the Phase 4 continued pretraining (`sfm-gemma3-1b-si`);
# - `sft-gemma` starts from plain Gemma-3-1B, so the two show what continued pretraining adds once
#   both models are instruction-tuned.
# Checkpoints go to `<HF_USER>/sfm-sft-<run>` every 30 minutes; if a session ends first, run the
# notebook again and both continue. When a run finishes, it scores held-out answers (BPB), answers
# the fixed prompts of configs/sft_prompts.json, scores the frozen test sets, and for `sft-main`
# saves the merged chat model `<HF_USER>/sfm-gemma3-1b-si-it` (exported to GGUF by notebook 05b).
# Expected time: about 2.5 hours for both runs together.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
RUN = "sft-main"  # a key of configs/sft_runs.json
RUN2 = "sft-gemma"  # the second run, on the second T4; "" for one run alone

# %% [include] _bootstrap

# %%
# ---- run (or continue) the SFT run(s) ----
import json

from sfm.finetune.sft_run import report, run, run_parallel

if RUN2:
    summaries = run_parallel([RUN, RUN2], HF_USER, HF_TOKEN, WORK, deadline)
else:
    print(json.dumps(device_report()))
    summaries = {RUN: run(RUN, HF_USER, HF_TOKEN, WORK, deadline)}
for name, summary in summaries.items():
    print(name, json.dumps({k: v for k, v in summary.items() if k != "comparison"}, indent=1))

# %%
# ---- results: both runs compared (needs both finished) ----
from IPython.display import Image, Markdown, display

for name, summary in summaries.items():
    if summary.get("error"):
        print(f"{name} FAILED ({summary['error']}): paste the output above to Claude.")
    elif not summary["finished"]:
        print(f"{name} NOT FINISHED: the checkpoint is on the Hub. Run this notebook again to continue.")
rep = report(HF_USER, HF_TOKEN, WORK)
if rep:
    SUM = f"{WORK}/report/phase5/summary"
    display(Markdown(open(f"{SUM}/tables.md", encoding="utf-8").read()))
    display(Image(f"{SUM}/answer_bpb.png"))
    if rep.get("samples"):
        display(Markdown(open(f"{SUM}/samples.md", encoding="utf-8").read()[:6000]))
print(f"done in {deadline.elapsed_minutes():.1f} min")
