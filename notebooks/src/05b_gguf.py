# %% [markdown]
# # 05b · GGUF export for llama.cpp (CPU, no GPU quota)
#
# **Kaggle settings:** Accelerator **None**, Internet **On**, secrets `HF_TOKEN` and `HF_USER`
# attached. **Needs:** notebook 05 finished for `sft-main` (the merged chat model
# `<HF_USER>/sfm-gemma3-1b-si-it`).
#
# Converts the chat model with llama.cpp at a pinned commit to GGUF files (f16, q8_0, Q4_K_M), checks
# each one (tokenizer ids against the Hugging Face tokenizer, special tokens and chat template in the
# metadata, a few greedy answers), and pushes them to the private repo
# `<HF_USER>/sfm-gemma3-1b-si-it-GGUF` only if every check passes. Building the llama.cpp tools
# takes most of the time. Expected time: about 30 minutes.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 180

# %% [include] _bootstrap

# %%
# ---- convert, quantize, check, push ----
import json

from sfm.export.gguf import export
from sfm.finetune.sft import load_prompts
from sfm.finetune.sft_run import load_runs
from sfm.hub import push_folder

runs = load_runs()
prompts = [p["prompt"] for p in load_prompts()]
OUT = "/tmp/sfm/gguf" if os.path.isdir("/kaggle") else f"{WORK}/gguf"  # /kaggle/working is saved as output
rep = export(
    f"{HF_USER}/{runs['chat_repo']}",
    OUT,
    "/tmp/llama.cpp",
    HF_TOKEN,
    prompts=[prompts[0], prompts[11], prompts[21]],
    extra_texts=prompts,
)
for q, f in rep["files"].items():
    print(
        q,
        f["file"],
        f"{f['bytes'] / 1e9:.2f} GB",
        "tokenizer:",
        f["tokenizer_check"]["mismatches"],
        "mismatches",
        "| metadata:",
        f["metadata_check"]["problems"] or "ok",
    )
    for s in f["samples"]:
        print("   ", s["prompt"], "->", s["answer"][:200].replace("\n", " "))
if rep["passed"]:
    url = push_folder(
        OUT, f"{HF_USER}/{runs['gguf_repo']}", repo_type="model", token=HF_TOKEN, message="GGUF export", squash=True
    )
    print("pushed:", url)
else:
    print("CHECKS FAILED: nothing pushed. Paste the output above to Claude.")
push_folder(
    OUT,
    f"{HF_USER}/sfm-results",
    "phase5/gguf",
    token=HF_TOKEN,
    message="Phase 5 GGUF report",
    allow_patterns=["gguf_report.json"],
)
print(json.dumps({k: v for k, v in rep.items() if k != "files"}, indent=1))
print(f"done in {deadline.elapsed_minutes():.1f} min")
