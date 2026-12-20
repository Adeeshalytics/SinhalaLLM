# %% [markdown]
# # 01 · Build the cleaned Sinhala corpus (CPU)
#
# **Kaggle settings:** Accelerator **None** (CPU only; uses no GPU quota), Internet **On**,
# secrets `HF_TOKEN` and `HF_USER` attached.
# **Before the first run:** accept the terms (one click each, while logged in to Hugging Face):
# - https://huggingface.co/datasets/openlanguagedata/flores_plus
# - https://huggingface.co/datasets/naist-nlp/SinhalaMMLU
#
# What it does: downloads FineWeb-2 `sin_Sinh` (~2 GB parquet) and Sinhala Wikipedia, cleans,
# filters, deduplicates, removes benchmark overlap, splits 98/1/1 and uploads the result to a
# **private** dataset `<HF_USER>/sfm-corpus-si` with `stats.json`, samples and 4 charts.
# Expected time: about 1–3 hours. Use **Save Version → Save & Run All** so it runs in the
# background. If the dataset already exists on the Hub, the notebook only shows its report
# (set `FORCE_REBUILD = True` to build again).

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 600  # CPU sessions last up to 12 h; the build stops and publishes what it has before this
DATASET_NAME = "sfm-corpus-si"  # pushed as <HF_USER>/<DATASET_NAME>, private
MAX_DOCS_PER_SOURCE = None  # e.g. 20000 for a quick trial run
ENABLE = None  # None = sources enabled in configs/sources.json; or e.g. ["fineweb2", "wikipedia"]
FORCE_REBUILD = False

# %% [include] _bootstrap

# %%
# ---- resume: skip the build if the dataset is already on the Hub ----
import json

from huggingface_hub import HfApi, hf_hub_download

DATASET_REPO = f"{HF_USER}/{DATASET_NAME}"
OUT_DIR = os.path.join(WORK, "corpus")
WORK_DIR = "/tmp/sfm_work"  # stage-A scratch (several GB), kept off /kaggle/working
api = HfApi()
already_built = api.repo_exists(DATASET_REPO, repo_type="dataset") and api.file_exists(
    DATASET_REPO, "stats.json", repo_type="dataset"
)
print("dataset on Hub:", already_built, "| force rebuild:", FORCE_REBUILD)
print(json.dumps(device_report()))
sh("df -h /kaggle/working /tmp 2>/dev/null || true")

# %%
# ---- build (benchmarks are fetched first, so missing gated access fails within a minute) ----
if FORCE_REBUILD or not already_built:
    from sfm import data_build

    args = ["--out", OUT_DIR, "--work-dir", WORK_DIR, "--workers", str(os.cpu_count() or 2)]
    args += ["--max-minutes", str(max(deadline.remaining_minutes() - 20, 10)), "--push-to", DATASET_REPO]
    if MAX_DOCS_PER_SOURCE:
        args += ["--max-docs-per-source", str(MAX_DOCS_PER_SOURCE)]
    if ENABLE:
        args += ["--enable", *ENABLE]
    stats = data_build.main(args)
    sh(f"rm -rf {WORK_DIR}")
else:
    for f in ["stats.json", "samples.jsonl", "removed_examples.jsonl"] + [
        f"charts/{c}.png" for c in ("size_by_source", "script_mix", "doc_length", "filter_funnel")
    ]:
        local = hf_hub_download(DATASET_REPO, f, repo_type="dataset")
        os.makedirs(os.path.dirname(os.path.join(OUT_DIR, f)), exist_ok=True)
        sh(f"cp {local} {os.path.join(OUT_DIR, f)}")
    stats = json.load(open(os.path.join(OUT_DIR, "stats.json"), encoding="utf-8"))

# %%
# ---- report ----
from IPython.display import Image, display


def mb(b):
    return f"{b / 1e6:,.1f} MB"


print("truncated by time budget:", stats["truncated"])
print("\nnotes:", *stats["notes"], sep="\n  ")
print("\nsplits:")
for k, v in stats["by_split"].items():
    print(f"  {k:<11} {v['docs']:>9,} docs  {mb(v['bytes']):>12}  {v['words']:>13,} words")
print("\nremoved by rule:")
for k, v in stats["removed"].items():
    print(f"  {k:<20} {v['docs']:>9,} docs  {mb(v['bytes']):>12}")
print("\ntop hosts by kept bytes:")
for host, b in stats["top_hosts"][:15]:
    print(f"  {host:<35} {mb(b):>12}")
for c in ("size_by_source", "script_mix", "doc_length", "filter_funnel"):
    display(Image(os.path.join(OUT_DIR, "charts", f"{c}.png")))

# %%
# ---- 10 random kept documents (first 300 chars), to eyeball quality ----
with open(os.path.join(OUT_DIR, "samples.jsonl"), encoding="utf-8") as f:
    for line in list(f)[:10]:
        r = json.loads(line)
        print(f"--- {r['id']} [{r['script']}]\n{r['text'][:300]}\n")
print(f"done in {deadline.elapsed_minutes():.1f} min -> https://huggingface.co/datasets/{DATASET_REPO}")
