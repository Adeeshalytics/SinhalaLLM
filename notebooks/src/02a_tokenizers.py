# %% [markdown]
# # 02a · Eval sets, tokenizers and tokenizer efficiency (CPU)
#
# **Kaggle settings:** Accelerator **None** (no GPU quota), Internet **On**, secrets `HF_TOKEN` and
# `HF_USER` attached. **Needs:** notebook 01 finished (`<HF_USER>/sfm-corpus-si` exists).
# Optional: accept the Gemma licence at https://huggingface.co/google/gemma-3-1b-pt so the Gemma
# tokenizer is included (it is skipped otherwise).
#
# Steps (each is skipped if its output is already on the Hub):
# 1. Build the frozen eval sets from the corpus TEST split -> private dataset `<HF_USER>/sfm-evalsets`
# 2. Train 8 SentencePiece models (BPE/Unigram x 8K/16K/32K with 15% synthetic Singlish, plus BPE/Unigram
#    16K without it) -> private model repo `<HF_USER>/sfm-tokenizers`
# 3. Tokenizer efficiency for ours + the candidate base models' tokenizers -> `<HF_USER>/sfm-results`
#
# Expected time: 1–3 hours. Use **Save Version → Save & Run All**.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
TARGET_TRAIN_CHARS = 400_000_000  # tokenizer training text sampled from the corpus train split
N_EVAL = 1000  # paragraphs per eval set
ENGLISH_SOURCE = "hf://datasets/wikimedia/wikipedia/20231101.en/train-00000-of-00041.parquet"
FORCE = False  # True = rebuild everything even if it is on the Hub

# %% [include] _bootstrap

# %%
# ---- inputs: corpus (train + test splits) ----
import glob
import json

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from sfm.hub import pull_folder, push_folder

CORPUS_REPO = f"{HF_USER}/sfm-corpus-si"
EVALSETS_REPO = f"{HF_USER}/sfm-evalsets"
TOKENIZER_REPO = f"{HF_USER}/sfm-tokenizers"
RESULTS_REPO = f"{HF_USER}/sfm-results"
api = HfApi()
CORPUS_DIR = "/tmp/corpus"
snapshot_download(
    CORPUS_REPO, repo_type="dataset", local_dir=CORPUS_DIR, allow_patterns=["data/train/*", "data/test/*", "stats.json"]
)
corpus_stats = json.load(open(f"{CORPUS_DIR}/stats.json", encoding="utf-8"))
train_chars = corpus_stats["by_split"]["train"]["chars"]
SAMPLE_PROB = min(1.0, TARGET_TRAIN_CHARS / train_chars)
print(f"corpus train: {train_chars:,} chars -> tokenizer sample prob {SAMPLE_PROB:.3f}")

# %%
# ---- 1. eval sets ----
EVAL_DIR = os.path.join(WORK, "evalsets")
have = not FORCE and pull_folder(EVALSETS_REPO, "evalsets", WORK) is not None
if have:
    print("eval sets: pulled from the Hub")
else:
    from sfm.eval import sets as evalsets

    belebele = hf_hub_download("facebook/belebele", "data/sin_Latn.jsonl", repo_type="dataset")
    evalsets.main(
        [
            "--corpus-test",
            f"{CORPUS_DIR}/data/test/*.parquet",
            "--english",
            ENGLISH_SOURCE,
            "--belebele-latn",
            belebele,
            "--n",
            str(N_EVAL),
            "--out",
            EVAL_DIR,
        ]
    )
    print(push_folder(EVAL_DIR, EVALSETS_REPO, "evalsets", message="Frozen eval sets"))
print(json.dumps(json.load(open(f"{EVAL_DIR}/manifest.json"))["sets"], indent=1))

# %%
# ---- 2. SentencePiece tokenizers ----
TOK_DIR = os.path.join(WORK, "tokenizers")
os.makedirs(TOK_DIR, exist_ok=True)
if not FORCE and api.repo_exists(TOKENIZER_REPO):
    snapshot_download(TOKENIZER_REPO, local_dir=TOK_DIR, allow_patterns=["*.model", "*.vocab", "*.json"])
from sfm import tokenizer as sfm_tok

trained = sfm_tok.main(
    [
        "train",
        "--corpus",
        f"{CORPUS_DIR}/data/train/*.parquet",
        "--out",
        TOK_DIR,
        "--types",
        "bpe",
        "unigram",
        "--sizes",
        "8000",
        "16000",
        "32000",
        "--romanized-share",
        "0.15",
        "--ablation-noroman-size",
        "16000",
        "--sample-prob",
        str(SAMPLE_PROB),
        "--threads",
        str(os.cpu_count() or 4),
    ]
)
if trained:
    print(push_folder(TOK_DIR, TOKENIZER_REPO, repo_type="model", message="SentencePiece tokenizers"))
print(sorted(os.path.basename(p) for p in glob.glob(f"{TOK_DIR}/*.model")))

# %%
# ---- 3. tokenizer efficiency (ours + base-model tokenizers) ----
from sfm.eval import tokenizer_eval

models = json.load(open("configs/models.json"))["models"]
hf_specs = [f"hf:{m.get('tokenizer') or m['repo_id']}={m['name']}" for m in models]
sp_specs = [f"sp:{p}" for p in sorted(glob.glob(f"{TOK_DIR}/*.model"))]
RES_DIR = os.path.join(WORK, "results", "phase2", "tokenizers")
rows = tokenizer_eval.main(["--evalsets", EVAL_DIR, "--out", RES_DIR, "--tokenizers", *sp_specs, *hf_specs])
print(push_folder(os.path.join(WORK, "results"), RESULTS_REPO, message="Phase 2 tokenizer efficiency"))

# %%
# ---- report ----
from IPython.display import Image, Markdown, display

display(Markdown(open(f"{RES_DIR}/tokenizer_eval.md", encoding="utf-8").read()))
display(Image(f"{RES_DIR}/fertility_vs_vocab.png"))
tok16 = sfm_tok.SPTok(f"{TOK_DIR}/sp_bpe_16k.model")
example = "ශ්‍රී ලංකාවේ අගනුවර කොළඹ වේ. mama heta gedara enawa."
print(example, "->", tok16.pieces(example))
print(f"done in {deadline.elapsed_minutes():.1f} min")
