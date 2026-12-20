# %% [markdown]
# # 03 · SinhalaGPT: a small Transformer trained from scratch (GPU)
#
# **Kaggle settings:** Accelerator **GPU T4 x2** (one GPU is used), Internet **On**, secrets
# `HF_TOKEN` and `HF_USER` attached. **Needs:** notebooks 01 and 02a finished.
#
# Trains the `small` SinhalaGPT (~17M parameters) on our corpus with our own tokenizer, then scores it
# with bits per byte on the same frozen eval sets as the Phase 2 baselines. A checkpoint is pushed to
# the private repo `<HF_USER>/sfm-sinhalagpt` every 30 minutes; if the session ends early, run the
# notebook again and it continues from the last checkpoint. Expected time: 1–3 GPU hours.

# %%
# ---- CONFIG ----
REPO_URL = "https://github.com/Adeeshalytics/SinhalaLLM.git"
BRANCH = "main"
MAX_MINUTES = 660
PRESET = "small"  # tiny | small | base (see sfm/gpt/model.py)
TOKENIZER = (
    "auto"  # "auto" = the 16K tokenizer with the lowest tokens/word (rule in DECISIONS.md), or e.g. "sp_bpe_16k"
)
EPOCHS = 2.0  # training tokens = EPOCHS x corpus train tokens ...
MAX_TOKENS_CAP = 600_000_000  # ... but at most this many
BATCH_SIZE, GRAD_ACCUM = 32, 4  # 32 x 4 x 512 = 65,536 tokens per optimiser step
COMPILE = False  # torch.compile: faster on a long run, but adds minutes of compile time and can fail

# %% [include] _bootstrap

# %%
# ---- inputs: corpus, tokenizer ----
import json

from huggingface_hub import hf_hub_download, snapshot_download

from sfm.hub import pull_folder, push_folder

CORPUS_REPO = f"{HF_USER}/sfm-corpus-si"
TOKENIZER_REPO = f"{HF_USER}/sfm-tokenizers"
RESULTS_REPO = f"{HF_USER}/sfm-results"
MODEL_REPO = f"{HF_USER}/sfm-sinhalagpt"

CORPUS_DIR = "/tmp/corpus"
snapshot_download(
    CORPUS_REPO, repo_type="dataset", local_dir=CORPUS_DIR, allow_patterns=["data/train/*", "data/validation/*"]
)
if TOKENIZER == "auto":
    # Rule (DECISIONS.md): lowest mean tokens/word over Sinhala, Romanized and mixed text, measured on
    # the VALIDATION split (the eval sets come from the test split and are not used for choices).
    from sfm.eval.tokenizer_eval import evaluate
    from sfm.romanize import make_mixed, make_romanized
    from sfm.tokenizer import SPTok, iter_parquet_texts

    val = [t for _, t in iter_parquet_texts(CORPUS_DIR + "/data/validation/*.parquet", max_docs=500)]
    texts = {
        "sinhala": val,
        "romanized": [make_romanized(t, i) for i, t in enumerate(val)],
        "mixed": [make_mixed(t, i) for i, t in enumerate(val)],
    }
    scored = {}
    for name in ("sp_bpe_16k", "sp_unigram_16k"):
        tk = SPTok(hf_hub_download(TOKENIZER_REPO, f"{name}.model"))
        scored[name] = sum(evaluate(tk, v)["tokens_per_word"] for v in texts.values()) / len(texts)
    TOKENIZER = min(scored, key=scored.get)
    print({k: round(v, 3) for k, v in scored.items()}, "->", TOKENIZER)
tok_path = hf_hub_download(TOKENIZER_REPO, f"{TOKENIZER}.model")

# %%
# ---- tokenize the corpus (a few minutes; redone each session, it is cheaper than storing it) ----
from sfm.gpt import data

TOKENS_DIR = "/tmp/tokens"
meta = data.main(
    ["--corpus", CORPUS_DIR + "/data/{split}/*.parquet", "--tokenizer", f"sp:{tok_path}", "--out", TOKENS_DIR]
)
train_tokens = meta["splits"]["train"]["tokens"]
MAX_TOKENS = min(MAX_TOKENS_CAP, EPOCHS * train_tokens)
print(
    f"train tokens: {train_tokens:,} -> training on {MAX_TOKENS:,.0f} tokens ({MAX_TOKENS / train_tokens:.2f} epochs)"
)

# %%
# ---- train (resumes from the Hub checkpoint if one exists) ----
from sfm.gpt.train import TrainConfig, train

RUN_DIR = os.path.join(WORK, "sinhalagpt")
tcfg = TrainConfig(preset=PRESET, batch_size=BATCH_SIZE, grad_accum=GRAD_ACCUM, max_tokens=MAX_TOKENS, compile=COMPILE)
result = train(
    tcfg,
    TOKENS_DIR,
    RUN_DIR,
    max_minutes=deadline.remaining_minutes() - 15,
    push_to=MODEL_REPO,
    tokenizer_spec=f"sp:{tok_path}",
)
print(result)
if not result["finished"]:
    print("NOT FINISHED: the checkpoint is on the Hub. Run this notebook again to continue.")

# %%
# ---- evaluate: bits per byte on the Phase 2 eval sets, curves, samples ----
if result["finished"]:
    from IPython.display import Image, display

    from sfm.eval import bpb
    from sfm.gpt import report

    assert pull_folder(f"{HF_USER}/sfm-evalsets", "evalsets", WORK) is not None
    RES = os.path.join(WORK, "results", "phase3")
    spec = {
        "name": f"sinhalagpt-{PRESET}",
        "kind": "sfm-gpt",
        "repo_id": os.path.join(RUN_DIR, "final"),
        "role": "ours",
        "tokenizer_name": TOKENIZER,
    }
    os.makedirs(RES, exist_ok=True)
    json.dump({"models": [spec]}, open(f"{RES}/model_spec.json", "w"))
    bpb.main(
        ["--models", f"{RES}/model_spec.json", "--evalsets", os.path.join(WORK, "evalsets"), "--out", f"{RES}/bpb"]
    )
    report.main(["--run", RUN_DIR, "--out", RES])
    push_folder(os.path.join(WORK, "results"), RESULTS_REPO, message="Phase 3 SinhalaGPT results")
    display(Image(f"{RES}/training_curves.png"))

    from sfm.eval.models import load_causal_lm
    from sfm.gpt.generate import complete

    model, tok, _ = load_causal_lm(spec)
    for prompt in ["ශ්‍රී ලංකාව", "අද උදේ මම", "සිංහල භාෂාව", "mama heta"]:
        print(prompt, "→", complete(model, tok, prompt, max_new_tokens=60, seed=0))
print(f"done in {deadline.elapsed_minutes():.1f} min")
