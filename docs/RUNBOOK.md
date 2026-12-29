# Runbook: what you (the owner) do

Everything else is code. Each step says exactly where to click. Do the one-time setup once;
after that each phase only asks you to run a notebook.

## One-time setup

### 1. Hugging Face account and token
1. Sign up at https://huggingface.co/join (free). Your username is your **HF_USER**.
2. Go to https://huggingface.co/settings/tokens → **Create new token**.
3. Token type: **Write** (simplest). If you prefer fine-grained, give it write access to repos
   under your own namespace, plus "read access to contents of all public gated repos you can access".
4. Name it `sfm-kaggle`, create it, copy it. This is your **HF_TOKEN**. Don't paste it in chat,
   in a notebook cell or in git.
5. Gated models/datasets: open each gated page listed in the phase report (e.g. Llama-3 for the
   SinLlama baseline, CulturaX) while logged in and click **Agree / Request access**. Access to
   some is granted by a person and can take a while, so do this early when a phase asks.

### 2. Kaggle account, GPU and secrets
1. Sign up at https://www.kaggle.com (free).
2. **Phone verification** (needed for GPU and internet): https://www.kaggle.com/settings →
   Phone verification → verify.
3. Create a notebook: https://www.kaggle.com/code → **New Notebook**.
4. In the notebook's right-hand panel → **Session options**:
   - Accelerator: **GPU T4 x2** (or P100). Leave as None for CPU-only notebooks.
   - Internet: **On**.
5. Add secrets: menu **Add-ons → Secrets → Add a new secret**:
   - Label `HF_TOKEN`, value = your token.
   - Label `HF_USER`, value = your Hugging Face username.
   Tick **attach** for both in that notebook. Secrets are per account but must be attached to
   each new notebook (the same Add-ons → Secrets panel, toggle them on).
6. GPU quota: shown at https://www.kaggle.com/settings (about 30 GPU hours per week, sessions
   up to 12 h). Our notebooks stop themselves before `MAX_MINUTES`.

### 3. Push this repo to GitHub
1. Done: the repo is https://github.com/Adeeshalytics/SinhalaLLM (public, so Kaggle clones it
   without credentials).
2. Done: the remote `origin` is set and `main` is pushed. Commits are authored by you only
   (no AI co-author). Later pushes: `git push` in the project folder.
3. Check the **Actions** tab on GitHub: the `tests` workflow should go green within ~2 minutes.
4. Done: GitHub `Adeeshalytics`, Hugging Face `pavithadeesha` are filled into notebook defaults.

### 4. Environment check notebook (≈3 minutes of GPU)
1. On Kaggle: **New Notebook → File → Import Notebook**. Either give it the raw link
   `https://raw.githubusercontent.com/Adeeshalytics/SinhalaLLM/main/notebooks/00_env_check.ipynb`
   or download that file from GitHub and upload it. (Kaggle's import dialog changes from time
   to time; any option that accepts an .ipynb works.)
2. Set Accelerator **GPU T4 x2**, Internet **On**, attach secrets `HF_TOKEN` and `HF_USER`.
3. The CONFIG cell already points at your repo; nothing to edit.
4. **Run All**. Success looks like: `HF login OK as <you>`, `fp16 autocast matmul OK`,
   `HF write OK`, the test summary `... passed`, and `[smoke] all stages passed`.
5. It creates a private dataset `<HF_USER>/sfm-scratch` to prove write access; you can delete it
   any time from its Settings page.

## Running any phase notebook
1. Import the notebook from GitHub as in step 4.1 (re-import after each phase to get the new version).
2. Set Accelerator as the notebook's first markdown cell says, Internet **On**, attach both secrets.
3. **Run All** (or **Save Version → Save & Run All (Commit)** to run in the background without
   keeping the tab open; this is the recommended way for long jobs).
4. If a session dies or hits `MAX_MINUTES`, just run it again: it resumes from the last
   checkpoint on the Hub.

## Phase 1: build the corpus (CPU, no GPU quota)
1. While logged in to Hugging Face as the token's owner, open both pages and click the
   button to accept the terms (access is granted automatically):
   - https://huggingface.co/datasets/openlanguagedata/flores_plus
   - https://huggingface.co/datasets/naist-nlp/SinhalaMMLU
2. Import `notebooks/01_corpus.ipynb`
   (`https://raw.githubusercontent.com/Adeeshalytics/SinhalaLLM/main/notebooks/01_corpus.ipynb`).
3. Session options: Accelerator **None**, Internet **On**, attach `HF_TOKEN` and `HF_USER`.
4. **Save Version → Save & Run All (Commit)**. It takes about 1–3 hours; you can close the tab.
   If it stops within the first minute with "Could not fetch benchmark ... accept the terms",
   redo step 1.
5. Done when https://huggingface.co/datasets/pavithadeesha/sfm-corpus-si shows `stats.json`
   and a `charts/` folder. The notebook's last cells print the report and 10 sample documents.
6. So Claude can read the private results (`stats.json`) for the phase write-up, log in once
   on this laptop (paste the token when asked; it's stored in your user profile, not in the repo):
   ```powershell
   .venv\Scripts\hf.exe auth login
   ```

## Phase 2: tokenizers and base-model baselines
Needs Phase 1 finished.
1. Optional but recommended: request access to Gemma (Google approves within minutes to hours):
   https://huggingface.co/google/gemma-3-1b-pt and https://huggingface.co/google/gemma-3-270m.
   Without it, the Gemma models are skipped and reported as skipped.
2. **02a (CPU):** import `notebooks/02a_tokenizers.ipynb`, Accelerator **None**, Internet **On**,
   secrets attached, **Save & Run All**. About 1–3 hours.
3. **02b (GPU):** when 02a is done, import `notebooks/02b_baselines.ipynb`, Accelerator
   **GPU T4 x2**, Internet **On**, secrets attached, **Save & Run All**. About 2–3 GPU hours
   (it downloads ~16 GB for the two 8B models). If it stops early, run it again: finished models
   are skipped.
4. Done when `https://huggingface.co/datasets/pavithadeesha/sfm-results` contains
   `phase2/selection.md`. Tell Claude; Claude copies the results into `research/results/`
   and records the chosen base model in DECISIONS.md.

## Phase 3: SinhalaGPT from scratch
Needs Phase 1 and notebook 02a finished (02b is not needed).
1. Import `notebooks/03_sinhalagpt.ipynb`, Accelerator **GPU T4 x2**, Internet **On**, secrets
   attached, **Save & Run All**. About 1–3 GPU hours.
2. If the last cell prints `NOT FINISHED`, run the notebook again: it continues from the checkpoint
   in `pavithadeesha/sfm-sinhalagpt`.
3. Done when `https://huggingface.co/datasets/pavithadeesha/sfm-results` contains
   `phase3/training_curves.png`. Tell Claude.

## Phase 4: continued pretraining (CPT)
Needs Phase 1 and notebook 02a finished, and the Gemma licence accepted (done for Phase 2).
GPU use is spread over several sessions; training prints its measured speed and the hours left
after 10 steps and every 100 steps.
1. **Mixes first (CPU, no GPU quota):** import `notebooks/04a_cpt_data.ipynb`, Accelerator
   **None**, Internet **On**, secrets attached, **Save & Run All**. About 45 minutes. If it stops early,
   run it again: finished mixes are skipped. Done when it prints `done in ... min`.
2. Import `notebooks/04_cpt.ipynb`, Accelerator **GPU T4 x2**, Internet **On**, secrets attached.
   Leave `RUN = "main"`. **Save & Run All.** The first session starts with the fp16 stability
   check (about 20–60 minutes) and prints its result before training.
   The device line shows one GPU (`"gpus": ["Tesla T4"]`): the second is hidden on purpose
   (DECISIONS #61). The stability check runs only once; later sessions reuse its result.
   After the first session (it ran on two GPUs by mistake) the next one prints
   `not resuming from checkpoint-247 ... starting again from step 0`. That is expected.
3. While the notebook prints `NOT FINISHED`, run it again (Save & Run All, no changes): it continues
   from the checkpoint in `pavithadeesha/sfm-cpt-main`.
4. Done when the last cell shows the comparison table. Paste the output to Claude.
5. Then the ablations, one session each, in this order: set `RUN = "abl-base"`, Save & Run All;
   then `abl-ro0`, then `abl-base-s2` (abl-base with another seed: no ablation can be judged until
   its gap to abl-base is known, DECISIONS #64), then `abl-ro10`, `abl-ro20`, `abl-en0`, `abl-en5`,
   `abl-tokext`. Changing `RUN` is the only edit.
   **Two at once (DECISIONS #65):** first check how Kaggle counts quota. Note the GPU hours left
   (the GPU quota shown in the notebook editor's side panel) before a one-run
   session and after it. If it went down by about the session's length (about 4.3 h for an ablation),
   both GPUs cost the same as one, so run two at once:
   - **Import `notebooks/04_cpt.ipynb` again** (its cells changed: it now has `RUN2`).
   - Set `RUN` and `RUN2`, then Save & Run All. Pairs, in order: `abl-base-s2` + `abl-ro10`,
     `abl-ro20` + `abl-en0`, `abl-en5` + `abl-tokext`.
   - Output lines start with `[abl-ro10]` or `[abl-ro20]`. Paste the whole output to Claude.
   - `abl-base` and `abl-base-s2` cannot run together (same data folder); the notebook refuses.
   If the quota went down by about twice the session's length, keep running one at a time.
6. If the stability check fails for both models, the notebook stops with
   `no base model passed the stability check`. Paste the output to Claude; do not retry.

## Phase 5: instruction tuning, merge, GGUF
Needs Phase 4 `main` finished. Three notebooks; only the second uses GPU quota (about 2.5 hours).
1. **Data and merged model (CPU):** import `notebooks/05a_sft_prep.ipynb`, Accelerator **None**,
   Internet **On**, secrets attached, **Save & Run All**. About 15 minutes. Done when it prints
   `done in ... min`; the private model `pavithadeesha/sfm-gemma3-1b-si` now exists on the Hub.
2. **Training (GPU):** import `notebooks/05_sft.ipynb`, Accelerator **GPU T4 x2**, Internet **On**,
   secrets attached. Leave `RUN = "sft-main"` and `RUN2 = "sft-gemma"`. **Save & Run All.** Output
   lines start with `[sft-main]` or `[sft-gemma]`. If a run prints `NOT FINISHED`, run the notebook
   again (no changes): both continue from their checkpoints. Done when the last cell shows the
   tables, the chart and the sample answers. Paste the whole output to Claude.
   If Claude asks for a rerun after a fix to the sample answers (DECISIONS #76), run it again the
   same way: finished runs skip training and scoring and only regenerate the samples (about
   30 minutes).
3. **GGUF (CPU):** import `notebooks/05b_gguf.ipynb`, Accelerator **None**, Internet **On**, secrets
   attached, **Save & Run All**. About 30 minutes (most of it builds llama.cpp). Done when it prints
   `pushed: https://huggingface.co/pavithadeesha/sfm-gemma3-1b-si-it-GGUF`. If it prints
   `CHECKS FAILED`, nothing was pushed: paste the output to Claude.

## Phase 6: evaluation
Needs Phase 5 finished. Two notebooks; only the first uses GPU quota. Every finished model x test is
saved to the Hub at once, so a run that stops (time or quota) loses at most the test in progress:
run the same notebook again and it continues.
1. **Accuracy, week 1 (GPU, about 40 minutes):** import `notebooks/06_eval.ipynb`, Accelerator
   **GPU T4 x2**, Internet **On**, secrets attached. Leave `STEP = "week1"`. **Save & Run All.**
   Output lines start with `[gpu0]` or `[gpu1]`. Done when the last cell shows the accuracy tables
   and chart. Paste the whole output to Claude.
2. **Real Romanized comments (CPU, no GPU quota, about 2-3 hours):** import
   `notebooks/06a_realrom.ipynb`, Accelerator **None**, Internet **On**, secrets attached,
   **Save & Run All**. It can run at the same time as step 1. Done when it prints the tables and
   `done in ... min`. Paste the output to Claude.
3. **Week 2, after the weekly GPU quota resets (about 3 hours of GPU):** open `06_eval.ipynb`
   again, set `STEP = "week2"`, **Save & Run All**. It scores Llama-3-8B, SinLlama and
   SinhalaGPT, then FLORES+ translation for the four 1B models. If it stops, run it again.

## Local machine (optional)
```powershell
make venv
make install-dev
make check
```
`make` comes from Chocolatey (already installed). Local Python is 3.12; CI tests 3.11 and 3.13; Kaggle runs 3.13.

## Troubleshooting
| Symptom | Fix |
| --- | --- |
| `Secret 'HF_TOKEN' not found` | Add-ons → Secrets → toggle the secret on for this notebook. |
| `git clone` fails | Internet must be On; repo must be public; check `REPO_URL`. |
| `401`/`403` from the Hub | Token is read-only or gated access not granted; see step 1. |
| No GPU in `nvidia-smi` | Session options → Accelerator → GPU; phone must be verified. |
| `Private storage limit reached` from the Hub | Paste the output to Claude: old checkpoint history fills the storage; Claude squashes it (DECISIONS #68). The Hub can take up to 36 h to count the freed space; once Claude reports the usage has dropped, run the notebook again and it resumes. |
| Out of GPU quota | Wait for the weekly reset, or use Colab (same notebook; add secrets in Colab's key icon). |
