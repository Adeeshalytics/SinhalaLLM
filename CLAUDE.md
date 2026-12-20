# CLAUDE.md: rules for working in this repo

Project: Sinhala Foundation Model (SFM). A small, well-evaluated Sinhala LM for Sinhala script,
Romanized Sinhala ("Singlish") and mixed Sinhala/English. Full brief: README.md and DECISIONS.md.

## Roles
- Claude writes all code, tests, notebooks and docs.
- The owner only creates accounts, adds secrets and clicks "Run" on Kaggle notebooks.
  Anything the owner must do goes in docs/RUNBOOK.md as exact steps.

## Hard constraints
- Budget USD 0. Compute: Kaggle free GPU (T4/P100, ~30 h/week, 12 h sessions), Colab as backup,
  laptop CPU for preprocessing. No paid APIs, no Docker, no databases.
- T4 has no bf16: train in fp16 with GradScaler, or QLoRA. Pick the dtype with `sfm.env.amp_dtype()`;
  never trust `torch.cuda.is_bf16_supported()`, which returns True on a T4 (emulated bf16).
- Every GPU job is resumable: checkpoint about every 30 min, push to HF Hub, and stop cleanly
  before the session limit via `--max-minutes` (use `sfm.env.Deadline`).
- Large files (data, checkpoints, weights, tokenizer models, GGUF) never go in git; they go to HF Hub.
- Python: Kaggle runs 3.13 (torch 2.11, CUDA 13); CI tests 3.11 and 3.13; local dev uses 3.12.

## Honesty rules
- NEVER invent dataset names, configs, column names, model ids or results.
  Verify each external dataset/model on its Hub page or with a `datasets`/`huggingface_hub` call,
  and record its licence in docs/DATA_SOURCES.md. If unsure, make it a config value with
  `verified: false` and flag it in the phase report with a one-line check the owner can run.
- Every number in README.md or research/ must come from a file in research/results/ produced by code.
- Report negative results.

## Evaluation rules
- Never compare perplexity across tokenizers. Use bits-per-byte:
  BPB = total NLL in nats / (ln 2 * UTF-8 bytes of the text).
- Test data stays strictly separate from training data; decontaminate against Belebele,
  FLORES and SinhalaMMLU. Real Romanized test data is test-only, never training.
- Fixed seeds and decoding settings; bootstrap 95% CIs for accuracy and chrF++.

## Engineering rules
- Small commits per feature, clear messages. `make check` (lint + tests + smoke) passes on CPU
  before every phase report.
- Tests are CPU-only and use the synthetic fixture (`sfm/fixtures.py`); torch-dependent tests
  are marked `@pytest.mark.torch` and skip cleanly when torch is missing.
- Notebooks are authored as percent-format Python in `notebooks/src/` and built with
  `make notebooks`; never hand-edit `notebooks/*.ipynb`. Each notebook: CONFIG cell first, then
  install, `git clone` of the repo, secrets from Kaggle (`HF_TOKEN`, `HF_USER`), resume from Hub
  if a checkpoint exists, push outputs at the end.
- Read secrets only through `sfm.env.get_secret`; never print them.
- Keep docs/ARCHITECTURE.md current so the owner can explain every component in an interview.
- Work in phases; stop after each with a report: what was built, tests passing, owner actions.
- Scope creep goes to docs/BACKLOG.md, not into the current phase.
