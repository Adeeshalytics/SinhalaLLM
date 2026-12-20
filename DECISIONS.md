# Decisions

Each entry: date, decision, reason. Newest at the bottom.

## 2026-12-20 · Phase 0

1. **Continued pretraining is core; instruction tuning second.** Instruction tuning teaches
   answer format, not the language.
2. **Base model chosen by measurement (Phase 2), not by name.** Tokens per Sinhala word and
   bits-per-byte on held-out text in each script decide.
3. **All cross-model comparisons use bits-per-byte (BPB).** Perplexity is per token and is not
   comparable across tokenizers.
4. **SinLlama is a baseline, evaluation only (4-bit).** It is the obvious prior work; it was not
   evaluated on Romanized text, which is this project's gap.
5. **Romanized Sinhala is a first-class test category and data experiment.** Synthetic Singlish
   comes from our own transliterator; real Romanized text is test-only.
6. **Two custom tokenizers: SentencePiece BPE and Unigram, 16K** (8K/32K as an ablation).
   Byte-level BPE adds little because each Sinhala character is already 3 UTF-8 bytes.
7. **Gradio only for the demo, framed as a language and tokenizer explorer**, not a tutor:
   a 0.5B–1B model gives confident wrong answers to facts and maths.
8. **Notebooks authored as Python (`notebooks/src/*.py`) and built to `.ipynb`.** Plain-text
   sources diff and lint cleanly; a CI check fails if a built notebook is stale.
9. **Python 3.11 is the target (CI, Kaggle-compatible); local dev uses 3.12** because 3.11 is
   not installed on the dev laptop. Code avoids 3.12-only features.
10. **CI installs only light dev dependencies in Phase 0.** CPU torch is added to CI when the
    first torch-dependent tests land (Phase 2/3), to keep early CI fast.
11. **GitHub repo: `Adeeshalytics/SinhalaLLM` (public); Hugging Face namespace: `pavithadeesha`.**
    The Python package is `sfm` regardless of the repo name.
12. **Commits are authored by the owner only, with no AI co-author trailer.**
