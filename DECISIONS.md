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

## 2026-12-20 · Phase 1

13. **Read Hub parquet files directly (huggingface_hub + pyarrow), not `datasets` streaming.**
    FineWeb-2 Sinhala is one 2 GB file; direct reads are faster, need only the needed columns,
    and avoid streaming edge cases.
14. **Own numpy MinHash/LSH instead of `datasketch`.** Deterministic across processes (no salted
    `hash()`), vectorised, ~10 ms per 5,000-char document; `datasketch` removed from requirements.
15. **No language-ID model; Sinhala-letter ratio ≥ 0.5 instead** (as specified in the brief).
    It is transparent, needs no download and keeps code-switched paragraphs. Paragraph-level
    fastText LID from the original plan is dropped.
16. **Boilerplate line counts ignore exact-duplicate documents and lines over 200 chars**, so a
    syndicated article repeated on many sites does not get its own sentences stripped.
17. **Blocklist: whole words only, not applied to Wikipedia.** A trial on real data
    (all of Wikipedia + FineWeb-2's 11,428-doc test file) showed the substring version removing
    encyclopedic articles (Roman numerals, film titles, the article on pornography) while the real
    hits (casino and adult spam) were all in web text.
18. **We do not insert missing ZWJs.** Web text often writes ක්රීඩා (no ZWJ) where Wikipedia
    writes ක්‍රීඩා. Adding joiners means guessing intent; both spellings stay, and tokenizers will
    see both. A normalisation ablation is in the backlog.
19. **Decontamination uses exact 50-character windows and drops a document on any match**;
    match counts are kept per rule in stats.json so the rate can be reviewed.
20. **FineWeb-2's own train and test files both go into our pool**; our splits come only from
    `split_of(id)`.

## 2026-12-20 · Kaggle environment check

21. **Kaggle environment (as measured):** Python 3.13.16, torch 2.11.0+cu130, 2× Tesla T4
    (15.6 GB each), 31 GB RAM, 20 GB `/kaggle/working`. CI now tests Python 3.11 and 3.13
    (amends decision 9).
22. **Mixed-precision dtype comes from compute capability, not `torch.cuda.is_bf16_supported()`.**
    On the T4 that flag returned True (bf16 is emulated, not native). `sfm.env.amp_dtype()` returns
    fp16 below capability 8.0, so training uses fp16 + GradScaler on T4/P100.
23. **Two T4s are available** in the "GPU T4 x2" setting. Phases 3–4 start single-GPU; using both
    (DDP) is a later optimisation, logged in the backlog.
