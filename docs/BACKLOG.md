# Backlog

Ideas outside the current phase's done-when list. Pulled in only by a decision in DECISIONS.md.

- Second human rater for the blind evaluation (months 2-3).
- Tokenizer-extension vocab sizes beyond +8K/+16K.
- Tokenizer extension by merging pieces into the BPE model (vocab + merges) instead of Hugging Face
  "added tokens", which are matched greedily in raw text before the base tokenizer runs.
- CPT on both T4s (DDP) and a longer main run if the 100M-token run is still improving at the end.
- ZWJ normalisation ablation: add the missing ZWJ in common conjuncts (ක්ර → ක්‍ර) in web text and
  measure the effect on tokenizer fertility and BPB.
- Sinhala-language blocklist terms, chosen from reviewing real removed/kept samples.
- Use both Kaggle T4s (DDP / `accelerate`) for SinhalaGPT and CPT once single-GPU runs work.
- Romanizer agreement with Belebele `sin_Latn` (chrF of romanize(sin_Sinh) vs sin_Latn) as a
  reported diagnostic in Phase 6, without tuning on it.
- Tune romanizer noise rates against the *real* Romanized test set's character statistics once
  it is collected (allowed by the plan; Belebele must not be used for this).
- More sources: CulturaX `si` (gated, ~3 GB), a news corpus (NSINA), SinhaLegal; domain tags by host.
- SinhalaGPT: use both Kaggle T4s with DDP (about 1.8x throughput); currently one GPU.
- SinhalaGPT: KV cache in `generate` for faster sampling (only matters for the app).
- SinhalaGPT scaling sweep (tiny/small/base at equal GPU time) to show the data/compute trade-off.

## From the external review (2026-12-26)

- Eval-set paragraph selection: drop paragraphs repeated across many corpus documents (boilerplate)
  when any new test set is built (DECISIONS #66a); the current sets stay frozen.
- Out-of-domain Sinhala test sets: FLORES+ devtest `sin_Sinh` and Belebele `sin_Sinh` passages (the
  same passages as `sin_Latn`, so the script gap is measured on identical content). About 1–2 GPU
  hours to score every model.
- Move the eval-text check before romanization in `cpt_data.build_mix` for any new mix.
- Real Singlish test set: check the IndoNLP 2025 Romanized-Sinhala shared-task data (Hub page,
  licence) before using it; test only.
- Phase 6: score multiple-choice answers by log-likelihood and show the chance line.

## From Phase 5

- Long instruction examples: 525 Aya examples over 1,024 tokens (27% of example tokens) are dropped;
  train with 2,048-token blocks or split long answers (DECISIONS #72).
- A second SFT seed, to put a noise floor under the sft-main vs sft-gemma gap (DECISIONS #74).
- The machine-translated Aya collection (`sinhala/`) as extra SFT data, filtered by a quality
  classifier, measured against human-written Aya only.
- Multi-turn chat data; the Phase 5 data is single-turn.
- Attention masks that stop packed examples from seeing each other (block-diagonal masks).
- Decoding for the app: greedy answers often repeat a line to the token limit (DECISIONS #76);
  try a repetition penalty or sampling, and count repeats in the report.
- GGUF quality: answer BPB of each GGUF file with `llama-perplexity` on the held-out answers, to
  measure what q8_0 and Q4_K_M cost (DECISIONS #78 compares three greedy answers only).

## From Phase 6

- Blind human evaluation: Sinhala speakers rate pairs of answers (sft-main vs sft-gemma) without
  knowing which model wrote them. Needs about an hour from two or three raters; the owner did not
  take it up in Phase 6.
- SinhalaMMLU medium and hard levels: only "easy" is public; the README says to contact the authors.
- Few-shot multiple choice (e.g. 5-shot), and lettered options for the 8B models; Phase 6 is
  zero-shot cloze only.
- Real Romanized text from other sources (chat, YouTube) once collected, to check that the SwaBhasha
  result is not one domain's.
