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
