# Backlog

Ideas outside the current phase's done-when list. Pulled in only by a decision in DECISIONS.md.

- Second human rater for the blind evaluation (months 2-3).
- Tokenizer-extension vocab sizes beyond +8K/+16K.
- ZWJ normalisation ablation: add the missing ZWJ in common conjuncts (ක්ර → ක්‍ර) in web text and
  measure the effect on tokenizer fertility and BPB.
- Sinhala-language blocklist terms, chosen from reviewing real removed/kept samples.
- Use both Kaggle T4s (DDP / `accelerate`) for SinhalaGPT and CPT once single-GPU runs work.
- More sources: CulturaX `si` (gated, ~3 GB), a news corpus (NSINA), SinhaLegal; domain tags by host.
