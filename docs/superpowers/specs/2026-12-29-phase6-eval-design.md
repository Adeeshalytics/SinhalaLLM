# Phase 6: evaluation harness (design)

Approved by the owner on 2026-12-29 ("Start Phase 6" after the proposed plan). The blind human
evaluation is left out: the owner did not take up the offer of a rating hour; it goes to BACKLOG.

## Intent

All Phase 2-5 evidence is bits-per-byte. Phase 6 adds task evidence, so the research question
(how much do a Sinhala-aware tokenizer, continued pretraining and synthetic Romanized data help a
small open model under free-tier compute?) is answered with accuracy and translation quality,
each with a bootstrap 95% CI. Then `research/report.md` is filled in from result files.

Goals
- Multiple-choice accuracy on Belebele (`sin_Sinh`, `sin_Latn`, `eng_Latn` as a control) and
  SinhalaMMLU (public "easy" level, 1,734 questions).
- Part (c) on *real* Singlish: BPB on real Romanized social-media comments
  (`deshanksuman/SwaBhasha_Transliteration_Sinhala`, Apache-2.0), test-only.
- FLORES+ chrF++ in both directions (week 2).
- The 8B references (Llama-3-8B, SinLlama) and SinhalaGPT on the multiple-choice tests (week 2).

Non-goals: blind human evaluation (BACKLOG); new training; tuning anything on a test set.
Anti-goals: a result chosen after seeing numbers (scoring rules are written down before the first
run, `research/phase6_preregistration.md`); a model that looks better only because of contamination.

## Constraints

About 1.4 GPU hours left this week (owner to confirm in Kaggle). CPU notebooks cost no quota.
Every GPU job resumable (one result file per model x task, pushed to `<user>/sfm-results/phase6/`
as soon as it exists; `--max-minutes` via `Deadline`).

## Approaches (scoring multiple choice)

1. **Lettered options** ("A. ... B. ... Answer: B"): the MMLU standard, but 1B base models score at
   chance on it, so it would measure format-following, not Sinhala. Rejected.
2. **Cloze log-likelihood, full sequences**: score each option as a continuation of the prompt,
   four forward passes per question. Simple, works for every model; ~2.6M tokens per model, about
   33 minutes per 1B model at the measured ~1,300 tok/s. Too slow for this week's quota.
3. **Cloze log-likelihood with a shared context** (picked): the prompt is run once, its KV cache is
   repeated for the four options. Identical scores to (2) up to float error, ~3x fewer tokens.
   Each run checks it against (2) on the first questions and falls back to (2) on any mismatch;
   SinhalaGPT (no KV cache) always uses (2).

## Design

Scoring rules (pre-registered):
- Belebele prompt `{passage}\nQuestion: {question}\nAnswer:`; SinhalaMMLU `Question: {question}\nAnswer:`;
  the option is the continuation `" " + option`. English labels for every language and model (the
  chat models get the same raw prompt). Zero-shot. The model's BOS (else EOS) is prepended.
- Primary metric: accuracy where the predicted option has the highest log-likelihood per UTF-8
  byte. Also reported: highest total log-likelihood. Ties go to the lowest option number.
- Reference lines: chance (25%) and "always the most common answer" per set.
- 95% CIs: percentile bootstrap over questions, 2,000 resamples, seed 0; paired bootstrap for
  model differences. Main comparisons: cpt-main vs gemma-3-1b-pt, sft-main vs sft-gemma.
- Context longer than the model's window: truncated from the left (SinhalaGPT, 512 tokens).

Models (week 1, fp32, two at a time on the two T4s): gemma-3-1b-pt, cpt-main (merged
`<user>/sfm-gemma3-1b-si`), sft-gemma (Gemma + `<user>/sfm-sft-sft-gemma`), sft-main (merged
`<user>/sfm-gemma3-1b-si-it`). Week 2: llama-3-8b and sinllama (4-bit), sinhalagpt.

Real Romanized set (CPU): from SwaBhasha `test.csv` at a pinned revision, keep pairs whose
Romanized side has no Sinhala letters and whose Sinhala side is >= 95% Sinhala letters and
>= 50 characters (so each has at least one 50-character contamination window); drop exact
duplicates; take 1,000 by id hash. Two sets with the same ids: `real_romanized` and
`real_romanized_sinhala` (the same comments in Sinhala script). The Sinhala side is scanned
against the corpus train split with the Phase 4 contamination scanner; overlapping comments are
reported and excluded from the headline. Models: gemma, cpt-main, the Romanized-share ablations
(ro0, ro10, base = 15%, ro20, base-s2 for seed noise), sft-gemma, sft-main; scored on CPU with
`sfm.eval.bpb`. Diagnostic (not tuned on): chrF of `romanize(Sinhala)` against the real
Romanized text, on these comments and on Belebele `sin_Latn`.

Translation (week 2): FLORES+ devtest, 300 sentences by id hash, both directions, 5-shot with
fixed examples from dev, `English: ...\nSinhala: ...` prompts, greedy, one prompt per call
(never padded, DECISIONS #76), stop at the first newline, max 200 new tokens; chrF++ (sacrebleu,
word order 2) with bootstrap CIs over sentences.

Entry point `python -m sfm.eval.run` with subcommands `mc`, `realrom`, `translate`, `report`;
notebooks `06_eval` (GPU: mc, later translate) and `06a_realrom` (CPU). Results in
`research/results/phase6/`.

## Left to the builder

Batching inside the shared-context scorer; exact file layout under `phase6/`; chart style.
