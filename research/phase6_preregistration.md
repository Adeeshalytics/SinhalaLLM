# Phase 6 pre-registration

Written on 2026-12-29, before any Phase 6 model was scored. The code that applies these rules is
`sfm/eval/mc.py`, `sfm/eval/realrom.py`, `sfm/eval/translate.py` and `sfm/eval/run.py` at the
commit that adds this file; any later change to a rule is logged in DECISIONS.md with its reason.

## Test data

| Test | Source (pinned revision) | Items |
| --- | --- | --- |
| Belebele, Sinhala script | `facebook/belebele` `data/sin_Sinh.jsonl` (`c8e56b6f`) | 900 |
| Belebele, Romanized | same repo, `data/sin_Latn.jsonl` | 900 (the same questions) |
| Belebele, English (control) | same repo, `data/eng_Latn.jsonl` | 900 (the same questions) |
| SinhalaMMLU, easy | `naist-nlp/SinhalaMMLU` `TEST/easy/*.json` (`f59f5551`), the few-shot file excluded | 1,734 |
| Real Romanized comments | `deshanksuman/SwaBhasha_Transliteration_Sinhala` `test.csv` (`90a1760d`) | 1,000 (see below) |
| FLORES+ | `openlanguagedata/flores_plus` `devtest` (`678db6d4`) | 300 per direction |

Belebele, FLORES+ and SinhalaMMLU text was removed from the pretraining corpus (Phase 1) and the
instruction data (Phase 5, 0 examples matched) by 50-character windows.

## Multiple choice

- Zero-shot. Prompt `{passage}\nQuestion: {question}\nAnswer:` (Belebele) or
  `Question: {question}\nAnswer:` (SinhalaMMLU), English labels for every language, the same raw
  prompt for the base and the chat models. The model's BOS token comes first.
- Each option is scored as the continuation `" " + option`: its total log-probability.
- **Primary metric:** accuracy, where the predicted option has the highest log-probability per
  UTF-8 byte of the continuation. Secondary: the highest total log-probability. Ties go to the
  lowest option number.
- Reference lines: chance, 25%; always giving the most common correct answer of the set.
- A prompt longer than the model window is cut from the left (SinhalaGPT: 512 tokens).

## Real Romanized comments

Rows whose Romanized side has no Sinhala letters and at least 20 Latin letters, and whose Sinhala
side is at least 95% Sinhala letters and at least 50 characters; exact duplicates dropped; ordered
by a hash of the row id; a comment whose Sinhala side shares a 50-character window with any
document of the corpus train split is dropped; the first 1,000 left are the set. Metric: BPB on the
comments as typed (`real_romanized`) and on the same comments in Sinhala script
(`real_romanized_sinhala`). Diagnostic only, never tuned on: chrF of our noise-free romanizer's
output against the typed comments.

## Translation

300 devtest sentences by a hash of their id; 5 fixed examples from dev (at most 200 characters
each); `English: ...` / `Sinhala: ...` lines; greedy decoding, one prompt per call, at most 200 new
tokens, output cut at the first newline. Metric: corpus chrF++ (sacrebleu, word order 2).

## Statistics

95% percentile bootstrap intervals, 2,000 resamples (1,000 for chrF++), seed 0, resampling items.
Model differences use a paired bootstrap on the same items. A difference is called an
improvement or a loss only when its 95% interval excludes zero; an accuracy whose interval
contains 25% is called "not distinguishable from chance". All comparisons are reported, with no
correction for multiple comparisons.

## Hypotheses

| # | Comparison | Expected |
| --- | --- | --- |
| H1 | cpt-main vs gemma-3-1b-pt, Belebele Sinhala script | higher accuracy |
| H2 | cpt-main vs gemma-3-1b-pt, Belebele Romanized | higher accuracy |
| H3 | cpt-main vs gemma-3-1b-pt, SinhalaMMLU | higher accuracy |
| H4 | sft-main vs sft-gemma, the same three tests | higher accuracy |
| H5 | cpt-main vs gemma-3-1b-pt, Belebele English (control) | no gain; a small loss is possible (English test-set BPB +2.4%, DECISIONS #63) |
| H6 | 15% synthetic Romanized (cpt-abl-base) vs 0% (cpt-abl-ro0), real Romanized BPB | lower BPB |
| H7 | cpt-main vs gemma-3-1b-pt, real Romanized BPB | lower BPB |
| H8 | cpt-main vs gemma-3-1b-pt, FLORES+ English to Sinhala | higher chrF++ |

Known risk, stated in advance: 1B models may score close to chance on 4-way multiple choice in
Sinhala; then the accuracy comparisons can show no difference even where BPB differs, and that
result is reported as it is.
