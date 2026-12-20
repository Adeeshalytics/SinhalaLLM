# Architecture

How every component works and why, written so it can be explained in an interview.
Sections are filled in as each phase lands.

## Overview

```
raw sources ──► sfm.data_build (clean, dedup, decontaminate, split) ──► HF dataset (private)
                                   │
                    ┌──────────────┼──────────────────────┐
                    ▼              ▼                      ▼
          sfm.tokenizer (SP BPE/Unigram)   sfm.romanize (Sinhala→Latin, noisy)
                    │              │                      │
                    ▼              ▼                      ▼
          sfm.gpt (from scratch)   sfm.finetune.cpt (base model + LoRA) ──► sfm.finetune.sft ──► merge ──► GGUF
                    │                                      │
                    └──────────────► sfm.eval (BPB, benchmarks) ◄─┘ ──► research/results ──► app/
```

## Phase 0: foundations

### `sfm.sinhala`: Unicode constants
Sinhala occupies U+0D80–U+0DFF. A written syllable is a **consonant** (ක), optionally followed
by a **dependent vowel sign** (කා, කි) or the **virama / al-lakuna** U+0DCA (ක්), which kills
the inherent vowel. Conjuncts are formed with **virama + ZWJ (U+200D)**: for example
yansaya ද්‍ය = ද + ් + ZWJ + ය, and rakaransaya ශ්‍ර = ශ + ් + ZWJ + ර. So ZWJ *after a
virama* carries meaning and must be kept; ZWJ/ZWNJ anywhere else is noise.

Four vowel signs have canonical decompositions (ෙ + ා → ො, etc.). Text from the web contains
both forms, so the pipeline normalises to **NFC** first; otherwise the same word would get
different byte sequences, different tokens and duplicate-detection misses.

`sinhala_letter_ratio` counts Sinhala letters (including combining signs, which Python's
`str.isalpha` does not count) against letters in other scripts, ignoring digits and punctuation.
A threshold of 0.5 keeps code-switched Sinhala/English text while dropping mostly-English pages.

### `sfm.fixtures`: synthetic test corpus
Real corpora are too big and too slow for unit tests. The fixture generates labelled documents
(`clean_si`, `mixed`, `romanized`, `html`, `boilerplate`, `dup_exact`, `dup_near`, `non_nfc`,
`stray_zw`, `repeated_lines`, ...) from the Sinhala syllable inventory, deterministically from a
seed. Because each document carries the label of the defect it contains, tests can assert that
each cleaning rule removes exactly the documents it should.

### `sfm.env`: runtime helpers
- `get_secret`: environment variable, then Kaggle secrets, then Colab secrets. One code path
  for all runtimes.
- `Deadline` / `Every`: Kaggle kills sessions at 12 h and quota is weekly. Training loops ask
  `deadline.should_stop()` and checkpoint on `Every(30)`, then push to the Hub, so any session
  can die without losing more than ~30 minutes.
- `set_seed`, `device_report`: reproducibility and logging.

### Notebooks
Authored as percent-format Python in `notebooks/src/`, built to `.ipynb` by
`scripts/build_notebooks.py`. Every notebook starts with a CONFIG cell, clones the repo,
installs the package, reads secrets and resumes from the Hub, so the notebook holds no logic
of its own: everything testable lives in `sfm/`.
