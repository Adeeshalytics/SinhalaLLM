# Sinhala Foundation Model (SFM)

A small, well-evaluated Sinhala language model that handles the three ways people write Sinhala:
**Sinhala script**, **Romanized Sinhala ("Singlish")** and **mixed Sinhala/English**. Built with a
budget of USD 0 on Kaggle and Colab free GPUs.

**Research question:** under free-tier compute, how much do (a) a Sinhala-aware tokenizer,
(b) continued pretraining and (c) synthetic Romanized data improve a small open model on
Sinhala-script, Romanized and mixed-script text?

Working paper title: *Script-Robust Sinhala Language Modelling Under Free-Tier Compute:
Tokenization, Continued Pretraining and Synthetic Romanization.*

## Status

| Phase | What | Status |
| --- | --- | --- |
| 0 | Scaffold, tests, CI, runbook | done |
| 1 | Corpus pipeline (clean, dedup, decontaminate, split) | done: FineWeb-2 + Sinhala Wikipedia, about 1.13M training documents |
| 2 | Tokenizers, romanizer, base-model selection by BPB | done: base model Gemma-3-1B; Llama-3-8B and SinLlama references scored ([selection](research/results/phase2/selection.md)) |
| 3 | SinhalaGPT from scratch | done: 16.8M parameters, 600M tokens in 2.7 GPU hours ([vs Gemma-3-1B](research/results/phase3/vs_gemma-3-1b-pt/comparison.md)) |
| 4 | Continued pretraining (CPT) | main run done: vs Gemma-3-1B, Sinhala −29%, Romanized Sinhala (Belebele `sin_Latn`: formal text transliterated to Latin script, not chat-style Singlish) −38%, English +2.4% ([comparison](research/results/phase4/main/comparison.md)); ablations: abl-base, abl-ro0, abl-ro10, abl-ro20, abl-en0, abl-en5, abl-tokext and the seed repeat abl-base-s2 done ([abl-base](research/results/phase4/abl-base/comparison.md), [abl-ro0](research/results/phase4/abl-ro0/comparison.md), [abl-ro10](research/results/phase4/abl-ro10/comparison.md), [abl-ro20](research/results/phase4/abl-ro20/comparison.md), [abl-en0](research/results/phase4/abl-en0/comparison.md), [abl-en5](research/results/phase4/abl-en5/comparison.md), [abl-tokext](research/results/phase4/abl-tokext/comparison.md), [abl-base-s2](research/results/phase4/abl-base-s2/comparison.md)); write-up to come |
| 5 | Instruction tuning, merge, GGUF | not started |
| 6 | Evaluation harness | not started |
| 7 | Gradio Space and release | not started |

**Contamination audit:** 312 of the 1,000 Sinhala test paragraphs share text with the training
corpus. On the 688 clean paragraphs every model gap above moves by at most about 2 percentage points
(CPT vs Gemma-3-1B on Sinhala: −27.9% instead of −29.2%) and no conclusion changes
([audit](research/results/contamination/report.md), DECISIONS #66).

Every number in this table comes from a file in `research/results/` produced by code. The paper's
results (`research/report.md`) are filled in once the evaluation harness (`python -m sfm.eval.run`,
Phase 6) has run.

## Layout

```
sfm/          Python package (text processing, tokenizers, romanizer, GPT, fine-tuning, eval)
configs/      data sources and training configs
notebooks/    Kaggle notebooks (built from notebooks/src/*.py)
app/          Gradio Space
tests/        CPU-only pytest suite on a synthetic Sinhala fixture
docs/         DATA_SOURCES, ARCHITECTURE, RUNBOOK
research/     report and results files
```

Large files (data, checkpoints, weights) live on the Hugging Face Hub, never in git.

## Quick start (local, CPU)

```bash
make venv          # local dev uses Python 3.12; CI tests 3.11 and 3.13; Kaggle runs 3.13
make install-dev   # tests + lint only
make check         # lint + tests + smoke
```

GPU work runs on Kaggle: see [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Licence

Code: Apache-2.0. Data and model licences are listed per source in
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
