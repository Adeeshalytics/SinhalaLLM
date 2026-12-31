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
| 4 | Continued pretraining (CPT) | done ([write-up](research/phase4.md), [tables](research/results/phase4/summary/tables.md)): main run vs Gemma-3-1B, Sinhala −29%, Romanized Sinhala (Belebele `sin_Latn`: formal text transliterated to Latin script, not chat-style Singlish) −38%, English +2.4%; SinLlama (8B) is still 12% better on Sinhala. Ablations at 20M tokens: synthetic Romanized data is what teaches real Romanized text (10% gives most of the gain), 10% English keeps English at the base model's level, 8,000 added Sinhala tokens give −2.1% on Sinhala |
| 5 | Instruction tuning, merge, GGUF | done: after the same Aya SFT, the CPT model's held-out Sinhala answers are 15.4% lower in BPB than plain Gemma-3-1B's (DECISIONS #77); merged chat model and GGUF files (f16, q8_0, Q4_K_M; all checks passed, DECISIONS #78) on the Hub; sample answers in `research/results/phase5/summary/samples.md` ([runbook](docs/RUNBOOK.md#phase-5-instruction-tuning-merge-gguf)) |
| 6 | Evaluation | in progress ([rules](research/phase6_preregistration.md), [tables](research/results/phase6/summary/tables.md), [write-up](research/phase6.md)): zero-shot multiple choice for seven models. CPT vs Gemma-3-1B: Belebele Sinhala +1.6 points (95% CI −0.8 to +4.0, no difference shown), SinhalaMMLU +2.1 (+0.1 to +4.2, but below the 29.2% of always choosing the longest option), English −3.1 (−5.1 to −1.1). The BPB gains of Phase 4 do not show up as accuracy at 1B; at 8B they do (SinLlama vs Llama-3-8B: Sinhala +5.3, SinhalaMMLU +7.1, English −11.3). CPT is not shown to differ from Llama-3-8B on the Sinhala tests. Romanized Belebele is at chance for every model. On 1,000 real Romanized texts typed by people, CPT lowers BPB by 30.2% against Gemma-3-1B, and 15% synthetic Romanized training data lowers it by 18.6% against none (both outside the seed gap), at a 2.3% cost on the same texts in Sinhala script. Translation pending |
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
