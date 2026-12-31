# Phase 6: evaluation

Rules fixed before any run: [`phase6_preregistration.md`](phase6_preregistration.md). Every
number below is from [`results/phase6/summary/tables.md`](results/phase6/summary/tables.md)
(built by `python -m sfm.eval.run report`). Decisions: DECISIONS.md #79–#88.

## Zero-shot multiple choice

Accuracy % with 95% bootstrap intervals; the option with the highest log-likelihood per byte wins.
Week 1 scored the four 1B models, week 2 the references (Llama-3-8B and SinLlama in 4-bit) and
SinhalaGPT.

| model | Belebele Sinhala (900) | Belebele Romanized (900) | Belebele English (900) | SinhalaMMLU easy (1,734) |
| --- | ---: | ---: | ---: | ---: |
| gemma-3-1b-pt | 31.0 | 26.1 | 45.9 | 26.2 |
| cpt-main | 32.6 | 26.7 | 42.8 | 28.4 |
| sft-gemma | 32.2 | 27.4 | 45.8 | 26.3 |
| sft-main | 33.6 | 26.9 | 43.7 | 28.3 |
| llama-3-8b | 35.0 | 27.1 | 55.3 | 28.6 |
| sinllama | 40.3 | 25.3 | 44.0 | 35.7 |
| sinhalagpt | 25.1 | 24.3 | 24.8 | 26.7 |
| best simple rule | 27.9 (most common answer) | 27.9 (most common answer) | 27.9 (most common answer) | 29.2 (longest option) |

![Zero-shot multiple-choice accuracy with 95% CIs](results/phase6/summary/mc_accuracy.png)

### Pre-registered hypotheses

| # | comparison | result (points, paired 95% CI) | verdict |
| --- | --- | --- | --- |
| H1 | CPT vs Gemma, Belebele Sinhala script | +1.6 (−0.8 to +4.0) | not shown |
| H2 | CPT vs Gemma, Belebele Romanized | +0.6 (−2.4 to +3.7) | not shown; all models at chance |
| H3 | CPT vs Gemma, SinhalaMMLU | +2.1 (+0.1 to +4.2) | improvement, weak (see below) |
| H4 | SFT on CPT vs SFT on Gemma | Sinhala +1.3 (−0.8 to +3.3); Romanized −0.6 (−3.1 to +2.3); SinhalaMMLU +2.0 (+0.1 to +3.8) | 1 of 3 |
| H5 | CPT vs Gemma, Belebele English (control) | −3.1 (−5.1 to −1.1) | a loss, as allowed for |
| H6–H8 | real Romanized BPB, translation | | pending |

### What this shows

- **The large BPB gains do not turn into accuracy gains at 1B scale.** CPT cut Sinhala BPB by 29%
  and Romanized BPB by 38% (Phase 4). On Belebele, the gain in Sinhala-script accuracy is +1.6
  points and not distinguishable from zero. This is the risk stated in the pre-registration: a
  1B model reads Sinhala better but still cannot answer reading-comprehension questions much
  above chance, so 4-way accuracy cannot separate the models.
- **Romanized Belebele is at chance for every model.** All four intervals contain 25%.
- **The SinhalaMMLU gain passes the pre-registered rule, but it is weak.** The interval's lower
  end is +0.1, there is no correction for the 16 comparisons, and both CPT models score below
  always choosing the longest option (29.2%). That line was added after the run (DECISIONS #84)
  and decides nothing, but it means no 1B model here shows subject knowledge in Sinhala.
- **English drops 3.1 points after CPT**, the same direction as the +2.4% English BPB of Phase 4.
  Instruction tuning does not repair it (−2.1 points after the same SFT).
- **No position bias.** Each model predicts each option number on 22–28% of items in every test.

### The reference models (week 2, descriptive)

| comparison | Sinhala script | SinhalaMMLU | English |
| --- | --- | --- | --- |
| SinLlama vs Llama-3-8B | +5.3 (+2.4 to +8.2) | +7.1 (+4.7 to +9.6) | −11.3 (−14.3 to −8.4) |
| cpt-main vs Llama-3-8B | −2.4 (−5.4 to +0.3) | −0.2 (−2.5 to +2.0) | −12.6 (−15.3 to −9.7) |
| cpt-main vs SinLlama | −7.8 (−10.6 to −4.9) | −7.3 (−9.7 to −5.0) | −1.2 (−4.8 to +2.1) |

- **At 8B, Sinhala pretraining does show up as accuracy.** SinLlama beats its base model by 5.3
  points on Belebele and 7.1 on SinhalaMMLU, and it is the only model above the longest-option
  rule on SinhalaMMLU. It pays with 11.3 points of English, far more than our 3.1.
- **cpt-main is not shown to differ from Llama-3-8B on the Sinhala tests**, with an eighth of the
  parameters; it is clearly behind SinLlama.
- **Romanized Belebele defeats every model**, the 8B ones included: all intervals contain 25%.
- **SinhalaGPT (16.8M parameters) is at chance everywhere**, as expected at that size.

### Run

Week 1: 16 model × test runs on two Kaggle T4s in 28.2 minutes, all with the cached-prompt
scoring; its check against full sequences differed by at most 4.7e-6 relative (tolerance 0.002).
Week 2: the 4-bit models differed by 0.06–0.31%; the four runs above the tolerance used full
sequences, as designed (DECISIONS #88).
