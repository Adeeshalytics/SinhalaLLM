# Phase 6: evaluation

Rules fixed before any run: [`phase6_preregistration.md`](phase6_preregistration.md). Every
number below is from [`results/phase6/summary/tables.md`](results/phase6/summary/tables.md)
(built by `python -m sfm.eval.run report`). Decisions: DECISIONS.md #79–#85.

## Week 1: zero-shot multiple choice, the four 1B models

Accuracy % with 95% bootstrap intervals; the option with the highest log-likelihood per byte wins.

| test (n) | gemma-3-1b-pt | cpt-main | sft-gemma | sft-main | best simple rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Belebele, Sinhala script (900) | 31.0 | 32.6 | 32.2 | 33.6 | 27.9 (most common answer) |
| Belebele, Romanized (900) | 26.1 | 26.7 | 27.4 | 26.9 | 27.9 (most common answer) |
| Belebele, English (900) | 45.9 | 42.8 | 45.8 | 43.7 | 27.9 (most common answer) |
| SinhalaMMLU, easy (1,734) | 26.2 | 28.4 | 26.3 | 28.3 | 29.2 (longest option) |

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
  and decides nothing, but it means no model here shows subject knowledge in Sinhala.
- **English drops 3.1 points after CPT**, the same direction as the +2.4% English BPB of Phase 4.
  Instruction tuning does not repair it (−2.1 points after the same SFT).
- **No position bias.** Each model predicts each option number on 22–28% of items in every test.

### Run

16 model × test runs on two Kaggle T4s in 28.2 minutes. Every run used the cached-prompt scoring;
its check against full sequences differed by at most 4.7e-6 relative (tolerance 0.002).
