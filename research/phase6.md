# Phase 6: evaluation

Rules fixed before any run: [`phase6_preregistration.md`](phase6_preregistration.md). Every
number below is from [`results/phase6/summary/tables.md`](results/phase6/summary/tables.md)
(built by `python -m sfm.eval.run report`). Decisions: DECISIONS.md #79–#89.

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
| H6–H7 | real Romanized BPB | see [Real Romanized text](#real-romanized-text-bits-per-byte) | both lower BPB |
| H8 | translation | | pending |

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

## Real Romanized text: bits per byte

Notebook 06a, on the Kaggle CPU. The test set is 1,000 texts from the SwaBhasha test split, as
people typed them in Roman letters (`real_romanized`), and the same texts in Sinhala script
(`real_romanized_sinhala`). All 6,492 candidates were scanned against the corpus train split:
5,011 (77%) share a 50-character window with it and were dropped, which left more than 1,000
clean texts (`sets/manifest.json`, `sets/overlap.json`). Our romanizer agrees with the typed
spellings at chrF 71.5 (lowercased), so this is real spelling variation, not our romanizer's
output.

| model | Romanized as typed | same texts, Sinhala script | extra bits in Roman letters |
| --- | ---: | ---: | ---: |
| gemma-3-1b-pt | 3.5428 | 1.0698 | +41.4% |
| cpt-abl-ro0 (0% synthetic Romanized) | 3.3145 | 0.9064 | +56.2% |
| cpt-abl-ro10 (10%) | 2.7469 | 0.9218 | +27.2% |
| cpt-abl-base (15%) | 2.6987 | 0.9270 | +24.3% |
| cpt-abl-base-s2 (15%, second seed) | 2.6924 | 0.9231 | +24.6% |
| cpt-abl-ro20 (20%) | 2.6620 | 0.9374 | +21.3% |
| cpt-main (15%, 100M tokens) | 2.4725 | 0.8362 | +26.3% |
| sft-gemma | 3.0967 | 1.0707 | +23.5% |
| sft-main | 2.4987 | 0.8304 | +28.5% |

BPB, lower is better. The ablations train on 20M tokens, cpt-main on 100M. The last column compares
total bits for the same 1,000 texts in the two scripts; it was added after the run (DECISIONS #89),
as were the adjacent-step comparisons quoted below.

| # | comparison | relative change (95% CI of the BPB difference) | verdict |
| --- | --- | --- | --- |
| H6 | 15% vs 0% synthetic Romanized, real Romanized | −18.6% (−0.639 to −0.593) | lower BPB |
| H7 | CPT vs Gemma, real Romanized | −30.2% (−1.098 to −1.043) | lower BPB |

The seed gap (`cpt-abl-base-s2` vs `cpt-abl-base`) is −0.2% on the Romanized texts and −0.4% on the
Sinhala-script ones, so every ablation difference below is larger than training noise (DECISIONS #64b).

- **Synthetic Romanized training transfers to Romanized text that people typed.** Without it, 20M
  tokens of CPT improve the typed texts by only 6.4% over Gemma (3.3145 against 3.5428); with 15%
  BPB falls a further 18.6%. This is a second outside source after Belebele `sin_Latn` in Phase 4, and
  a less formal one.
- **The first 10% does most of the work.** 0% → 10% is −17.1%; 10% → 15% is −1.8% and 15% → 20%
  −1.4% more. Each step has an interval that excludes zero.
- **It costs a little Sinhala script.** On the same texts in Sinhala script, 10%, 15% and 20% are
  +1.7%, +2.3% and +3.4% worse than 0%, in the same direction as on the Phase 4 Sinhala test set
  (+1.2% to +2.5%).
- **Training on Sinhala script alone widens the gap between the scripts.** Gemma needs 41% more
  bits for a text typed in Roman letters than for the same text in Sinhala script. After CPT with
  no Romanized data the gap is 56%; with 15% it is 24%, with 20% 21%.
- **More tokens help both scripts.** cpt-main (100M tokens) beats cpt-abl-base (20M, same mix) by
  8.4% on the typed texts and 9.8% on Sinhala script.
- **Instruction tuning moves the Romanized score.** SFT on plain Gemma lowers real Romanized BPB
  by 12.6% and leaves Sinhala script unchanged (+0.1%, interval contains zero); its data held 1,934
  synthetic Romanized examples (#71). SFT on the CPT model costs 1.1% on the typed texts.
- **These BPB gains do not show up in accuracy.** The same models are at chance on Romanized
  Belebele (above), so reading Romanized text better is not yet enough to answer questions in it.

## Run

06a scored nine models on two sets in 237.7 minutes on the Kaggle CPU (about 10 minutes per
model on the typed texts and 13–16 on Sinhala script), after a 7-minute corpus scan; no GPU time.

Week 1: 16 model × test runs on two Kaggle T4s in 28.2 minutes, all with the cached-prompt
scoring; its check against full sequences differed by at most 4.7e-6 relative (tolerance 0.002).
Week 2: the 4-bit models differed by 0.06–0.31%; the four runs above the tolerance used full
sequences, as designed (DECISIONS #88).
