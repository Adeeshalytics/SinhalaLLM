# Phase 6 results

## Multiple choice, zero-shot, accuracy % (95% CI)

Primary: the option with the highest log-likelihood per byte. Chance is 25%.
Simple rules that use no model: always the most common answer (pre-registered), and always
the longest or the shortest option (added after the first run, DECISIONS #84).

### Belebele, Sinhala script (n = 900)

Simple rules: most common answer 27.9%, longest option 24.6%, shortest option 26.8%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 31.0 | 27.9 to 33.9 | 33.6 |
| cpt-main | 32.6 | 29.7 to 35.4 | 34.7 |
| sft-gemma | 32.2 | 29.1 to 35.2 | 32.9 |
| sft-main | 33.6 | 30.6 to 36.7 | 34.9 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | +1.6 | -0.8 to +4.0 |
| sft-main vs sft-gemma | +1.3 | -0.8 to +3.3 |
| sft-main vs cpt-main | +1.0 | -1.0 to +3.0 |
| sft-gemma vs gemma-3-1b-pt | +1.2 | -0.6 to +3.0 |

### Belebele, Romanized (n = 900)

Simple rules: most common answer 27.9%, longest option 25.9%, shortest option 27.8%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 26.1 | 23.3 to 29.0 | 28.8 |
| cpt-main | 26.7 | 24.0 to 29.6 | 27.3 |
| sft-gemma | 27.4 | 24.4 to 30.4 | 27.8 |
| sft-main | 26.9 | 24.2 to 29.9 | 29.8 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | +0.6 | -2.4 to +3.7 |
| sft-main vs sft-gemma | -0.6 | -3.1 to +2.3 |
| sft-main vs cpt-main | +0.2 | -1.2 to +1.7 |
| sft-gemma vs gemma-3-1b-pt | +1.3 | -0.9 to +3.7 |

### Belebele, English (n = 900)

Simple rules: most common answer 27.9%, longest option 23.3%, shortest option 26.8%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 45.9 | 42.7 to 49.1 | 44.7 |
| cpt-main | 42.8 | 39.6 to 45.9 | 43.0 |
| sft-gemma | 45.8 | 42.4 to 49.0 | 44.8 |
| sft-main | 43.7 | 40.3 to 46.8 | 43.3 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | -3.1 | -5.1 to -1.1 |
| sft-main vs sft-gemma | -2.1 | -3.9 to -0.3 |
| sft-main vs cpt-main | +0.9 | -0.9 to +2.7 |
| sft-gemma vs gemma-3-1b-pt | -0.1 | -1.9 to +1.7 |

### SinhalaMMLU (easy) (n = 1734)

Simple rules: most common answer 27.4%, longest option 29.2%, shortest option 22.9%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 26.2 | 24.2 to 28.3 | 24.7 |
| cpt-main | 28.4 | 26.3 to 30.5 | 25.6 |
| sft-gemma | 26.3 | 24.3 to 28.4 | 24.9 |
| sft-main | 28.3 | 26.2 to 30.3 | 26.5 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | +2.1 | +0.1 to +4.2 |
| sft-main vs sft-gemma | +2.0 | +0.1 to +3.8 |
| sft-main vs cpt-main | -0.1 | -1.6 to +1.5 |
| sft-gemma vs gemma-3-1b-pt | +0.1 | -1.3 to +1.5 |
