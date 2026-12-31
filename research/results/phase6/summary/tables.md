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
| llama-3-8b | 35.0 | 31.8 to 38.2 | 36.9 |
| sinllama | 40.3 | 36.9 to 43.3 | 41.4 |
| sinhalagpt | 25.1 | 22.2 to 27.9 | 29.0 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | +1.6 | -0.8 to +4.0 |
| sft-main vs sft-gemma | +1.3 | -0.8 to +3.3 |
| sft-main vs cpt-main | +1.0 | -1.0 to +3.0 |
| sft-gemma vs gemma-3-1b-pt | +1.2 | -0.6 to +3.0 |
| sinllama vs llama-3-8b | +5.3 | +2.4 to +8.2 |
| cpt-main vs sinllama | -7.8 | -10.6 to -4.9 |
| cpt-main vs llama-3-8b | -2.4 | -5.4 to +0.3 |
| cpt-main vs sinhalagpt | +7.4 | +4.3 to +10.6 |

### Belebele, Romanized (n = 900)

Simple rules: most common answer 27.9%, longest option 25.9%, shortest option 27.8%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 26.1 | 23.3 to 29.0 | 28.8 |
| cpt-main | 26.7 | 24.0 to 29.6 | 27.3 |
| sft-gemma | 27.4 | 24.4 to 30.4 | 27.8 |
| sft-main | 26.9 | 24.2 to 29.9 | 29.8 |
| llama-3-8b | 27.1 | 24.1 to 30.0 | 27.9 |
| sinllama | 25.3 | 22.4 to 28.2 | 27.1 |
| sinhalagpt | 24.3 | 21.4 to 27.3 | 24.2 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | +0.6 | -2.4 to +3.7 |
| sft-main vs sft-gemma | -0.6 | -3.1 to +2.3 |
| sft-main vs cpt-main | +0.2 | -1.2 to +1.7 |
| sft-gemma vs gemma-3-1b-pt | +1.3 | -0.9 to +3.7 |
| sinllama vs llama-3-8b | -1.8 | -4.1 to +0.6 |
| cpt-main vs sinllama | +1.3 | -1.4 to +4.2 |
| cpt-main vs llama-3-8b | -0.4 | -3.4 to +2.6 |
| cpt-main vs sinhalagpt | +2.3 | -0.9 to +5.6 |

### Belebele, English (n = 900)

Simple rules: most common answer 27.9%, longest option 23.3%, shortest option 26.8%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 45.9 | 42.7 to 49.1 | 44.7 |
| cpt-main | 42.8 | 39.6 to 45.9 | 43.0 |
| sft-gemma | 45.8 | 42.4 to 49.0 | 44.8 |
| sft-main | 43.7 | 40.3 to 46.8 | 43.3 |
| llama-3-8b | 55.3 | 51.9 to 58.4 | 55.6 |
| sinllama | 44.0 | 40.8 to 47.3 | 44.0 |
| sinhalagpt | 24.8 | 22.0 to 27.7 | 27.4 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | -3.1 | -5.1 to -1.1 |
| sft-main vs sft-gemma | -2.1 | -3.9 to -0.3 |
| sft-main vs cpt-main | +0.9 | -0.9 to +2.7 |
| sft-gemma vs gemma-3-1b-pt | -0.1 | -1.9 to +1.7 |
| sinllama vs llama-3-8b | -11.3 | -14.3 to -8.4 |
| cpt-main vs sinllama | -1.2 | -4.8 to +2.1 |
| cpt-main vs llama-3-8b | -12.6 | -15.3 to -9.7 |
| cpt-main vs sinhalagpt | +18.0 | +14.1 to +21.6 |

### SinhalaMMLU (easy) (n = 1734)

Simple rules: most common answer 27.4%, longest option 29.2%, shortest option 22.9%.

| model | accuracy (per byte) | 95% CI | accuracy (total) |
|---|---:|---|---:|
| gemma-3-1b-pt | 26.2 | 24.2 to 28.3 | 24.7 |
| cpt-main | 28.4 | 26.3 to 30.5 | 25.6 |
| sft-gemma | 26.3 | 24.3 to 28.4 | 24.9 |
| sft-main | 28.3 | 26.2 to 30.3 | 26.5 |
| llama-3-8b | 28.6 | 26.6 to 30.7 | 25.3 |
| sinllama | 35.7 | 33.4 to 38.0 | 35.8 |
| sinhalagpt | 26.7 | 24.6 to 28.7 | 22.9 |

| comparison | difference (points) | 95% CI |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | +2.1 | +0.1 to +4.2 |
| sft-main vs sft-gemma | +2.0 | +0.1 to +3.8 |
| sft-main vs cpt-main | -0.1 | -1.6 to +1.5 |
| sft-gemma vs gemma-3-1b-pt | +0.1 | -1.3 to +1.5 |
| sinllama vs llama-3-8b | +7.1 | +4.7 to +9.6 |
| cpt-main vs sinllama | -7.3 | -9.7 to -5.0 |
| cpt-main vs llama-3-8b | -0.2 | -2.5 to +2.0 |
| cpt-main vs sinhalagpt | +1.7 | -0.6 to +3.9 |

## Real Romanized text: bits per byte (lower is better)

### real_romanized

| model | BPB |
|---|---:|
| gemma-3-1b-pt | 3.5428 |
| cpt-abl-ro0 | 3.3145 |
| cpt-abl-ro10 | 2.7469 |
| cpt-abl-base | 2.6987 |
| cpt-abl-base-s2 | 2.6924 |
| cpt-abl-ro20 | 2.6620 |
| cpt-main | 2.4725 |
| sft-gemma | 3.0967 |
| sft-main | 2.4987 |

| comparison | relative change | 95% CI of the BPB difference |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | -30.2% | -1.0979 to -1.0434 |
| cpt-abl-ro10 vs cpt-abl-ro0 | -17.1% | -0.5899 to -0.5457 |
| cpt-abl-base vs cpt-abl-ro0 | -18.6% | -0.6394 to -0.5928 |
| cpt-abl-ro20 vs cpt-abl-ro0 | -19.7% | -0.6766 to -0.6283 |
| cpt-abl-base-s2 vs cpt-abl-base | -0.2% | -0.0094 to -0.0032 |
| sft-main vs sft-gemma | -19.3% | -0.6136 to -0.5825 |
| cpt-abl-base vs cpt-abl-ro10 | -1.8% | -0.0522 to -0.0444 |
| cpt-abl-ro20 vs cpt-abl-base | -1.4% | -0.0401 to -0.0329 |
| cpt-main vs cpt-abl-base | -8.4% | -0.2351 to -0.2177 |
| sft-main vs cpt-main | +1.1% | +0.0233 to +0.0291 |
| sft-gemma vs gemma-3-1b-pt | -12.6% | -0.4670 to -0.4253 |

### real_romanized_sinhala

| model | BPB |
|---|---:|
| gemma-3-1b-pt | 1.0698 |
| cpt-abl-ro0 | 0.9064 |
| cpt-abl-ro10 | 0.9218 |
| cpt-abl-base | 0.9270 |
| cpt-abl-base-s2 | 0.9231 |
| cpt-abl-ro20 | 0.9374 |
| cpt-main | 0.8362 |
| sft-gemma | 1.0707 |
| sft-main | 0.8304 |

| comparison | relative change | 95% CI of the BPB difference |
|---|---:|---|
| cpt-main vs gemma-3-1b-pt | -21.8% | -0.2408 to -0.2266 |
| cpt-abl-ro10 vs cpt-abl-ro0 | +1.7% | +0.0143 to +0.0166 |
| cpt-abl-base vs cpt-abl-ro0 | +2.3% | +0.0194 to +0.0217 |
| cpt-abl-ro20 vs cpt-abl-ro0 | +3.4% | +0.0296 to +0.0323 |
| cpt-abl-base-s2 vs cpt-abl-base | -0.4% | -0.0050 to -0.0028 |
| sft-main vs sft-gemma | -22.4% | -0.2469 to -0.2343 |
| cpt-abl-base vs cpt-abl-ro10 | +0.6% | +0.0041 to +0.0062 |
| cpt-abl-ro20 vs cpt-abl-base | +1.1% | +0.0093 to +0.0115 |
| cpt-main vs cpt-abl-base | -9.8% | -0.0942 to -0.0877 |
| sft-main vs cpt-main | -0.7% | -0.0087 to -0.0030 |
| sft-gemma vs gemma-3-1b-pt | +0.1% | -0.0015 to +0.0031 |

### Romanized vs Sinhala script, the same texts

Extra total bits a model needs for the texts as typed in Roman letters, compared with the same
texts in Sinhala script (paired over texts; added after the first run, DECISIONS #89).

| model | extra bits | 95% CI |
|---|---:|---|
| gemma-3-1b-pt | +41.4% | +39.1% to +43.8% |
| cpt-abl-ro0 | +56.2% | +53.5% to +58.8% |
| cpt-abl-ro10 | +27.2% | +25.7% to +28.8% |
| cpt-abl-base | +24.3% | +22.8% to +25.8% |
| cpt-abl-base-s2 | +24.6% | +23.1% to +26.0% |
| cpt-abl-ro20 | +21.3% | +19.9% to +22.7% |
| cpt-main | +26.3% | +24.8% to +27.8% |
| sft-gemma | +23.5% | +21.9% to +25.2% |
| sft-main | +28.5% | +26.8% to +30.2% |
