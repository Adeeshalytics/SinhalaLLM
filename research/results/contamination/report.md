# Test-set contamination audit

A test paragraph is contaminated if any of its 50-character windows (normalised as in `sfm.decontam`) occurs in any of the 1,131,399 train-split documents. `romanized_synth` and `mixed_synth` are the same paragraphs as `sinhala`, so they share its clean subset.

**sinhala:** 312 of 1000 paragraphs contaminated (31.2%). Share of a paragraph's windows found in train text: > 0: 312, > 10%: 244, > 50%: 187, > 90%: 145.

## BPB on all, clean and contaminated paragraphs

| model | set | texts | clean | all | clean BPB | contaminated BPB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gemma-3-1b-pt | sinhala | 1000 | 688 | 0.7331 | 0.7474 | 0.6998 |
| gemma-3-1b-pt | romanized_synth | 1000 | 688 | 3.0928 | 3.0996 | 3.0771 |
| gemma-3-1b-pt | mixed_synth | 1000 | 688 | 2.3231 | 2.3349 | 2.2958 |
| gemma-3-270m | sinhala | 1000 | 688 | 0.8720 | 0.8847 | 0.8427 |
| gemma-3-270m | romanized_synth | 1000 | 688 | 3.2359 | 3.2431 | 3.2190 |
| gemma-3-270m | mixed_synth | 1000 | 688 | 2.5898 | 2.6005 | 2.5651 |
| llama-3-8b | sinhala | 500 | 341 | 0.7325 | 0.7408 | 0.7130 |
| llama-3-8b | romanized_synth | 500 | 341 | 2.7688 | 2.7694 | 2.7672 |
| llama-3-8b | mixed_synth | 500 | 341 | 1.9376 | 1.9456 | 1.9188 |
| qwen2.5-0.5b | sinhala | 1000 | 688 | 1.2997 | 1.3025 | 1.2931 |
| qwen2.5-0.5b | romanized_synth | 1000 | 688 | 3.1551 | 3.1597 | 3.1444 |
| qwen2.5-0.5b | mixed_synth | 1000 | 688 | 2.5841 | 2.5886 | 2.5735 |
| qwen2.5-1.5b | sinhala | 1000 | 688 | 1.1241 | 1.1306 | 1.1091 |
| qwen2.5-1.5b | romanized_synth | 1000 | 688 | 3.0306 | 3.0386 | 3.0120 |
| qwen2.5-1.5b | mixed_synth | 1000 | 688 | 2.3390 | 2.3478 | 2.3188 |
| qwen3-0.6b-base | sinhala | 1000 | 688 | 1.0820 | 1.0872 | 1.0699 |
| qwen3-0.6b-base | romanized_synth | 1000 | 688 | 3.0984 | 3.1046 | 3.0839 |
| qwen3-0.6b-base | mixed_synth | 1000 | 688 | 2.3647 | 2.3726 | 2.3465 |
| qwen3-1.7b-base | sinhala | 1000 | 688 | 0.9681 | 0.9758 | 0.9501 |
| qwen3-1.7b-base | romanized_synth | 1000 | 688 | 3.0072 | 3.0136 | 2.9924 |
| qwen3-1.7b-base | mixed_synth | 1000 | 688 | 2.2322 | 2.2417 | 2.2102 |
| sinllama | sinhala | 500 | 341 | 0.4585 | 0.4741 | 0.4216 |
| sinllama | romanized_synth | 500 | 341 | 3.2171 | 3.2226 | 3.2040 |
| sinllama | mixed_synth | 500 | 341 | 2.1277 | 2.1392 | 2.1008 |
| sinhalagpt-small | sinhala | 1000 | 688 | 0.5232 | 0.5473 | 0.4673 |
| sinhalagpt-small | romanized_synth | 1000 | 688 | 3.1402 | 3.1687 | 3.0740 |
| sinhalagpt-small | mixed_synth | 1000 | 688 | 2.2103 | 2.2333 | 2.1571 |
| cpt-abl-base-s2 | sinhala | 1000 | 688 | 0.5964 | 0.6163 | 0.5502 |
| cpt-abl-base-s2 | romanized_synth | 1000 | 688 | 1.9582 | 1.9987 | 1.8643 |
| cpt-abl-base-s2 | mixed_synth | 1000 | 688 | 1.4207 | 1.4524 | 1.3476 |
| cpt-abl-base | sinhala | 1000 | 688 | 0.5971 | 0.6170 | 0.5509 |
| cpt-abl-base | romanized_synth | 1000 | 688 | 1.9573 | 1.9976 | 1.8641 |
| cpt-abl-base | mixed_synth | 1000 | 688 | 1.4219 | 1.4537 | 1.3485 |
| cpt-abl-en0 | sinhala | 1000 | 688 | 0.5900 | 0.6100 | 0.5437 |
| cpt-abl-en0 | romanized_synth | 1000 | 688 | 1.9569 | 1.9969 | 1.8641 |
| cpt-abl-en0 | mixed_synth | 1000 | 688 | 1.4183 | 1.4498 | 1.3455 |
| cpt-abl-en5 | sinhala | 1000 | 688 | 0.5914 | 0.6113 | 0.5452 |
| cpt-abl-en5 | romanized_synth | 1000 | 688 | 1.9570 | 1.9966 | 1.8650 |
| cpt-abl-en5 | mixed_synth | 1000 | 688 | 1.4157 | 1.4476 | 1.3420 |
| cpt-abl-ro0 | sinhala | 1000 | 688 | 0.5865 | 0.6063 | 0.5406 |
| cpt-abl-ro0 | romanized_synth | 1000 | 688 | 3.0162 | 3.0253 | 2.9950 |
| cpt-abl-ro0 | mixed_synth | 1000 | 688 | 2.1589 | 2.1738 | 2.1245 |
| cpt-abl-ro10 | sinhala | 1000 | 688 | 0.5933 | 0.6132 | 0.5472 |
| cpt-abl-ro10 | romanized_synth | 1000 | 688 | 2.0475 | 2.0847 | 1.9610 |
| cpt-abl-ro10 | mixed_synth | 1000 | 688 | 1.4772 | 1.5070 | 1.4082 |
| cpt-abl-ro20 | sinhala | 1000 | 688 | 0.6013 | 0.6212 | 0.5550 |
| cpt-abl-ro20 | romanized_synth | 1000 | 688 | 1.8984 | 1.9395 | 1.8032 |
| cpt-abl-ro20 | mixed_synth | 1000 | 688 | 1.3859 | 1.4180 | 1.3119 |
| cpt-abl-tokext | sinhala | 1000 | 688 | 0.5845 | 0.6049 | 0.5374 |
| cpt-abl-tokext | romanized_synth | 1000 | 688 | 1.9474 | 1.9869 | 1.8559 |
| cpt-abl-tokext | mixed_synth | 1000 | 688 | 1.3840 | 1.4148 | 1.3128 |
| cpt-main | sinhala | 1000 | 688 | 0.5191 | 0.5389 | 0.4731 |
| cpt-main | romanized_synth | 1000 | 688 | 1.5784 | 1.6259 | 1.4681 |
| cpt-main | mixed_synth | 1000 | 688 | 1.1565 | 1.1920 | 1.0746 |

## Leak into the CPT Romanized streams (DECISIONS.md #64d)

Documents of the romanized and mixed streams whose Sinhala source shares a window with a test paragraph. The eval-text check ran after transliteration, so these entered training; 'caught' counts the ones the check still found in the transliterated text. 'reproduced' means the rebuilt mix matches the Hub mix's document and token counts exactly.

| run | reproduced | romanized: leaked / docs (caught) | mixed: leaked / docs (caught) | test paragraphs involved |
| --- | --- | ---: | ---: | ---: |
| main | yes | 38 / 7513 (75) | 54 / 6991 (18) | 24 |
| abl-base | yes | 10 / 1494 (12) | 12 / 1351 (5) | 10 |
| abl-ro10 | yes | 5 / 1032 (3) | 7 / 914 (3) | 9 |
| abl-ro20 | yes | 11 / 1946 (10) | 15 / 1906 (4) | 12 |
| abl-en0 | yes | 5 / 1487 (13) | 12 / 1454 (1) | 11 |
| abl-en5 | yes | 7 / 1383 (13) | 11 / 1432 (1) | 11 |
| abl-tokext | yes | 3 / 1430 (10) | 7 / 1628 (2) | 6 |

## Model gaps on all texts and on the clean subset

Δ = BPB(b) − BPB(a), paired bootstrap 95% CI over texts (negative: b is better).

| a | b | set | texts (clean) | Δ all | 95% CI | rel. | Δ clean | 95% CI | rel. |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| gemma-3-1b-pt | sinhalagpt-small | sinhala | 1000 (688) | -0.2099 | [-0.2153, -0.2047] | -28.6% | -0.2001 | [-0.2059, -0.1947] | -26.8% |
| gemma-3-1b-pt | sinhalagpt-small | romanized_synth | 1000 (688) | +0.0473 | [+0.0304, +0.0652] | +1.5% | +0.0691 | [+0.0474, +0.0899] | +2.2% |
| gemma-3-1b-pt | sinhalagpt-small | mixed_synth | 1000 (688) | -0.1127 | [-0.1234, -0.1028] | -4.9% | -0.1015 | [-0.1137, -0.0904] | -4.3% |
| gemma-3-1b-pt | cpt-main | sinhala | 1000 (688) | -0.2140 | [-0.2178, -0.2102] | -29.2% | -0.2085 | [-0.2129, -0.2044] | -27.9% |
| gemma-3-1b-pt | cpt-main | romanized_synth | 1000 (688) | -1.5145 | [-1.5344, -1.4949] | -49.0% | -1.4737 | [-1.4977, -1.4494] | -47.5% |
| gemma-3-1b-pt | cpt-main | mixed_synth | 1000 (688) | -1.1665 | [-1.1802, -1.1530] | -50.2% | -1.1429 | [-1.1595, -1.1275] | -48.9% |
| gemma-3-1b-pt | cpt-abl-base | sinhala | 1000 (688) | -0.1360 | [-0.1390, -0.1330] | -18.6% | -0.1304 | [-0.1336, -0.1275] | -17.4% |
| gemma-3-1b-pt | cpt-abl-base | romanized_synth | 1000 (688) | -1.1355 | [-1.1527, -1.1188] | -36.7% | -1.1020 | [-1.1229, -1.0812] | -35.5% |
| gemma-3-1b-pt | cpt-abl-base | mixed_synth | 1000 (688) | -0.9012 | [-0.9133, -0.8897] | -38.8% | -0.8812 | [-0.8960, -0.8679] | -37.7% |
| sinhalagpt-small | cpt-main | sinhala | 1000 (688) | -0.0041 | [-0.0064, -0.0015] | -0.8% | -0.0083 | [-0.0107, -0.0060] | -1.5% |
| sinhalagpt-small | cpt-main | romanized_synth | 1000 (688) | -1.5618 | [-1.5754, -1.5479] | -49.7% | -1.5428 | [-1.5590, -1.5265] | -48.7% |
| sinhalagpt-small | cpt-main | mixed_synth | 1000 (688) | -1.0538 | [-1.0649, -1.0424] | -47.7% | -1.0414 | [-1.0552, -1.0274] | -46.6% |
| llama-3-8b | cpt-main | sinhala | 500 (341) | -0.2179 | [-0.2249, -0.2114] | -29.8% | -0.2107 | [-0.2188, -0.2023] | -28.4% |
| llama-3-8b | cpt-main | romanized_synth | 500 (341) | -1.1941 | [-1.2216, -1.1662] | -43.1% | -1.1582 | [-1.1922, -1.1261] | -41.8% |
| llama-3-8b | cpt-main | mixed_synth | 500 (341) | -0.7863 | [-0.8041, -0.7692] | -40.6% | -0.7655 | [-0.7865, -0.7445] | -39.4% |
| sinllama | cpt-main | sinhala | 500 (341) | +0.0561 | [+0.0509, +0.0613] | +12.2% | +0.0559 | [+0.0497, +0.0624] | +11.8% |
| sinllama | cpt-main | romanized_synth | 500 (341) | -1.6424 | [-1.6695, -1.6145] | -51.0% | -1.6113 | [-1.6459, -1.5789] | -50.0% |
| sinllama | cpt-main | mixed_synth | 500 (341) | -0.9765 | [-0.9966, -0.9569] | -45.9% | -0.9591 | [-0.9833, -0.9355] | -44.8% |
| cpt-abl-base | cpt-abl-base-s2 | sinhala | 1000 (688) | -0.0007 | [-0.0011, -0.0003] | -0.1% | -0.0007 | [-0.0012, -0.0002] | -0.1% |
| cpt-abl-base | cpt-abl-base-s2 | romanized_synth | 1000 (688) | +0.0008 | [-0.0005, +0.0021] | +0.0% | +0.0011 | [-0.0004, +0.0026] | +0.1% |
| cpt-abl-base | cpt-abl-base-s2 | mixed_synth | 1000 (688) | -0.0012 | [-0.0021, -0.0003] | -0.1% | -0.0013 | [-0.0024, -0.0003] | -0.1% |
| cpt-abl-base | cpt-abl-ro0 | sinhala | 1000 (688) | -0.0106 | [-0.0110, -0.0101] | -1.8% | -0.0107 | [-0.0113, -0.0102] | -1.7% |
| cpt-abl-base | cpt-abl-ro0 | romanized_synth | 1000 (688) | +1.0589 | [+1.0426, +1.0749] | +54.1% | +1.0278 | [+1.0069, +1.0479] | +51.4% |
| cpt-abl-base | cpt-abl-ro0 | mixed_synth | 1000 (688) | +0.7370 | [+0.7262, +0.7482] | +51.8% | +0.7201 | [+0.7073, +0.7335] | +49.5% |
| cpt-abl-base | cpt-abl-ro10 | sinhala | 1000 (688) | -0.0038 | [-0.0042, -0.0034] | -0.6% | -0.0038 | [-0.0044, -0.0034] | -0.6% |
| cpt-abl-base | cpt-abl-ro10 | romanized_synth | 1000 (688) | +0.0901 | [+0.0879, +0.0923] | +4.6% | +0.0871 | [+0.0847, +0.0897] | +4.4% |
| cpt-abl-base | cpt-abl-ro10 | mixed_synth | 1000 (688) | +0.0553 | [+0.0537, +0.0569] | +3.9% | +0.0533 | [+0.0515, +0.0552] | +3.7% |
| cpt-abl-base | cpt-abl-ro20 | sinhala | 1000 (688) | +0.0042 | [+0.0037, +0.0046] | +0.7% | +0.0042 | [+0.0036, +0.0047] | +0.7% |
| cpt-abl-base | cpt-abl-ro20 | romanized_synth | 1000 (688) | -0.0589 | [-0.0606, -0.0572] | -3.0% | -0.0581 | [-0.0601, -0.0563] | -2.9% |
| cpt-abl-base | cpt-abl-ro20 | mixed_synth | 1000 (688) | -0.0360 | [-0.0372, -0.0347] | -2.5% | -0.0357 | [-0.0371, -0.0342] | -2.5% |
| cpt-abl-base | cpt-abl-en0 | sinhala | 1000 (688) | -0.0071 | [-0.0075, -0.0066] | -1.2% | -0.0070 | [-0.0075, -0.0065] | -1.1% |
| cpt-abl-base | cpt-abl-en0 | romanized_synth | 1000 (688) | -0.0005 | [-0.0021, +0.0011] | -0.0% | -0.0007 | [-0.0026, +0.0013] | -0.0% |
| cpt-abl-base | cpt-abl-en0 | mixed_synth | 1000 (688) | -0.0036 | [-0.0046, -0.0025] | -0.2% | -0.0039 | [-0.0052, -0.0026] | -0.3% |
| cpt-abl-base | cpt-abl-en5 | sinhala | 1000 (688) | -0.0057 | [-0.0062, -0.0053] | -1.0% | -0.0057 | [-0.0063, -0.0052] | -0.9% |
| cpt-abl-base | cpt-abl-en5 | romanized_synth | 1000 (688) | -0.0004 | [-0.0020, +0.0011] | -0.0% | -0.0010 | [-0.0027, +0.0008] | -0.1% |
| cpt-abl-base | cpt-abl-en5 | mixed_synth | 1000 (688) | -0.0062 | [-0.0073, -0.0051] | -0.4% | -0.0061 | [-0.0074, -0.0048] | -0.4% |
| cpt-abl-base | cpt-abl-tokext | sinhala | 1000 (688) | -0.0126 | [-0.0141, -0.0111] | -2.1% | -0.0122 | [-0.0139, -0.0104] | -2.0% |
| cpt-abl-base | cpt-abl-tokext | romanized_synth | 1000 (688) | -0.0100 | [-0.0117, -0.0081] | -0.5% | -0.0107 | [-0.0128, -0.0084] | -0.5% |
| cpt-abl-base | cpt-abl-tokext | mixed_synth | 1000 (688) | -0.0379 | [-0.0400, -0.0360] | -2.7% | -0.0389 | [-0.0413, -0.0365] | -2.7% |
