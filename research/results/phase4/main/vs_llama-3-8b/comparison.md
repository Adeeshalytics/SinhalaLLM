BPB on the frozen test sets, each run against **llama-3-8b** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### cpt-main

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 500 | 0.7325 | 0.5146 | -0.2179 | [-0.2249, -0.2114] | -29.8% |
| romanized_synth | 500 | 2.7688 | 1.5747 | -1.1941 | [-1.2216, -1.1662] | -43.1% |
| mixed_synth | 500 | 1.9376 | 1.1512 | -0.7863 | [-0.8041, -0.7692] | -40.6% |
| english | 500 | 0.7006 | 0.8855 | +0.1848 | [+0.1768, +0.1934] | +26.4% |
| romanized_belebele | 488 | 2.7702 | 1.8661 | -0.9041 | [-0.9171, -0.8906] | -32.6% |
