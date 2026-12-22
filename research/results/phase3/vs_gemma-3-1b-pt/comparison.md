BPB on the frozen test sets, each run against **gemma-3-1b-pt** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### sinhalagpt-small

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 1000 | 0.7331 | 0.5232 | -0.2099 | [-0.2153, -0.2047] | -28.6% |
| romanized_synth | 1000 | 3.0928 | 3.1402 | +0.0473 | [+0.0304, +0.0652] | +1.5% |
| mixed_synth | 1000 | 2.3231 | 2.2103 | -0.1127 | [-0.1234, -0.1028] | -4.9% |
| english | 1000 | 0.8698 | 2.0634 | +1.1936 | [+1.1810, +1.2060] | +137.2% |
| romanized_belebele | 488 | 3.0277 | 3.4284 | +0.4007 | [+0.3848, +0.4166] | +13.2% |
