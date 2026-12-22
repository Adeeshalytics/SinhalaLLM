BPB on the frozen test sets, each run against **llama-3-8b** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### sinhalagpt-small

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 500 | 0.7325 | 0.5163 | -0.2162 | [-0.2240, -0.2088] | -29.5% |
| romanized_synth | 500 | 2.7688 | 3.1417 | +0.3729 | [+0.3493, +0.3963] | +13.5% |
| mixed_synth | 500 | 1.9376 | 2.2048 | +0.2672 | [+0.2529, +0.2810] | +13.8% |
| english | 500 | 0.7006 | 2.0497 | +1.3491 | [+1.3281, +1.3696] | +192.6% |
| romanized_belebele | 488 | 2.7702 | 3.4284 | +0.6582 | [+0.6431, +0.6733] | +23.8% |
