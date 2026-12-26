BPB on the frozen test sets, each run against **sinllama** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### cpt-main

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 500 | 0.4585 | 0.5146 | +0.0561 | [+0.0509, +0.0613] | +12.2% |
| romanized_synth | 500 | 3.2171 | 1.5747 | -1.6424 | [-1.6695, -1.6145] | -51.0% |
| mixed_synth | 500 | 2.1277 | 1.1512 | -0.9765 | [-0.9966, -0.9569] | -45.9% |
| english | 500 | 1.2530 | 0.8855 | -0.3676 | [-0.3758, -0.3595] | -29.3% |
| romanized_belebele | 488 | 3.2530 | 1.8661 | -1.3870 | [-1.4016, -1.3725] | -42.6% |
