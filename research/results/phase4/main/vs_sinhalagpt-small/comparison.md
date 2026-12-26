BPB on the frozen test sets, each run against **sinhalagpt-small** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### cpt-main

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 1000 | 0.5232 | 0.5191 | -0.0041 | [-0.0064, -0.0015] | -0.8% |
| romanized_synth | 1000 | 3.1402 | 1.5784 | -1.5618 | [-1.5754, -1.5479] | -49.7% |
| mixed_synth | 1000 | 2.2103 | 1.1565 | -1.0538 | [-1.0649, -1.0424] | -47.7% |
| english | 1000 | 2.0634 | 0.8905 | -1.1729 | [-1.1844, -1.1609] | -56.8% |
| romanized_belebele | 488 | 3.4284 | 1.8661 | -1.5623 | [-1.5761, -1.5489] | -45.6% |
