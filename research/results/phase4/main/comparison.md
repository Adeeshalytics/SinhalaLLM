BPB on the frozen test sets, each run against **gemma-3-1b-pt** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### cpt-main

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 1000 | 0.7331 | 0.5191 | -0.2140 | [-0.2178, -0.2102] | -29.2% |
| romanized_synth | 1000 | 3.0928 | 1.5784 | -1.5145 | [-1.5344, -1.4949] | -49.0% |
| mixed_synth | 1000 | 2.3231 | 1.1565 | -1.1665 | [-1.1802, -1.1530] | -50.2% |
| english | 1000 | 0.8698 | 0.8905 | +0.0207 | [+0.0191, +0.0226] | +2.4% |
| romanized_belebele | 488 | 3.0277 | 1.8661 | -1.1616 | [-1.1752, -1.1482] | -38.4% |
