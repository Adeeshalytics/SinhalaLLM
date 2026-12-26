BPB on the frozen test sets, each run against **gemma-3-1b-pt** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### cpt-abl-base

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 1000 | 0.7331 | 0.5971 | -0.1360 | [-0.1390, -0.1330] | -18.6% |
| romanized_synth | 1000 | 3.0928 | 1.9573 | -1.1355 | [-1.1527, -1.1188] | -36.7% |
| mixed_synth | 1000 | 2.3231 | 1.4219 | -0.9012 | [-0.9133, -0.8897] | -38.8% |
| english | 1000 | 0.8698 | 0.8650 | -0.0048 | [-0.0058, -0.0037] | -0.5% |
| romanized_belebele | 488 | 3.0277 | 2.1581 | -0.8696 | [-0.8818, -0.8574] | -28.7% |
