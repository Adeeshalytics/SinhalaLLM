BPB on the frozen test sets, each run against **sinllama** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### sinhalagpt-small

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 500 | 0.4585 | 0.5163 | +0.0578 | [+0.0526, +0.0627] | +12.6% |
| romanized_synth | 500 | 3.2171 | 3.1417 | -0.0754 | [-0.0997, -0.0530] | -2.3% |
| mixed_synth | 500 | 2.1277 | 2.2048 | +0.0771 | [+0.0643, +0.0890] | +3.6% |
| english | 500 | 1.2530 | 2.0497 | +0.7967 | [+0.7806, +0.8134] | +63.6% |
| romanized_belebele | 488 | 3.2530 | 3.4284 | +0.1753 | [+0.1592, +0.1911] | +5.4% |
