BPB on the frozen test sets, each run against **gemma-3-1b-pt** on the same texts. Δ = run − base (negative is better), with a paired bootstrap 95% CI over texts.

### sft-gemma

| set | texts | base BPB | run BPB | Δ | 95% CI | relative |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| sinhala | 1000 | 0.7331 | 0.7290 | -0.0040 | [-0.0051, -0.0030] | -0.5% |
| romanized_synth | 1000 | 3.0928 | 2.4646 | -0.6283 | [-0.6395, -0.6182] | -20.3% |
| mixed_synth | 1000 | 2.3231 | 1.8029 | -0.5202 | [-0.5278, -0.5129] | -22.4% |
| english | 1000 | 0.8698 | 0.8722 | +0.0024 | [+0.0019, +0.0030] | +0.3% |
| romanized_belebele | 488 | 3.0277 | 2.4994 | -0.5283 | [-0.5368, -0.5197] | -17.4% |
