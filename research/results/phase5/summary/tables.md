### Answer BPB on the held-out instruction sets (lower is better)

| set | answers | gemma-3-1b-pt | cpt-main | sft-gemma | sft-main |
| --- | ---: | ---: | ---: | ---: | ---: |
| sinhala | 500 | 0.6735 | 0.5576 | 0.6121 | 0.5175 |
| romanized | 500 | 2.6551 | 1.6212 | 2.1298 | 1.5664 |
| mixed | 500 | 2.0833 | 1.2084 | 1.5787 | 1.1645 |
| english | 241 | 0.5126 | 0.5458 | 0.4549 | 0.4822 |

### Paired comparisons (Δ = b − a, negative = b is better; bootstrap 95% CI over answers)

| measures | a | b | set | BPB a | BPB b | Δ | 95% CI | relative | CI excludes 0 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| CPT, after SFT | sft-gemma | sft-main | sinhala | 0.6121 | 0.5175 | -0.0946 | [-0.1017, -0.0866] | -15.4% | yes |
| CPT, after SFT | sft-gemma | sft-main | romanized | 2.1298 | 1.5664 | -0.5633 | [-0.5933, -0.5328] | -26.5% | yes |
| CPT, after SFT | sft-gemma | sft-main | mixed | 1.5787 | 1.1645 | -0.4142 | [-0.4299, -0.3978] | -26.2% | yes |
| CPT, after SFT | sft-gemma | sft-main | english | 0.4549 | 0.4822 | +0.0272 | [+0.0232, +0.0316] | +6.0% | yes |
| SFT on the CPT model | cpt-main | sft-main | sinhala | 0.5576 | 0.5175 | -0.0400 | [-0.0469, -0.0343] | -7.2% | yes |
| SFT on the CPT model | cpt-main | sft-main | romanized | 1.6212 | 1.5664 | -0.0548 | [-0.0664, -0.0453] | -3.4% | yes |
| SFT on the CPT model | cpt-main | sft-main | mixed | 1.2084 | 1.1645 | -0.0439 | [-0.0523, -0.0367] | -3.6% | yes |
| SFT on the CPT model | cpt-main | sft-main | english | 0.5458 | 0.4822 | -0.0637 | [-0.0731, -0.0553] | -11.7% | yes |
| SFT on plain Gemma | gemma-3-1b-pt | sft-gemma | sinhala | 0.6735 | 0.6121 | -0.0614 | [-0.0706, -0.0541] | -9.1% | yes |
| SFT on plain Gemma | gemma-3-1b-pt | sft-gemma | romanized | 2.6551 | 2.1298 | -0.5253 | [-0.5707, -0.4817] | -19.8% | yes |
| SFT on plain Gemma | gemma-3-1b-pt | sft-gemma | mixed | 2.0833 | 1.5787 | -0.5045 | [-0.5376, -0.4747] | -24.2% | yes |
| SFT on plain Gemma | gemma-3-1b-pt | sft-gemma | english | 0.5126 | 0.4549 | -0.0576 | [-0.0673, -0.0491] | -11.2% | yes |
| CPT, before SFT | gemma-3-1b-pt | cpt-main | sinhala | 0.6735 | 0.5576 | -0.1159 | [-0.1233, -0.1082] | -17.2% | yes |
| CPT, before SFT | gemma-3-1b-pt | cpt-main | romanized | 2.6551 | 1.6212 | -1.0339 | [-1.0952, -0.9739] | -38.9% | yes |
| CPT, before SFT | gemma-3-1b-pt | cpt-main | mixed | 2.0833 | 1.2084 | -0.8748 | [-0.9129, -0.8396] | -42.0% | yes |
| CPT, before SFT | gemma-3-1b-pt | cpt-main | english | 0.5126 | 0.5458 | +0.0333 | [+0.0276, +0.0395] | +6.5% | yes |

### Frozen test sets: the tuned model against its start model (plain-text BPB)

| run | against | set | start BPB | tuned BPB | Δ | 95% CI | relative |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| sft-gemma | gemma-3-1b-pt | sinhala | 0.7331 | 0.7290 | -0.0040 | [-0.0051, -0.0030] | -0.5% |
| sft-gemma | gemma-3-1b-pt | romanized_synth | 3.0928 | 2.4646 | -0.6283 | [-0.6395, -0.6182] | -20.3% |
| sft-gemma | gemma-3-1b-pt | mixed_synth | 2.3231 | 1.8029 | -0.5202 | [-0.5278, -0.5129] | -22.4% |
| sft-gemma | gemma-3-1b-pt | english | 0.8698 | 0.8722 | +0.0024 | [+0.0019, +0.0030] | +0.3% |
| sft-gemma | gemma-3-1b-pt | romanized_belebele | 3.0277 | 2.4994 | -0.5283 | [-0.5368, -0.5197] | -17.4% |
| sft-main | cpt-main | sinhala | 0.5191 | 0.5391 | +0.0200 | [+0.0193, +0.0208] | +3.9% |
| sft-main | cpt-main | romanized_synth | 1.5784 | 1.5948 | +0.0164 | [+0.0153, +0.0175] | +1.0% |
| sft-main | cpt-main | mixed_synth | 1.1565 | 1.1767 | +0.0201 | [+0.0193, +0.0210] | +1.7% |
| sft-main | cpt-main | english | 0.8905 | 0.8947 | +0.0042 | [+0.0036, +0.0047] | +0.5% |
| sft-main | cpt-main | romanized_belebele | 1.8661 | 1.8701 | +0.0040 | [+0.0026, +0.0054] | +0.2% |
