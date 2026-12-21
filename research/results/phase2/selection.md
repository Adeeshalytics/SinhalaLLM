Score = mean BPB over sinhala, romanized_synth, mixed_synth, romanized_belebele. Rule: smallest candidate within 3% of the best score (2.2872).

**Chosen base model: gemma-3-1b-pt**

| model | role | params (M) | weights | score | sinhala | romanized_synth | mixed_synth | english | romanized_belebele | Sinhala tokens/word |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama-3-8b | reference | 4,541 | 4bit | 2.0522 | 0.7325 | 2.7688 | 1.9376 | 0.7006 | 2.7702 | 11.31 |
| sinllama | baseline | 8,289 | 4bit | 2.2641 | 0.4585 | 3.2171 | 2.1277 | 1.2530 | 3.2530 | 1.56 |
| qwen3-1.7b-base | candidate | 1,721 | float16 | 2.2872 | 0.9681 | 3.0072 | 2.2322 | 0.8351 | 2.9414 | 9.09 |
| gemma-3-1b-pt | candidate | 1,000 | float32 | 2.2942 | 0.7331 | 3.0928 | 2.3231 | 0.8698 | 3.0277 | 3.06 |
| qwen2.5-1.5b | candidate | 1,544 | float16 | 2.3651 | 1.1241 | 3.0306 | 2.3390 | 0.8217 | 2.9669 | 9.09 |
| qwen3-0.6b-base | candidate | 596 | float16 | 2.3950 | 1.0820 | 3.0984 | 2.3647 | 0.9230 | 3.0350 | 9.09 |
| gemma-3-270m | candidate | 268 | float32 | 2.4667 | 0.8720 | 3.2359 | 2.5898 | 0.9936 | 3.1692 | 3.06 |
| qwen2.5-0.5b | candidate | 494 | float16 | 2.5329 | 1.2997 | 3.1551 | 2.5841 | 0.9275 | 3.0928 | 9.09 |

### All models on the same texts

Some models were scored on fewer texts (8B references: 500 per set). Here every model is scored on the first 500 sinhala, 500 romanized_synth, 500 mixed_synth, 500 english, 488 romanized_belebele texts, recomputed from the stored per-text values. The choice above does not use this table.

| model | role | sinhala | romanized_synth | mixed_synth | english | romanized_belebele |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sinllama | baseline | 0.4585 | 3.2171 | 2.1277 | 1.2530 | 3.2530 |
| gemma-3-1b-pt | candidate | 0.7308 | 3.1038 | 2.3264 | 0.8665 | 3.0277 |
| llama-3-8b | reference | 0.7325 | 2.7688 | 1.9376 | 0.7006 | 2.7702 |
| gemma-3-270m | candidate | 0.8684 | 3.2472 | 2.5893 | 0.9863 | 3.1692 |
| qwen3-1.7b-base | candidate | 0.9660 | 3.0156 | 2.2340 | 0.8313 | 2.9414 |
| qwen3-0.6b-base | candidate | 1.0794 | 3.1078 | 2.3652 | 0.9171 | 3.0350 |
| qwen2.5-1.5b | candidate | 1.1222 | 3.0409 | 2.3411 | 0.8184 | 2.9669 |
| qwen2.5-0.5b | candidate | 1.2974 | 3.1638 | 2.5860 | 0.9230 | 3.0928 |
