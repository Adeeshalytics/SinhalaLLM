# Data sources

Every external dataset or model is listed here **before** it is used, with the result of a
real existence check and its licence. `configs/sources.json` holds the machine-readable copy.

Status values: `unverified` (named in the brief, not yet checked), `verified` (Hub page or
`datasets` load checked on the date given), `blocked` (missing, renamed or licence forbids use).

## Pretraining corpora

| Name | Hub id / config | Status | Checked on | Licence | Redistribute? | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| FineWeb-2 | `HuggingFaceFW/fineweb-2` / `sin_Sinh` | unverified | | | | Phase 1 |
| Sinhala Wikipedia | `wikimedia/wikipedia` / `<date>.si` | unverified | | | | dump date to confirm |
| CulturaX | `uonlp/CulturaX` / `si` | unverified | | | | gated; off by default |
| English (anti-forgetting) | FineWeb-Edu sample | unverified | | | | Phase 4 |

## Instruction data

| Name | Hub id | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Aya (Sinhala rows) | to confirm | unverified | | | Phase 5 |

## Benchmarks (test only; also used for decontamination)

| Name | Hub id / config | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Belebele | `sin_Sinh` | unverified | | | |
| FLORES-200 | `sin_Sinh` / `eng_Latn` | unverified | | | |
| SinhalaMMLU | to confirm | unverified | | | |

## Models

| Name | Hub id | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` | unverified | | | candidate base |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | unverified | | | candidate base |
| Gemma-3-1B class | to confirm | unverified | | | candidate base; may be gated |
| SinLlama | `polyglots/SinLlama_v01` (adapter) | unverified | | | needs its Llama-3-8B base; eval only |

## Real Romanized test set

Collected by hand from public sources; test only. Sources, dates and licence notes go here
when collected. File: `data/romanized_real_test.txt` (not in git).
