# Data sources

Every external dataset or model is listed here **before** it is used, with the result of a
real existence check and its licence. `configs/sources.json` and `configs/benchmarks.json`
hold the machine-readable copies.

Status values: `unverified` (named in the brief, not yet checked), `verified` (checked on the
Hub on the date given: repo exists, files listed, columns read where access allows),
`gated` (exists, terms must be accepted before use), `blocked` (missing, renamed or licence
forbids use).

## Pretraining corpora

| Name | Hub id / files | Status | Checked on | Licence (Hub card) | Notes |
| --- | --- | --- | --- | --- | --- |
| FineWeb-2 | `HuggingFaceFW/fineweb-2`: `data/sin_Sinh/train/000_00000.parquet` (2.01 GB), `data/sin_Sinh/test/000_00000.parquet` (20.3 MB, 11,428 rows) | verified | 2026-12-20 | odc-by | Columns: text, id, dump, url, date, file_path, language, language_score, language_script, minhash_cluster_size, top_langs. Both of their splits go into our pool; we make our own splits. `sin_Sinh_removed` (their filtered-out text) is not used. |
| Sinhala Wikipedia | `wikimedia/wikipedia`: `20231101.si/train-00000-of-00001.parquet` (54.2 MB, 23,065 rows) | verified | 2026-12-20 | cc-by-sa-3.0, gfdl | Columns: id, url, title, text. 20231101 is the only Sinhala dump in this repo. Share-alike: derived text must keep CC BY-SA. |
| CulturaX | `uonlp/CulturaX`: `si/si_part_00000.parquet`, `si/si_part_00001.parquet` (3.03 GB total) | gated | 2026-12-20 | not stated on card metadata | Off by default. Columns and licence terms to be read after accepting the terms. |
| English (anti-forgetting, Phase 4) | `HuggingFaceFW/fineweb-edu` | verified (exists) | 2026-12-20 | odc-by | Sample and files chosen in Phase 4. |

## Instruction data (Phase 5)

| Name | Hub id | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Aya dataset | `CohereLabs/aya_dataset` (also reachable as `CohereForAI/aya_dataset`) | verified (exists) | 2026-12-20 | apache-2.0 | Sinhala rows and columns checked in Phase 5. |

## Benchmarks (test only; also used for decontamination)

| Name | Hub id / files | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Belebele | `facebook/belebele`: `data/sin_Sinh.jsonl` (900 rows), `data/sin_Latn.jsonl` | verified | 2026-12-20 | cc-by-sa-4.0 | Fields: link, question_number, flores_passage, question, mc_answer1-4, correct_answer_num, dialect, ds. **`sin_Latn` is a Romanized Sinhala version**: usable as a Romanized reading-comprehension test in Phase 6. |
| FLORES+ | `openlanguagedata/flores_plus`: `dev/sin_Sinh.jsonl`, `devtest/sin_Sinh.jsonl` (+ `eng_Latn`) | gated | 2026-12-20 | cc-by-sa-4.0 | Gated (auto-approve). The older `facebook/flores` repo is also gated; we use FLORES+. Field names read schema-agnostically for decontamination; checked in Phase 6 for evaluation. |
| SinhalaMMLU | `naist-nlp/SinhalaMMLU`: 14 files `TEST/easy/*.json` | gated | 2026-12-20 | not stated on card metadata | Only the "easy" test files are on the Hub as of this date. File schema to be confirmed after accepting terms. |

## Models (Phase 2)

| Name | Hub id | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` | unverified | | | candidate base |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | unverified | | | candidate base |
| Gemma-3-1B class | to confirm | unverified | | | candidate base; may be gated |
| SinLlama | `polyglots/SinLlama_v01` (adapter) | unverified | | | needs its Llama-3-8B base; eval only |

## Real Romanized test set

Collected by hand from public sources; test only. Sources, dates and licence notes go here
when collected. File: `data/romanized_real_test.txt` (not in git).

## How these were checked

```python
from huggingface_hub import HfApi

api = HfApi()
api.dataset_info("HuggingFaceFW/fineweb-2", files_metadata=True)  # gated flag, licence, file sizes
api.list_repo_files("naist-nlp/SinhalaMMLU", repo_type="dataset")  # file listing
```
Columns were read from the parquet schema of downloaded files (`pyarrow.parquet.ParquetFile(path).schema_arrow`).
