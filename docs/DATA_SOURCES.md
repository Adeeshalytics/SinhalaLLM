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
| English (anti-forgetting, Phase 4) | `HuggingFaceFW/fineweb-edu`: `sample/10BT/000_00000.parquet` to `002_00000.parquet` for training, `013_00000.parquet` for validation (14 files, 726,000 rows each, ~2.15 GB each) | verified | 2026-12-21 | odc-by | Not gated. Columns: text, id, dump, url, file_path, language, language_score, token_count, score, int_score. Read in order from the start of each file; checked against the eval-set texts before use. |

## Instruction data (Phase 5)

| Name | Hub id | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Aya dataset | `CohereLabs/aya_dataset` (also reachable as `CohereForAI/aya_dataset`), revision `f9ea04583f02a8f86404ff6c58bf75fe637df8a2`: `data/train-00000-of-00001.parquet` (137 MB, 202,362 rows), `data/test-00000-of-00001.parquet` (1 MB, 1,750 rows) | verified | 2026-12-28 | apache-2.0 | Not gated. Columns: inputs, targets, language, language_code, annotation_type, user_id. `language == "Sinhala"`: 14,524 train rows (10,156 original annotations, 4,368 re-annotations, 69 annotators), none in test. `language == "English"`: 3,944 train, 250 test. Human-written; some answers are factually wrong. Used for Phase 5 SFT (DECISIONS #71). |
| Aya collection | `CohereLabs/aya_collection_language_split`, `sinhala/` (train ~1.37 GB, validation 113 MB, test 126 MB) | verified (exists) | 2026-12-28 | apache-2.0 | Machine-translated English datasets (sources marked "(T)": SODA-inst, Xlel_wd, HotpotQA, CNN-DailyMail, PAWS, NQ-Open, ...). Not used (DECISIONS #71; BACKLOG). |

## Benchmarks (test only; also used for decontamination)

| Name | Hub id / files | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| Belebele | `facebook/belebele`: `data/sin_Sinh.jsonl` (900 rows), `data/sin_Latn.jsonl` (900), `data/eng_Latn.jsonl` (900, Phase 6 control) | verified | 2026-12-29 | cc-by-sa-4.0 | Fields: link, question_number, flores_passage, question, mc_answer1-4, correct_answer_num, dialect, ds. **`sin_Latn` is a Romanized Sinhala version**: usable as a Romanized reading-comprehension test in Phase 6. |
| FLORES+ | `openlanguagedata/flores_plus`: `dev/sin_Sinh.jsonl` (997), `devtest/sin_Sinh.jsonl` (1,012) (+ `eng_Latn`, same ids) | gated, access granted | 2026-12-29 | cc-by-sa-4.0 | Gated (auto-approve). The older `facebook/flores` repo is also gated; we use FLORES+. Fields: id, iso_639_3, iso_15924, glottocode, text, url, domain, topic, has_image, has_hyperlink, split, last_updated, variant. Phase 6 revision `678db6d4`. |
| SinhalaMMLU | `naist-nlp/SinhalaMMLU`: 14 files `TEST/easy/*.json` | gated, access granted | 2026-12-29 | **CC BY-NC-ND 4.0** (README, "for research purposes only"; none in the card metadata) | Only the "easy" level is public (the README says to contact the authors for the rest). Each file is a list of {q_no, subject, category, question, choices (4), answer (1-4), metadata}; 1,737 questions, of which 3 in `Geography_social_science_easy_fewshot.json` are few-shot examples, so 1,734 are scored. Answers: 1: 444, 2: 465, 3: 476, 4: 352. Phase 6 revision `f59f5551`; results store item ids and scores, never question text (no redistribution). |

## Models (Phase 2)

All listed in `configs/models.json`. Checked on 2026-12-20 with `HfApi().model_info(...)`.

| Name | Hub id | Status | Licence | Role / notes |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` | verified | apache-2.0 | candidate base |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | verified | apache-2.0 | candidate base |
| Qwen3-0.6B-Base | `Qwen/Qwen3-0.6B-Base` | verified | apache-2.0 | candidate base (newer than the brief's list) |
| Qwen3-1.7B-Base | `Qwen/Qwen3-1.7B-Base` | verified | apache-2.0 | candidate base (newer than the brief's list) |
| Gemma 3 270M | `google/gemma-3-270m` | gated (manual) | gemma | candidate base; licence must be accepted |
| Gemma 3 1B | `google/gemma-3-1b-pt` | gated (manual), access granted 2026-12 | gemma | **chosen base model** (DECISIONS #42); derived weights fall under the Gemma Terms of Use |
| Llama-3-8B | `unsloth/llama-3-8b` | verified | llama3 | reference only. **Byte-identical** to the gated `meta-llama/Meta-Llama-3-8B`: same LFS SHA-256 for all 4 safetensors files (16.06 GB), so no Meta approval is needed. |
| SinLlama | adapter `polyglots/SinLlama_v01` + tokenizer `polyglots/Extended-Sinhala-LLaMA` on Llama-3-8B | verified | llama3 (per model card) | baseline, eval only. Adapter: LoRA r=64, alpha=128, all linear layers, plus full `embed_tokens` and `lm_head` (`modules_to_save`). The model card resizes the vocabulary to 139,336. Pretraining data per card: `polyglots/MADLAD_CulturaX_cleaned` (MADLAD-400 + CulturaX). `polyglots/SinLlama_v02` does not exist. |
| English Wikipedia | `wikimedia/wikipedia` `20231101.en/train-00000-of-00041.parquet` | verified | cc-by-sa-3.0, gfdl | English eval set (first 3,000 articles of this file) |

**Caveat for comparisons:** SinLlama was pretrained on MADLAD-400 + CulturaX web text. Our eval
paragraphs come from FineWeb-2 web text and Wikipedia; the same pages may be in SinLlama's (and
other models') training data, which would favour those models. The training data of Qwen and Gemma
is not public. This is reported as a limitation, not corrected for.

## Real Romanized test set (Phase 6)

| Name | Hub id / files | Status | Checked on | Licence | Notes |
| --- | --- | --- | --- | --- | --- |
| SwaBhasha transliteration test set | `deshanksuman/SwaBhasha_Transliteration_Sinhala`: `test.csv` (revision `90a1760d`) | verified | 2026-12-29 | apache-2.0 (card metadata) | 12,123 rows: `RomanizedSinhala` (as typed by people) and `Sinhala` (the same text in Sinhala script); the header starts with a BOM and has an empty third column. A mix of Wikipedia-style sentences and social-media comments (the card has no description). In the first Kaggle build, 1,174 of 1,500 candidates shared a 50-character window with our corpus train split; overlapping texts are removed (`sfm.eval.realrom`, DECISIONS #86). From the Swa-Bhasha work (Sumanathilaka et al., ICARC 2023). **Test only, never training.** |

The hand-collected file `data/romanized_real_test.txt` planned in Phase 2 was never collected; this
dataset replaces it.

## How these were checked

```python
from huggingface_hub import HfApi

api = HfApi()
api.dataset_info("HuggingFaceFW/fineweb-2", files_metadata=True)  # gated flag, licence, file sizes
api.list_repo_files("naist-nlp/SinhalaMMLU", repo_type="dataset")  # file listing
api.dataset_info("deshanksuman/SwaBhasha_Transliteration_Sinhala").card_data  # licence: apache-2.0
```
Columns were read from the parquet schema of downloaded files (`pyarrow.parquet.ParquetFile(path).schema_arrow`).
