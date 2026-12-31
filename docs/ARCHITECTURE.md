# Architecture

How every component works and why, written so it can be explained in an interview.
Sections are filled in as each phase lands.

## Overview

```
raw sources ──► sfm.data_build (clean, dedup, decontaminate, split) ──► HF dataset (private)
                                   │
                    ┌──────────────┼──────────────────────┐
                    ▼              ▼                      ▼
          sfm.tokenizer (SP BPE/Unigram)   sfm.romanize (Sinhala→Latin, noisy)
                    │              │                      │
                    ▼              ▼                      ▼
          sfm.gpt (from scratch)   sfm.finetune.cpt (base model + LoRA) ──► sfm.finetune.sft ──► merge ──► GGUF
                    │                                      │
                    └──────────────► sfm.eval (BPB, benchmarks) ◄─┘ ──► research/results ──► app/
```

## Phase 0: foundations

### `sfm.sinhala`: Unicode constants
Sinhala occupies U+0D80–U+0DFF. A written syllable is a **consonant** (ක), optionally followed
by a **dependent vowel sign** (කා, කි) or the **virama / al-lakuna** U+0DCA (ක්), which kills
the inherent vowel. Conjuncts are formed with **virama + ZWJ (U+200D)**: for example
yansaya ද්‍ය = ද + ් + ZWJ + ය, and rakaransaya ශ්‍ර = ශ + ් + ZWJ + ර. So ZWJ *after a
virama* carries meaning and must be kept; ZWJ/ZWNJ anywhere else is noise.

Four vowel signs have canonical decompositions (ෙ + ා → ො, etc.). Text from the web contains
both forms, so the pipeline normalises to **NFC** first; otherwise the same word would get
different byte sequences, different tokens and duplicate-detection misses.

`sinhala_letter_ratio` counts Sinhala letters (including combining signs, which Python's
`str.isalpha` does not count) against letters in other scripts, ignoring digits and punctuation.
A threshold of 0.5 keeps code-switched Sinhala/English text while dropping mostly-English pages.

### `sfm.fixtures`: synthetic test corpus
Real corpora are too big and too slow for unit tests. The fixture generates labelled documents
(`clean_si`, `mixed`, `romanized`, `html`, `boilerplate`, `dup_exact`, `dup_near`, `non_nfc`,
`stray_zw`, `repeated_lines`, ...) from the Sinhala syllable inventory, deterministically from a
seed. Because each document carries the label of the defect it contains, tests can assert that
each cleaning rule removes exactly the documents it should.

### `sfm.env`: runtime helpers
- `get_secret`: environment variable, then Kaggle secrets, then Colab secrets. One code path
  for all runtimes.
- `Deadline` / `Every`: Kaggle kills sessions at 12 h and quota is weekly. Training loops ask
  `deadline.should_stop()` and checkpoint on `Every(30)`, then push to the Hub, so any session
  can die without losing more than ~30 minutes.
  CPT checkpoint and final-adapter pushes use `push_folder(..., squash=True)`: after the upload
  the repo's history is squashed into one commit, so replaced checkpoints stop counting against
  the account's private Hub storage (DECISIONS #68).
- `set_seed`, `device_report`: reproducibility and logging.

### Notebooks
Authored as percent-format Python in `notebooks/src/`, built to `.ipynb` by
`scripts/build_notebooks.py`. Every notebook starts with a CONFIG cell, clones the repo,
installs the package, reads secrets and resumes from the Hub, so the notebook holds no logic
of its own: everything testable lives in `sfm/`.

## Phase 1: corpus pipeline (`sfm.data_build`)

```
sources ─► stage A (parallel) ─► stage_a.jsonl ─► boilerplate set ─► stage B (features parallel,
           strip markup            + line counts      lines in ≥30 docs    decisions sequential)
           NFC, joiners                                                    ─► parquet shards + stats + charts ─► Hub
```

**Why two stages.** Boilerplate ("Share on Facebook", "© 2024 All rights reserved") can only be
recognised by looking across the whole corpus: a line is boilerplate if it appears in many
different documents. Stage A cleans each document and counts its short lines (≤200 chars,
each line once per document, exact-duplicate documents skipped so a syndicated article does
not make its own sentences look like boilerplate). Stage B then removes those lines and makes
every keep/drop decision.

**Why decisions are sequential.** Deduplication is order-dependent ("keep the first copy"),
so worker processes compute the expensive, order-free features (cleaned text, MinHash
signature, benchmark n-gram matches) and the main process applies the rules in a fixed order.
The output is identical with 0 or N workers (there is a test for this). `Pool.imap` is fed in
bounded windows because it otherwise reads its whole input into memory.

### `sfm.text`: cleaning and filters
- `strip_markup`: removes `<script>/<style>`, comments and tags (block tags become newlines),
  decodes HTML entities, deletes URLs and e-mail addresses.
- `normalize`: NFC (so ෙ + ා and ො become one code point), deletes invisible and control
  characters (soft hyphen, BOM, zero-width space, bidi marks), then `fix_joiners` keeps a
  ZWJ only in `virama + ZWJ + consonant` (yansaya, rakaransaya, repaya) or
  `consonant + ZWJ + virama` (touching letters) and drops every other ZWJ/ZWNJ.
- `quality_reason` returns the first failed rule, in this order: too_short (<200 chars),
  too_long, too_few_words (<20), broken_chars (U+FFFD), low_sinhala_ratio (<0.5 of letters
  Sinhala, so code-switched text survives), symbol_ratio (>0.10), digit_ratio (>0.20),
  repeated_lines (>30% of lines repeat), blocklist (>2 whole-word hits).
- Blocklist words match whole words only, and the filter is skipped for Wikipedia
  (`skip_filters` in `configs/sources.json`). Before this, Wikipedia lost articles for Roman
  numerals ("chapter xxxvii"), the film *Casino Royale* and the encyclopedia article on pornography.

### `sfm.dedup`: exact and near-duplicate removal
- **Exact:** BLAKE2b-128 of lower-cased, whitespace-collapsed text; first copy wins.
- **Near (MinHash + LSH):** each document becomes the set of its character 5-grams. For
  128 hash functions h_i, the signature is min over the set of h_i(x). The probability that
  two documents share a signature slot equals their Jaccard similarity, so the share of equal
  slots estimates Jaccard (standard error ≤ 0.045 with 128 slots).
- Comparing every pair is O(N²). LSH splits the signature into 16 bands of 8 rows; two
  documents are compared only if some band is identical. P(candidate) = 1 − (1 − s⁸)¹⁶:
  0.03 at s = 0.5, 0.92 at s = 0.8, 0.99 at s = 0.85. Candidates are confirmed with
  estimated Jaccard ≥ 0.8.
- Implemented directly in numpy rather than with `datasketch`: n-gram hashes are computed
  with a vectorised polynomial rolling hash + splitmix64 mixing, permutations are
  multiply-shift hashes. No per-shingle Python calls and no Python `hash()` (which is salted per
  process), so results are identical across workers and reruns. About 10 ms per 5,000-char document.

### `sfm.decontam`: benchmark overlap
Every 50-character window of Belebele (`sin_Sinh`, `sin_Latn`), FLORES+ (`sin_Sinh` dev +
devtest) and SinhalaMMLU test text is hashed into one sorted array. A document is dropped if
any of its own 50-character windows is in the array (binary search with `np.searchsorted`;
`np.isin` re-sorts the table on every call and was ~1,600× slower). Benchmark files are read
schema-agnostically: every string ≥ 50 chars in a JSON record is used, so we never depend on
guessed column names.

### Splits
`split_of(id)` = BLAKE2b(id) mod 100: 0 → test, 1 → validation, else train (98/1/1).
It depends only on the document id, so it is stable across reruns, worker counts and added
sources. Deduplication runs on the whole corpus before splitting, so a near-copy of a test
document cannot sit in train.

### Outputs
`data/{train,validation,test}/*.parquet` (id, source, domain, url, script, sinhala_ratio,
n_chars, n_bytes, text), `stats.json` (funnel, removals per rule with bytes, per source,
split, script and domain, top hosts, length histogram), `samples.jsonl` (reservoir sample of 50
kept docs), `removed_examples.jsonl` (first examples per rule), four charts, and a dataset card.

## Phase 2: tokenizers, romanizer, baselines

### `sfm.romanize`: Sinhala → Singlish
Each Sinhala word is parsed into syllable **units**: a consonant (or none, for an independent
vowel) plus a vowel. A consonant on its own carries the inherent "a" (ක → "ka"), a vowel sign
replaces it (කා → "kaa"), and the virama removes it (ක් → "k"). ZWJ is ignored, so ශ්‍රී and ශ්රී
both give "shrii". Anusvara adds "n", visarga "h".

- **Deterministic mode:** one careful spelling per character: long vowels doubled, dental ත "th"
  vs retroflex ට "t", ව "w".
- **Noisy mode:** each rule fires with its own probability (`NoiseConfig`): shorten long vowels,
  "ae" → "a", drop aspiration (dh → d), swap t/th, w → v, collapse geminates (අම්මා "ammaa" →
  "amaa"), drop a word-final "a", anusvara as "ng", capitalise sentence starts.
- **Mixed mode:** additionally leaves about 35% of words in Sinhala script.

Rules act on units, not on the output string, so "shorten a long vowel" can never touch a
consonant. Every consonant × vowel-sign combination has a unit test. Seeds are per document,
and eval seeds come from the namespace `eval:<id>`, which training never uses.

### `sfm.tokenizer`: SentencePiece
- **BPE** starts from characters and repeatedly merges the most frequent adjacent pair.
- **Unigram** starts from a large candidate vocabulary and prunes the pieces whose removal
  hurts corpus likelihood least; it then picks the most probable segmentation per word.
- **Settings:** byte fallback (unseen characters become UTF-8 byte pieces, so there is never an
  `<unk>` and decoding is lossless), identity normalisation (the corpus is already NFC;
  SentencePiece's default NFKC would rewrite text), digits split, extra spaces kept.
- `Tok` / `SPTok` / `HFTok` give one interface (encode, decode, pieces) for our models and every
  base model's tokenizer.

### `sfm.eval.sets`: frozen eval sets
Paragraphs from the corpus **test split** (never trained on). romanized_synth and mixed_synth are
the *same* paragraphs transliterated, so differences between sets are caused by script alone.
Each file's SHA-256 is stored in `manifest.json` and checked on every load.

### `sfm.eval.tokenizer_eval`: efficiency
Tokens per word (fertility), characters and bytes per token, byte-fallback share, vocabulary
utilisation, round-trip exactness and encode speed. Fertility is a cost: a model sees a fixed
number of tokens per step and per context, so a tokenizer that needs 3× more tokens per word
gives 3× less Sinhala per step and per context window.

### `sfm.eval.bpb`: bits per byte
`BPB = Σ NLL (nats) / (ln 2 × UTF-8 bytes)`. Dividing by bytes instead of tokens makes models
with different tokenizers comparable on identical text.
- **Prefix:** each text gets a BOS (or EOS) prefix, so its first token is also predicted.
- **Sliding windows:** long texts use windows of `max_len` that advance by `stride`; each
  window scores only tokens not yet scored, so every token is scored once with at least
  `max_len − stride` tokens of context.
- **Batching:** windows are sorted by length and batched under a token budget, because full
  logits for a 260K vocabulary are large. Log-probabilities are computed in float32.

### `sfm.eval.select_base`: the decision rule
Written before any results: the smallest candidate within 3% of the best mean BPB over the
Sinhala-relevant sets. Fixing the rule first prevents choosing the metric after seeing the numbers.

## Phase 3: SinhalaGPT (from scratch)

### `sfm.gpt.model`
A decoder-only Transformer. Tokens → embedding → N blocks → RMSNorm → output layer that shares
the embedding matrix. Each block is `x + Attention(RMSNorm(x))`, then `x + SwiGLU(RMSNorm(x))`.
- **Pre-norm:** normalising *before* each sub-layer keeps a clean residual path, so deep stacks
  train stably without warm-up tricks.
- **RMSNorm:** divides by the root-mean-square of the vector; no mean, no bias. Computed in fp32.
- **Causal self-attention:** queries, keys and values per head;
  `softmax(QKᵀ/√d + mask)·V`, where the mask stops a token from seeing later tokens.
  `manual_attention` writes this out; PyTorch's fused `scaled_dot_product_attention` is used for
  speed, and a test checks both give the same output.
- **RoPE:** rotates each pair of query/key dimensions by an angle proportional to the position.
  The dot product of two rotated vectors depends only on their *distance*, so the model learns
  relative positions. Tested: score(5,2) = score(40,37).
- **SwiGLU:** `W2(silu(W1 x) ⊙ W3 x)`: a gated MLP, hidden size 8/3·d so it has the same
  parameter count as a 4·d GELU MLP.
- **Init:** N(0, 0.02); output projections of each residual branch scaled by 1/√(2·layers) so the
  residual stream does not grow with depth. At init the loss is ≈ ln(vocab) (tested).

### `sfm.gpt.data`
The corpus is tokenized once into a flat `uint16` file (vocab < 65,536), EOS after every
document. Training samples random 513-token windows; validation uses fixed non-overlapping windows.

### `sfm.gpt.train`
Gradient accumulation, AdamW, warmup + cosine LR, gradient clipping, fp16 with a **GradScaler**
(multiplies the loss so small fp16 gradients don't underflow to zero, and skips a step when they
overflow). Checkpoints are written atomically (temp file + rename) and pushed to the Hub every
30 min and before the deadline; restarting the same command resumes. Validation bits per byte =
val loss / (ln 2 × bytes per token of the validation split).

### `sfm.gpt.generate`
Temperature scales the logits; top-k keeps the k most likely tokens; top-p (nucleus) keeps the
smallest set whose probability reaches p. Temperature 0 is greedy.

## Phase 4: continued pretraining (`sfm.finetune`)

Continued pretraining (CPT) keeps training an existing model on new text with the same
next-token objective. It is cheaper than training from scratch because the model already knows
language in general; the risk is **forgetting** what it knew (here: English), which is why the mix
keeps some English.

### `sfm.finetune.cpt_data`: the training mix
- **Streams by token share:** 75% Sinhala script, 7.5% synthetic Singlish, 7.5% synthetic mixed
  script, 10% English (FineWeb-Edu). Shares are counted in the *base model's* tokens.
- **Synthetic Romanized text** is made from other Sinhala documents with the romanizer, seeded by
  `train:<doc id>`; eval sets use `eval:<id>` and in-training validation uses `val:<id>`, so no
  training text equals an evaluation text.
- **Even sampling:** a document is kept if a hash of its id falls below `keep_prob`, so the subset
  comes from the whole corpus, not just the first files; each document feeds one stream only.
- **Decontamination:** every document is checked against the eval-set texts with 50-character
  n-grams (`sfm.decontam`). This matters most for English: the English eval set is Wikipedia, which
  web crawls copy.
- **Packing:** `[BOS] doc [EOS]` sequences are concatenated and cut into 1,024-token blocks, so no
  compute is spent on padding.

### `sfm.finetune.cpt`: training
- **LoRA:** the base weights are frozen; each linear layer gets a trainable low-rank update
  `W + (α/r)·B·A` (r = 64). About 5% of the parameters train, and the optimizer state is small.
- **Precision on a T4:** the frozen weights stay fp32; matrix products run in fp16 under autocast
  with a **GradScaler**. The residual stream and norms stay fp32: Gemma 3 was trained in bf16 and
  its activations can exceed fp16's maximum (65,504) if everything is fp16.
- **Stability check:** before training, compare fp16 and fp32 losses on the same batches, record
  the largest activation of every linear layer, and run 80 optimizer steps. Pass rules and the
  fallback order (blocks in fp32, then Qwen3-1.7B) were written down before any run (DECISIONS #52).
- **Trainer + callbacks:** the Hugging Face Trainer handles batching, accumulation, the scheduler
  and exact resume; our callback saves every 30 minutes and before the deadline, pushes the
  checkpoint to the Hub, and scores validation BPB per script every 200 steps.
- **Gradient checkpointing:** keeps only some activations and recomputes the rest during the
  backward pass: about 30% more compute for much less memory.
- **One GPU:** with two GPUs visible the Trainer silently switches to `nn.DataParallel`, which
  copies the model to the second GPU every micro-batch and doubles the blocks per step. So
  `sfm.env.use_one_gpu()` hides the second T4 before CUDA starts, the trainer refuses to run if
  more than one GPU is visible, and a checkpoint made with another batch size is not resumed
  (DECISIONS #61).

### `sfm.finetune.tokext`: tokenizer extension (ablation)
Adds up to 8,000 Sinhala pieces from our SentencePiece model to Gemma's tokenizer. A new token's
embedding starts as the mean of the embeddings of the old tokens it replaces; only the new rows
train (PEFT `trainable_token_indices`), and because Gemma ties its input and output embeddings
the same rows serve as output weights.

### `sfm.finetune.cpt_report` and `sfm.eval.stats`
Test-set BPB of a run against the base model on the same texts, with a **paired bootstrap** 95% CI:
texts are resampled with replacement, both models are scored on the same resample, and the
2.5th/97.5th percentiles of the difference give the interval.

### `sfm.finetune.cpt_run`
The whole notebook step in one function, kept in the repo so fixes reach Kaggle without
re-importing the notebook. Every step checks whether its output already exists first.
`build_mixes` is the CPU part (notebook 04a): it builds every run's mix and caches it on the Hub,
so GPU sessions only train.
A run may set `seed` (LoRA initialisation and data order; default 1234). The mix does not depend
on it, so `abl-base-s2` trains on exactly the blocks of `abl-base` and their gap measures training
noise, which the paired CIs do not cover (DECISIONS.md #64).

**Two runs at once** (`run_parallel`, DECISIONS.md #65). Kaggle gives two T4s, and one CPT run
uses one (the Trainer must not see both, #61). `run_parallel([a, b], ...)` starts two child
processes, `python -m sfm.finetune.cpt_run --run a ...` with `CUDA_VISIBLE_DEVICES=0` and the
same for `b` with `1`. Each child is the ordinary single-GPU `run`, so the training code is the
same as for one run alone. What had to change:
- **Shared downloads happen once, first.** The parent pulls the corpus, results and eval sets and the
  base model before the children start, so two processes never write the same files at once.
- **Separate working folders** (`<work>/parallel/<run>/`), and pairs that would share a mix folder
  (same shares and tokenizer, e.g. abl-base and abl-base-s2) are refused.
- **Each run pushes only its own results** (`phase4/<run>/**` and the stability decision). Before,
  a run pushed all of `phase4/`, including copies of other runs' files pulled at its start, which
  could overwrite newer files pushed meanwhile by the other process.
- The parent never starts CUDA (it counts GPUs with `nvidia-smi -L`), prints each child's output
  with a `[run]` prefix, saves it to `output.log`, and installs the scoring packages before the
  children start so two `pip install`s never race.


### Phase 4 summary (`sfm.eval.phase4_report`)

Builds `research/results/phase4/summary/` (`summary.json`, `tables.md`, `ablations.png`) from the
committed result files only: each run's `comparison.json`, `train_result.json` and
`mix_meta.json`, the per-model BPB files, and the contamination audit's clean-subset pairs.
- `counts(row, seed_abs)` is the effect rule of DECISIONS #64b: the CI excludes zero and |Δ| is
  larger than the seed gap (abl-base-s2 against abl-base) on that set. On the clean subset the
  seed gap is re-measured on the same paragraphs.
- Tokens per byte for abl-tokext come from the token and byte counts the BPB files already store.
- The chart is small multiples (rows: the Romanized and English share sweeps; columns: the claim
  sets), one series per panel, with the seed gap drawn as a grey band and each panel on its own
  y scale. `research/phase4.md` is the written report; it quotes only these tables.

## Phase 5: instruction tuning, merge, GGUF (`sfm.finetune.sft*`, `sfm.export.gguf`)

Instruction tuning (SFT) teaches a pretrained model to answer a prompt instead of continuing the
text. It changes behaviour more than knowledge, so Phase 5 asks two questions: does the Sinhala
continued pretraining still help once both models are tuned (sft-main vs sft-gemma), and does
tuning cost the language modelling Phase 4 bought (test-set BPB before and after)?

### `sfm.finetune.sft_data`: the instruction data
- **Rows:** Aya's Sinhala and English (prompt, answer) pairs, written by people (DECISIONS #71).
- **Clean, split, decontaminate:** drop empty rows and duplicate pairs, keep at most 3 answers per
  identical prompt; hold out 500 Sinhala rows chosen by a hash of the *prompt*, so the answers to
  one prompt never straddle train and test; Aya's English test split is the English held-out set
  (training rows sharing one of its prompts are dropped); drop any row sharing a 50-character window
  with a benchmark or an eval set.
- **Script variants:** a hash of each Sinhala row decides whether it also gets a romanized copy
  (15%) or a mixed-script copy (10%), so the tuned model sees Singlish prompts too. Every choice is
  a hash, not a random draw, so a rebuild gives identical files.
- **Format and labels:** `encode_example` builds `<bos><start_of_turn>user\n…<end_of_turn>\n<start_of_turn>model\n…<end_of_turn>\n`
  from token ids, with labels −100 everywhere but the answer and its `<end_of_turn>`: the loss
  teaches answering and stopping, not predicting the user's prompt.
- **Packing:** examples are concatenated into fixed 1,024-token blocks (`blocks.npy` + `labels.npy`),
  padding the tail; `cpt.BlockDataset` reads the labels when the file is there, so training is the
  Phase 4 loop with no changes.

### `sfm.finetune.sft`: training settings, merging, scoring
- `sft_config` turns the "train" block of `configs/sft_runs.json` into a `CPTConfig` (LoRA r=16,
  2 passes over the blocks, no in-training validation).
- `merge_adapter` folds a LoRA adapter into its base model on the CPU in float32
  (`merge_and_unload`), optionally adding the chat template; `merge_check` compares logits of the
  merged model with base + adapter.
- `answer_bpb` scores each held-out answer given its prompt, in length-sorted batches capped by
  logit memory, and keeps per-answer NLL and bytes for paired bootstrap CIs.
- `generate` gives greedy answers in the chat format, one prompt per call with no padding (padded
  rows came out garbled on the Kaggle GPU, DECISIONS #76), stopping at `<end_of_turn>`.

### `sfm.finetune.sft_run`: orchestration (notebooks 05a, 05)
- `prepare` (CPU, notebook 05a): build or download the data (cached in `sfm-cpt-data/sft/<id>`,
  the id a hash of the data settings, the Aya revision and the tokenizer) and build once the merged
  CPT model `sfm-gemma3-1b-si`.
- `run(name)`: train (resumable, pushed to `sfm-sft-<run>`), then answer BPB and samples for the
  start model and the tuned one, test-set BPB against the start model (`cpt_report`), and for
  sft-main the merged chat model `sfm-gemma3-1b-si-it`. `run_parallel` starts the two runs on the
  two T4s as in Phase 4. A rerun skips finished runs; a run that was trained and scored but whose
  `samples.json` has older generation settings only regenerates the samples.
- `report` pulls both runs' results and builds the comparison with `sft_report`.

### `sfm.finetune.sft_report`: the comparison
Four models on four held-out sets; paired comparisons for CPT after SFT (sft-main vs sft-gemma),
SFT on each start model, and CPT before SFT; the test-set rows; a small-multiples bar chart
(one held-out set per panel); `samples.md` with every model's answer to each fixed prompt.

### `sfm.export.gguf`: llama.cpp export (notebook 05b, CPU)
GGUF is llama.cpp's single-file model format; Q4_K_M (4-bit weights in blocks with per-block scales)
runs a 1B model on a laptop CPU. The module clones llama.cpp at a pinned commit, checks that its
converter registers `Gemma3ForCausalLM`, converts the float32 chat model to f16 and q8_0
(`convert_hf_to_gguf.py`), builds `llama-quantize`, `llama-tokenize` and `llama-completion` with
cmake, and quantizes f16 to Q4_K_M. Checks per file: token ids equal the Hugging Face tokenizer's on
plain texts; the metadata has the special tokens at the right ids, adds `<bos>`, has the chat
template and the model's vocabulary size; greedy answers to three prompts. Files are pushed only if
every check passes. All commands go through a `runner` argument so the tests run without llama.cpp.

## Phase 6: evaluation harness (`sfm.eval.run`, `mc`, `realrom`, `translate`)

Why: Phases 2-5 measured bits per byte, which says how well a model predicts text, not whether it
can use it. Phase 6 adds task scores, each with a bootstrap 95% CI, under rules written before any
run (`research/phase6_preregistration.md`).

- **Multiple choice (`sfm.eval.mc`).** Belebele (Sinhala script, Romanized, English) and SinhalaMMLU,
  zero-shot. Each option is scored as the text that follows the prompt (`" " + option`): its total
  log-probability, tokens and bytes are stored per question, so every metric is computed later on
  the CPU. The prediction is the option with the highest log-probability per byte (longer options
  are not penalised for length). Lettered options ("Answer: B") were rejected: 1B base models answer
  those at chance whatever they know. **Shared-context scoring:** the prompt (a Belebele passage,
  ~260 tokens) is run once, its KV cache is repeated for the four options, and only the options are
  run, ~3x fewer tokens than four full sequences. Each run first scores a few questions both ways
  and uses the full path if they differ (a cache API change in transformers would show up here);
  SinhalaGPT has no KV cache and always uses the full path. Tested equal on a tiny Gemma 3 (with
  the context longer than its sliding window, and under a LoRA wrapper), and checked once on the
  laptop with Gemma-3-270M on 40 real Belebele questions (relative difference about 2e-6).
- **Real Romanized text (`sfm.eval.realrom`).** SwaBhasha texts typed in Romanized Sinhala by people
  (Wikipedia-style sentences and social-media comments), each with its Sinhala-script version.
  Filters keep Latin-only texts with a real Sinhala version; candidates are ordered by a hash of
  their row id; every candidate's Sinhala side is scanned and any that shares a 50-character
  window with the corpus train split is dropped (the Phase 4 audit scanner), and the first 1,000
  left (or every clean one down to 300, DECISIONS #86) form two sets with the same ids: as typed, and in Sinhala script. Scored with the Phase 2
  BPB code, so the numbers are comparable with earlier phases. A diagnostic, never tuned on: chrF
  of our romanizer's output against the typed texts.
- **Translation (`sfm.eval.translate`).** FLORES+ both ways, 5-shot with fixed dev examples, greedy,
  one prompt per call (never padded, DECISIONS #76), cut at the first newline; chrF++ with a
  bootstrap over sentences, recomputing corpus chrF++ from per-sentence statistics on each resample.
- **Runner (`sfm.eval.run`).** Models and suites in `configs/eval_models.json`. One result file per
  model x test, written atomically and pushed to `<user>/sfm-results/phase6/` at once; a rerun pulls
  them and skips finished ones, and a model with nothing left is not even loaded. With two GPUs the
  models are split round-robin into two child processes (one per GPU, `CUDA_VISIBLE_DEVICES`), as in
  Phases 4-5. `report` reads whatever exists and writes tables, paired comparisons and the accuracy
  chart (chance and most-common-answer lines) to `phase6/summary/`. For real Romanized text it also
  gives the script gap: total bits for the texts as typed in Roman letters over total bits for the
  same texts in Sinhala script, paired over texts (`stats.total_nll_ratio`, DECISIONS #89).

## Audit: test-set contamination (`sfm.eval.contamination`)

Why: SinhalaGPT trained on the whole train split with no eval-text filter, and the CPT mixes checked
the Romanized streams only after transliteration (DECISIONS.md #64d). The test paragraphs come from
test-split *documents*; documents are near-deduplicated before splitting, but a train page can still
quote or syndicate a paragraph. The audit measures this on CPU, with no GPU and no new scoring.

- **Window index.** Every 50-character window of every `sinhala` test paragraph is hashed with the
  same normalisation as `sfm.decontam`, into one sorted array. A (window, paragraph) list says which
  paragraphs own each window (a window can occur in two paragraphs).
- **Scan.** Each train document's windows are looked up with `np.searchsorted` in worker processes;
  only documents with a hit come back. Per paragraph: how many of its windows occur in train text,
  in how many documents, and a few example document ids. A paragraph is *contaminated* if any window
  occurs; the rest form the *clean subset*. `romanized_synth` and `mixed_synth` are the same
  paragraphs (same ids, checked), so they share it.
- **Clean-subset BPB.** BPB results store per-text NLL and bytes in eval-set order, so each model's
  BPB is recomputed on the clean and contaminated texts, and the main model gaps get paired bootstrap
  CIs on all texts and on the clean subset. Models scored on the first 500 texts use the first 500
  entries of the mask.
- **Romanized-stream leak.** `stream_leak` rebuilds a run's mix with the real tokenizer and the same
  code, wrapping the transliteration functions so each Romanized/mixed source document is checked in
  Sinhala script. A source counts as leaked if it overlaps a test paragraph and its transliteration
  still passes the mix's eval-text check (some copies are caught there because parts of a
  romanization can match the eval set's romanization exactly). The English stream is left out: it is
  filled after the Sinhala streams and cannot change them. The rebuilt stream counts must equal the
  Hub mix's `meta.json`, which proves the rebuild took the same documents.
