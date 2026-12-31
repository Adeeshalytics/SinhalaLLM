# Decisions

Each entry: date, decision, reason. Newest at the bottom.

## 2026-12-20 · Phase 0

1. **Continued pretraining is core; instruction tuning second.** Instruction tuning teaches
   answer format, not the language.
2. **Base model chosen by measurement (Phase 2), not by name.** Tokens per Sinhala word and
   bits-per-byte on held-out text in each script decide.
3. **All cross-model comparisons use bits-per-byte (BPB).** Perplexity is per token and is not
   comparable across tokenizers.
4. **SinLlama is a baseline, evaluation only (4-bit).** It is the obvious prior work; it was not
   evaluated on Romanized text, which is this project's gap.
5. **Romanized Sinhala is a first-class test category and data experiment.** Synthetic Singlish
   comes from our own transliterator; real Romanized text is test-only.
6. **Two custom tokenizers: SentencePiece BPE and Unigram, 16K** (8K/32K as an ablation).
   Byte-level BPE adds little because each Sinhala character is already 3 UTF-8 bytes.
7. **Gradio only for the demo, framed as a language and tokenizer explorer**, not a tutor:
   a 0.5B–1B model gives confident wrong answers to facts and maths.
8. **Notebooks authored as Python (`notebooks/src/*.py`) and built to `.ipynb`.** Plain-text
   sources diff and lint cleanly; a CI check fails if a built notebook is stale.
9. **Python 3.11 is the target (CI, Kaggle-compatible); local dev uses 3.12** because 3.11 is
   not installed on the dev laptop. Code avoids 3.12-only features.
10. **CI installs only light dev dependencies in Phase 0.** CPU torch is added to CI when the
    first torch-dependent tests land (Phase 2/3), to keep early CI fast.
11. **GitHub repo: `Adeeshalytics/SinhalaLLM` (public); Hugging Face namespace: `pavithadeesha`.**
    The Python package is `sfm` regardless of the repo name.
12. **Commits are authored by the owner only, with no AI co-author trailer.**

## 2026-12-20 · Phase 1

13. **Read Hub parquet files directly (huggingface_hub + pyarrow), not `datasets` streaming.**
    FineWeb-2 Sinhala is one 2 GB file; direct reads are faster, need only the needed columns,
    and avoid streaming edge cases.
14. **Own numpy MinHash/LSH instead of `datasketch`.** Deterministic across processes (no salted
    `hash()`), vectorised, ~10 ms per 5,000-char document; `datasketch` removed from requirements.
15. **No language-ID model; Sinhala-letter ratio ≥ 0.5 instead** (as specified in the brief).
    It is transparent, needs no download and keeps code-switched paragraphs. Paragraph-level
    fastText LID from the original plan is dropped.
16. **Boilerplate line counts ignore exact-duplicate documents and lines over 200 chars**, so a
    syndicated article repeated on many sites does not get its own sentences stripped.
17. **Blocklist: whole words only, not applied to Wikipedia.** A trial on real data
    (all of Wikipedia + FineWeb-2's 11,428-doc test file) showed the substring version removing
    encyclopedic articles (Roman numerals, film titles, the article on pornography) while the real
    hits (casino and adult spam) were all in web text.
18. **We do not insert missing ZWJs.** Web text often writes ක්රීඩා (no ZWJ) where Wikipedia
    writes ක්‍රීඩා. Adding joiners means guessing intent; both spellings stay, and tokenizers will
    see both. A normalisation ablation is in the backlog.
19. **Decontamination uses exact 50-character windows and drops a document on any match**;
    match counts are kept per rule in stats.json so the rate can be reviewed.
20. **FineWeb-2's own train and test files both go into our pool**; our splits come only from
    `split_of(id)`.

## 2026-12-20 · Kaggle environment check

21. **Kaggle environment (as measured):** Python 3.13.16, torch 2.11.0+cu130, 2× Tesla T4
    (15.6 GB each), 31 GB RAM, 20 GB `/kaggle/working`. CI now tests Python 3.11 and 3.13
    (amends decision 9).
22. **Mixed-precision dtype comes from compute capability, not `torch.cuda.is_bf16_supported()`.**
    On the T4 that flag returned True (bf16 is emulated, not native). `sfm.env.amp_dtype()` returns
    fp16 below capability 8.0, so training uses fp16 + GradScaler on T4/P100.
23. **Two T4s are available** in the "GPU T4 x2" setting. Phases 3–4 start single-GPU; using both
    (DDP) is a later optimisation, logged in the backlog.

## 2026-12-20 · Phase 2

24. **Base-model selection rule, fixed before any results exist** (`sfm/eval/select_base.py`):
    score = mean BPB over sinhala, romanized_synth, mixed_synth, romanized_belebele (and
    romanized_real if collected); English is reported, not scored. Choose the *smallest* candidate
    within 3% of the best score, because free compute buys more CPT tokens for a smaller model.
    SinLlama and Llama-3-8B are references, never chosen.
25. **Candidates widened to Qwen3-0.6B/1.7B-Base and Gemma-3-270M**, besides Qwen2.5-0.5B/1.5B and
    Gemma-3-1B: all are recent, multilingual, open, and fit QLoRA on one T4.
26. **SinLlama is run from `unsloth/llama-3-8b`**, which has the same file hashes as the gated Meta
    repo. Loading follows the model card exactly (extended tokenizer, resize to 139,336, adapter).
    Both 8B models are evaluated in 4-bit NF4, on at most 500 texts per set; BPB in 4-bit is
    reported as such.
27. **Gemma is evaluated in float32**, other models in float16; any non-finite fp16 result is rerun
    in float32 automatically.
28. **BPB protocol:** one prefix token (BOS, else EOS) per text so every byte is scored; texts longer
    than 1,024 tokens use sliding windows (stride 512) that score each token once.
29. **Eval sets are paragraphs from the corpus test split** (200–1,500 chars, ≥95% Sinhala letters),
    with romanized_synth and mixed_synth made from the *same* paragraphs (paired), eval-only seeds;
    English from English Wikipedia; Belebele `sin_Latn` passages as human Romanized text. Files are
    frozen with SHA-256 hashes in a manifest that every loader checks.
30. **Tokenizers are trained on corpus text with 15% synthetic Singlish/mixed text** (2/3 Romanized,
    1/3 mixed), plus a 0% ablation at 16K, so the "Sinhala-aware tokenizer" also covers Romanized
    Sinhala. 8K/16K/32K for BPE and Unigram. About 400M characters of training text.
31. **Romanizer defaults are general Singlish conventions, not fitted to any eval data.** I compared
    the deterministic output with one Belebele `sin_Latn` passage once as a sanity check. It showed
    Belebele writes ව as "v" more often than our 15% default; the rate was deliberately *not* changed,
    because Belebele is test data.
32. **Notebook 02 is split into 02a (CPU) and 02b (GPU)** so tokenizer training does not use GPU quota.

## 2026-12-20 · Phase 3

33. **SinhalaGPT `small`: 6 layers, d_model 384, 6 heads, context 512, ~17M parameters** with a 16K
    vocabulary (tied embeddings). Sized so ~2 epochs of the corpus (a few hundred million tokens)
    train in one Kaggle T4 session; about 20 tokens per parameter, near the compute-optimal ratio.
    `base` (12 x 768, ~97M) exists but needs more tokens than we have for its size.
34. **Architecture: pre-norm RMSNorm, RoPE, SwiGLU, no biases, tied embeddings**, the standard
    recipe of current small LMs, so the from-scratch model is comparable in kind to the base models.
35. **Training: AdamW (0.9, 0.95), weight decay 0.1 on matrices only, peak LR 1e-3, 300 warmup
    steps, cosine to 1e-4, clip 1.0, 65,536 tokens per step, fp16 + GradScaler on T4.**
36. **Batches are a pure function of (seed, step)**: random windows from a memory-mapped token file.
    A resumed run sees exactly the batches an uninterrupted run would; a test checks that resuming
    gives the same weights.
37. **Tokenizer for SinhalaGPT: the 16K SentencePiece model (BPE or Unigram) with the lowest mean
    tokens/word on Sinhala, Romanized and mixed text from the VALIDATION split**, chosen in
    notebook 03. The test-split eval sets are not used for any choice.
38. **Documents are separated by EOS only** (no BOS); generation and BPB scoring use EOS as the
    "start of document" token, matching training.
39. **SinhalaGPT is compared with baselines by BPB on the Phase 2 eval sets** (context 512, stride
    256 instead of 1024/512 for the other models, because of its shorter context; this slightly
    favours the longer-context models and is reported).

## 2026-12-21 · Phase 2 fixes after the first 02b run

40. **The base-model choice is final only when every enabled candidate has a BPB result.** The first
    02b run scored only Qwen2.5-0.5B (the others ran out of GPU memory or lacked bitsandbytes), and
    the rule still "chose" it. A partial table now prints PROVISIONAL instead of a choice.
41. **BPB batches are capped at 2^28 logits (~1 GiB in float32)**: 152K–262K vocabularies made
    8,192-token batches need 2.3–8 GiB of logits. Capping changes speed, not scores (tested).

## 2026-12-21 · Base model chosen

42. **Base model: `google/gemma-3-1b-pt`**, by the pre-registered rule (#24), from
    `research/results/phase2/selection.md`. Best score: Qwen3-1.7B-Base 2.2872; Gemma-3-1B 2.2942
    (0.3% worse, within 3%) with 1.0B instead of 1.7B parameters. Gemma-3-1B is by far the best on
    Sinhala script (0.733 BPB vs 0.968 for Qwen3-1.7B) but slightly worse on Romanized text, which
    is what CPT with synthetic Singlish is meant to improve. Its tokenizer needs 3.06 tokens per
    Sinhala word against 9.09 for Qwen (our 16K tokenizers: about 1.5).
43. **Licence consequence:** models derived from Gemma are governed by the Gemma Terms of Use
    (including its prohibited-use policy), not Apache-2.0. The released SinhalaLM weights will carry
    those terms; our code stays Apache-2.0.
44. **Pre-registered fallback, written before any Phase 4 run:** Gemma 3 is known to be fragile in
    float16 (it was trained in bf16; activations can overflow), and a T4 has no fast bf16. Phase 4
    starts with a short fp16 stability check (finite loss and gradients for a few hundred QLoRA
    steps). If Gemma-3-1B fails it after the documented mitigations, the base model becomes the
    next one under the same rule with the Gemma family excluded: **Qwen3-1.7B-Base** (the only other
    candidate within 3% of the best). Either outcome is reported.
45. **Scoring precision differed:** Gemma models were scored in float32 and Qwen in float16
    (#27). This is a small effect compared with the gaps above, and it is reported.
46. **Each model is scored in its own Python process on GPU** (`--isolate auto`). SinLlama ran out of
    memory partly because GPU memory from the previous 8B model was not returned; a fresh process
    always starts with an empty GPU. SinLlama also no longer mean-initialises its resized
    embeddings (the adapter replaces those rows anyway) and uses a smaller logits cap.
47. **8B references are scored on the first 500 texts of each set**, the candidates on all 1,000.
    `selection.md` therefore adds a table with every model rescored on exactly those 500 texts,
    from the stored per-text values. On that subset Gemma-3-1B (0.731 BPB) matches Llama-3-8B in
    4-bit (0.733) on Sinhala script; Llama-3-8B is clearly better on Romanized and mixed text.
    The parameter count shown for Llama-3-8B (4,541M) counts 4-bit packed weights once; the true
    size is 8.0B (fixed for future runs).
48. **SinLlama still ran out of memory alone on the GPU** (diagnosis corrected in #49) (14.2 GB in use before its first logits).
    Its adapter saves its own copies of `embed_tokens` and `lm_head`, and PEFT keeps the base
    model's originals as well: four 139,336 x 4,096 matrices. After loading, each saved copy now
    replaces its wrapper (cast to fp16 for 4-bit and fp16 models) and the original is dropped; the
    model's outputs are unchanged (tested). Scoring also asks Hugging Face models for logits only
    at the positions it scores (`logits_to_keep`), with identical per-text NLL (tested). GPU memory
    after loading is now printed and stored in each result's `load` field.
49. **SinLlama's adapter is loaded without PEFT's file loader.** #48 did not fix the failure: the
    run never reached the GPU memory report, so it ran out of memory while loading. The adapter
    file (`polyglots/SinLlama_v01`, read from its safetensors header) holds six 139,336 x 4,096
    bf16 matrices: the trained, original and plain copies of `embed_tokens` and `lm_head`
    (6.4 GB). `PeftModel.from_pretrained` loads the whole file onto the GPU. Now the file is read
    one tensor at a time on the CPU: the trained copy of each layer is written into the resized
    base model's own layer, and only the LoRA tensors go into a LoRA wrapper (no
    modules_to_save). Outputs match `PeftModel.from_pretrained` for both file layouts (tested).
    Whether the plain copy equals the trained copy is stored in the result's `load.adapter`.
50. **SinLlama result (Phase 2 complete).** With the loader of #49 it used 6.1 GB of GPU memory
    after loading; the adapter file's plain and trained copies of both layers are identical, so
    the choice of copy does not matter. On the same 500 texts per set, SinLlama is far ahead on
    Sinhala script (0.459 BPB vs 0.731 for Gemma-3-1B and 0.733 for Llama-3-8B) but behind both
    on Romanized text (synthetic 3.217 vs 3.104 and 2.769; Belebele 3.253 vs 3.028 and 2.770)
    and well behind Llama-3-8B on English (1.253 vs 0.701). Continued pretraining on Sinhala
    script alone improved script and cost English and Romanized ability; this is the trade-off
    our Phase 4 data mix (with synthetic Romanized text) is meant to avoid. Its Sinhala number
    may be helped by overlap between its pretraining web text and our eval paragraphs (see the
    caveat in docs/DATA_SOURCES.md). SinLlama is a baseline, not a candidate, so the base-model
    choice is unchanged. A failure record left on the Hub from an earlier run is now deleted when
    a later run of the same model succeeds.

## Phase 4: continued pretraining (written before any Phase 4 GPU run)

51. **LoRA on an fp32 copy of the base, not QLoRA.** Gemma-3-1B fits on a T4 in fp32 (about 4 GB),
    so the frozen weights stay fp32 and only the matrix products run in fp16 under autocast, with
    a GradScaler. The residual stream and norms then stay fp32, which is the main defence against
    Gemma 3's fp16 overflow; 4-bit weights would add quantization error for no memory need. 4-bit
    stays available (`base_dtype="4bit"`). #44's "QLoRA stability check" therefore means this
    setup. LoRA: r=64, alpha=128, no dropout, every linear layer of the blocks (not the output
    layer); AdamW, LR 2e-4, 50 warmup steps, cosine to 10%; 32,768 tokens per optimizer step
    (1 x 32 x 1,024: Gemma's 262K-token output layer makes larger micro-batches expensive in
    memory); gradient checkpointing; eager attention (Gemma 3's training setting).
52. **Stability check: rules fixed now.** 80 optimizer steps (warmup capped at 20) on blocks from
    the first corpus documents, after comparing fp16-autocast and fp32 forward losses on 4 blocks.
    It **passes** only if: every forward loss is finite and within 2% of fp32; no Linear layer
    output is non-finite; every logged training loss is finite; at most 10% of optimizer steps are
    skipped by the GradScaler and none in the second half; the mean loss of the last quarter is
    below that of the first quarter. **Order:** (a) Gemma-3-1B as above; (b) if it fails, again with
    the blocks whose outputs overflowed or reached 2^14 (a quarter of the fp16 limit) run in fp32;
    (c) if that fails, Qwen3-1.7B-Base (#44) by the same two steps; (d) if all fail, stop and report.
    Every attempt is saved in `results/phase4/stability/`.
53. **Training mix.** Shares of base-model tokens: 75% Sinhala script, 7.5% synthetic Singlish,
    7.5% synthetic mixed script, 10% English. Synthetic text is generated from other corpus train
    documents with seeds `train:<id>` (eval uses `eval:`, in-training validation `val:`); each
    document feeds one stream. Documents are kept by a hash of their id with a probability set so
    the targets are reached with a 1.5x margin, so the subset spans the whole corpus (as
    implemented from #60 on). English is
    FineWeb-Edu `sample/10BT` files 000–002 in order (validation from file 013). Every document is
    checked against all eval-set texts (50-character n-grams) and dropped on a match: the English
    eval set is Wikipedia, which web crawls copy. Documents are packed as `[BOS] text [EOS]` into
    1,024-token blocks, shuffled with a fixed seed; documents may share a block.
54. **Runs and budget.** `main`: 100M tokens (roughly 7% of the train split, which at about 3 Gemma tokens per word
    is some 1.3B tokens), compared
    with the base model on the frozen test sets. Ablations at 20M tokens each, compared with
    `abl-base` (same budget, default mix): Romanized share 0, 10, 20% (default 15), English share
    0, 5% (default 10), and tokenizer extension. The ablation budget is lower to fit the free
    quota; their results show direction and size at 20M tokens, not at 100M. Budgets may be
    lowered once the measured speed is known, before any result, and that will be recorded here.
55. **Tokenizer extension (ablation).** Up to 8,000 all-Sinhala pieces (>= 2 characters) from our
    `sp_bpe_16k` model, in model order, that Gemma currently splits into >= 2 tokens, added as
    Hugging Face added tokens. New embedding rows start at the mean of the rows they replace; only
    those rows train (PEFT `trainable_token_indices`, which also updates Gemma's tied output rows).
    Planning check on 300 paragraphs of the corpus *validation* split (local script, not a
    research result): Sinhala tokens -20.5%, mixed-script -8.2%, exact round-trip on 300/300.
56. **Evaluation of a run.** Test-set BPB with the same protocol and precision as the base model's
    Phase 2 result (Gemma in fp32), adapter applied unmerged. Each change in BPB is reported with a
    paired bootstrap 95% CI over texts (2,000 resamples). Validation BPB per script is logged every
    200 steps during training but is not used to pick checkpoints: the final adapter is the result.
57. **Adapters load with PEFT's own loader** by default; the low-memory loader (#49) is used only
    when a model spec sets `low_memory_adapter` (SinLlama).
58. **Mixes are built on CPU** (notebook 04a, no GPU quota) and cached on the Hub; notebook 04 only
    builds a mix itself if it is missing (for example after a fallback to Qwen3-1.7B).

## Phase 3 result

59. **SinhalaGPT-small result (Phase 3 complete).** The tokenizer rule (#37) chose `sp_unigram_16k`
    (1.813 vs 1.853 mean tokens per word on validation text). Training: 600M tokens (0.88 epoch of
    the train split's 684M tokens), 9,155 steps in one session (162 minutes at about 62,000
    tokens/s on one T4), no fp16 overflow skips; validation BPB fell steadily to 0.525 and was
    still falling slowly at the end. On the frozen test sets (paired bootstrap 95% CIs in
    `research/results/phase3/vs_*`): Sinhala script 0.523 BPB, 29% lower than Gemma-3-1B and
    Llama-3-8B but 13% higher than SinLlama; synthetic Singlish about equal to Gemma (+1.5%);
    English much worse (2.06 vs 0.87 for Gemma), as expected from a Sinhala-only corpus.
    **Caveats:** (a) the test paragraphs come from held-out documents of the same web/Wikipedia
    pool it was trained on, while Gemma and Llama were trained on general data, so part of the
    Sinhala gap is in-distribution advantage; (b) it was scored with 512-token windows (its
    context) against 1,024 for the others, which can only hurt it; (c) its samples are fluent
    locally but repeat phrases in loops and invent facts, as expected at 17M parameters.
    It answers the "how far does a tiny dedicated model get" question; it is not a chat model.

## Phase 4 correction (before any Phase 4 GPU run)

60. **Mix sampling fixed: kept documents are used in hash order.** The first run of notebook 04a
    (commit 1f64960) read the kept documents in file order and stopped at the targets, so with
    the 1.5x margin every mix ended after about 740K of the 1.13M train documents. The corpus
    files are grouped by source (FineWeb-2, then Wikipedia), so those mixes held no Sinhala
    Wikipedia and none of the last third of FineWeb-2, contrary to #53. Now the whole corpus is
    read, the kept documents are sorted by their id hash and used in that order, so the documents
    used are a uniform sample whatever the file order (test:
    `test_mix_samples_whole_corpus_not_its_first_files`). The cache id includes the sampling
    version, so the old mixes on the Hub (9 folders, about 1 GB) are never reused; notebook 04a is
    run again. No training used the old mixes. The stability-check mix (keep 1.0) still takes the
    first documents in file order, as #52 says.

## Phase 4 correction (after the first notebook 04 session)

61. **Training uses one GPU; the first `main` session is discarded.** Kaggle's "GPU T4 x2" shows
    two GPUs, and the Hugging Face Trainer then wraps the model in `nn.DataParallel` by default.
    #51 assumed one GPU. Under DataParallel each optimizer step took 64 blocks (65,536 tokens),
    not 32: the Trainer's own counters show it (0.576 samples/s at 0.009 steps/s; 0.1619 epoch of
    97,658 blocks after 247 steps). Every micro-batch also copied the whole fp32 model (about 4 GB)
    to the second GPU. The session (commit 850292d) trained 247 steps, about 16.2M tokens, at about
    590 tokens/s, and its logs counted tokens at half the true number. Resuming it at 32 blocks
    per step would mix two batch sizes in one run, so `main` starts again from step 0. Code:
    `sfm.env.use_one_gpu()` hides all GPUs but the first before CUDA starts (called when
    `sfm.finetune.cpt_run` is imported), the trainer refuses to start with more than one GPU
    visible, and a checkpoint whose batch size differs from the config is not resumed (tests:
    `test_trainer_refuses_data_parallel`, `test_resume_ignores_checkpoint_with_another_batch_size`).
    **The stability verdict stands.** The fp16/fp32 forward comparison and the activation monitor
    ran outside the Trainer, and during the 80 training steps each replica ran the same one-block
    micro-batches as one GPU would, so overflow behaviour is unchanged. Only its speed figure
    (reported 298 tokens/s, really about 600) is wrong, and it is no longer printed. Training now
    prints its own speed after 10 steps and every 100 steps after that. Budgets (#54) will be
    set once that one-GPU speed is known, before any test-set result. Using both GPUs properly
    (DistributedDataParallel, one process per GPU) is in docs/BACKLOG.md.

## Phase 4 budget (recorded before any Phase 4 test-set result)

62. **Measured speed; budgets kept as in #54.** On one T4, `main` trained at 1,354 tokens/s
    (steps 0–1,499, one session) and 1,320 tokens/s (steps 1,499–2,960, the next session),
    about 24.5 seconds per 32,768-token step including validation and checkpoint uploads. At that
    speed `main` (100M tokens) needs about 21 hours of training, so three sessions, the last
    one short; each 20M-token ablation needs about 4.2 hours and fits in one session, about
    29 GPU hours for all seven. That fits the free quota over about two Kaggle weeks, so no budget
    is lowered. The GradScaler skipped one optimizer step (step 2,306) in the second session; the
    rules of #52 apply to the stability check, and one skipped step in about 3,000 is the
    scaler's normal adjustment of its scale, not a sign of overflow trouble.

## Phase 4 results

63. **`main` result: large gains in Sinhala and Romanized text, a small English loss.** Training
    finished in three sessions: 3,052 steps, 100.0M tokens, about 20.8 GPU hours, one GradScaler
    skip (step 2,306). Test-set BPB against Gemma-3-1B on the same texts, paired bootstrap 95% CIs
    (`research/results/phase4/main/comparison.md`): Sinhala 0.733 → 0.519 (−29.2%); real
    Romanized Sinhala (Belebele `sin_Latn`, 488 texts) 3.028 → 1.866 (−38.4%); synthetic
    Singlish 3.093 → 1.578 (−49.0%); synthetic mixed script 2.323 → 1.157 (−50.2%); English
    0.870 → 0.891 (**+2.4%, CI [+2.2%, +2.6%]: worse**, a real if small loss despite the 10% English
    share; English validation BPB improved for the first ~13M tokens, then rose). Against the
    other references (`vs_*` folders; Llama-3-8B and SinLlama were scored on 500 texts per set):
    Sinhala is 0.8% better than SinhalaGPT-small and 30% better than Llama-3-8B but 12% worse than
    SinLlama; on real Romanized text it is 33% better than Llama-3-8B and 43% better than SinLlama.
    **Caveats:** (a) as in #59, the Sinhala test paragraphs come from held-out documents of the
    same web/Wikipedia pool as the training mix; (b) the synthetic sets are made by our own
    romanizer, which also made the Romanized training text, so their gains overstate real-world
    gains: Belebele is the fair Romanized number, and it is one domain (FLORES passages);
    (c) BPB measures how well the model predicts text, not whether it answers questions; accuracy
    benchmarks come in Phase 6. Validation BPB had nearly flattened by the end (Sinhala 0.5027 at
    step 3,000, 0.5024 at 3,052, with the learning rate at its floor).

## Phase 4 ablation rules (written after the abl-base result, before any other ablation has run)

64. **How an ablation result is read, and a second abl-base seed.** Prompted by an external review
    (2026-12-26). `abl-base` has finished (`research/results/phase4/abl-base/`); no other ablation
    has started.
    (a) **Training noise.** Every run so far used seed 1234 (LoRA initialisation and data order), so
    the paired CIs cover only which test texts were drawn, not run-to-run variation. Runs now take an
    optional `seed` (default 1234). `abl-base-s2` repeats `abl-base` with seed 2026 on the same mix
    (the mix does not depend on the seed, so the blocks are identical). Its difference from
    `abl-base` on each test set, |Δ_seed|, is our estimate of training noise. It is a single pair,
    and it measures noise from initialisation and order only, not from which documents are sampled.
    (b) **Rule.** An ablation's effect on a test set (Δ against `abl-base`) counts only if its 95%
    CI excludes zero **and** |Δ| > |Δ_seed| on that set. Otherwise it is reported as "no effect
    detectable at 20M tokens". Claims rest on the real-text sets (sinhala, romanized_belebele,
    english); the synthetic sets are reported but never carry a claim alone, because our romanizer
    made both them and the Romanized training text.
    (c) **abl-tokext caveats.** Budgets count tokens of each run's own tokenizer. The extended
    tokenizer needs about 20% fewer tokens for Sinhala (#55), so for the same compute it sees more
    Sinhala text: the comparison is compute-matched, not text-matched. Its 8,000 new embedding rows
    start from means and train on about 15M Sinhala tokens, so a null result may mean "too little
    training for the new rows", not "the tokenizer does not help". Tokens per byte are reported next
    to BPB for this run.
    (d) **Known leak, measured but not fixed mid-ablation.** In `cpt_data.build_mix` the eval-text
    check runs after romanization for the romanized and mixed streams, so a train document that
    shares text with an eval paragraph can enter those streams in transliterated form (with noise
    seeds that differ from the eval sets'). Fixing it now would change the remaining ablations'
    mixes relative to `abl-base`, so all Phase 4 mixes keep the current code. The affected documents
    will be counted on CPU and reported; any later mix checks the Sinhala text before romanizing.
    (e) The ablations are evidence about direction and size at 20M tokens, as #54 says; with one
    noise pair they cannot rank small differences.

## Two runs at once (before any run used it)

65. **Ablations may run two at a time, one per T4, in separate processes.** Prompted by the
    external review (2026-12-26). One CPT run uses one GPU (#61), and Kaggle's "GPU T4 x2" session
    shows two. If quota is charged by session time, not per GPU, the second T4 is free capacity.
    This is not yet checked: the owner compares the quota left before and after a one-run session
    first (RUNBOOK, Phase 4 step 5), and two at once is used only if one session cost about its own
    length. `sfm.finetune.cpt_run.run_parallel` starts two child processes, each the unchanged
    single-GPU `run` with its own `CUDA_VISIBLE_DEVICES` and working folder. Results do not depend
    on this choice: each run trains with the same code, config, seed and mix as it would alone (up
    to the usual GPU nondeterminism). Safeguards: shared downloads happen once before the children
    start; pairs that share a mix folder are refused; each run pushes only `phase4/<run>/**` and
    the stability decision (this also applies to single runs, and fixes a latent overwrite of
    other runs' files); the stability check must already exist. Speed is checked on the first
    pair: each run prints its tokens/s, against about 1,340 for one run alone. If two at once is
    much slower per run, it still helps as long as the pair finishes sooner than two runs in turn,
    within one session.

## Contamination audit

66. **Test-set contamination audit: real overlap, conclusions unchanged; clean-subset numbers are
    reported from now on.** Prompted by the external review (#64d). Code:
    `sfm.eval.contamination`; results: `research/results/contamination/` (laptop CPU, no GPU).
    (a) **Overlap.** 312 of the 1,000 `sinhala` test paragraphs share at least one 50-character
    window with the 1,131,399 train-split documents; 145 have more than 90% of their windows in train
    text, and 14 occur in 100 or more train documents (one in 8,511), so some test paragraphs are
    repeated site boilerplate that the line-level boilerplate filter (#16, lines up to 200 characters)
    did not catch. Splitting by document and near-deduplicating documents did not stop paragraph-level
    copies. `romanized_synth` and `mixed_synth` are the same paragraphs, so the same 688 form their
    clean subset.
    (b) **Every model finds the contaminated paragraphs easier**, including models that never saw
    our corpus (Gemma-3-1B: 0.700 BPB on them vs 0.747 on the clean ones; Qwen3-1.7B 0.950 vs
    0.976), so part of the difference is that repeated web text is easier, not memorisation.
    SinhalaGPT gains the most from them (0.467 vs 0.547), as expected from a model trained on them.
    (c) **Model gaps on the clean subset** (paired bootstrap 95% CIs, `report.md`): SinhalaGPT vs
    Gemma-3-1B on Sinhala −26.8% (all texts −28.6%); CPT `main` vs Gemma −27.9% (−29.2%); `main` vs
    SinhalaGPT −1.5% [−0.0107, −0.0060 BPB] (−0.8%), so the "17M model about equals the 1B CPT
    model" result holds on clean text, with CPT slightly ahead; `main` vs Llama-3-8B −28.4%
    (−29.8%); `main` vs SinLlama +11.8% (+12.2%); synthetic Singlish vs Gemma −47.5% (−49.0%).
    Every gap moves by at most about 2 percentage points and no conclusion changes. The remaining
    caveat is the one in #59 and #63: the clean paragraphs still come from the same web/Wikipedia
    pool as our training data, which only out-of-domain sets can address (BACKLOG).
    (d) **Romanized-stream leak (#64d)**, counted by rebuilding every mix with a Romanized stream; all
    seven rebuilds match the Hub mixes' document and token counts exactly. `main`: 38 of 7,513
    romanized and 54 of 6,991 mixed documents had a Sinhala source overlapping a test paragraph and
    passed the check after transliteration (75 and 18 more were caught there), touching 24 test
    paragraphs; the 20M-token ablations: 10 to 26 documents each (abl-base 22, touching 10). All of
    these paragraphs are in the contaminated set of (a), so the clean subset excludes them.
    (e) **Rule from here on:** results on `sinhala`, `romanized_synth` and `mixed_synth` are reported
    on all texts and on the clean subset (the 688 paragraphs with no overlap), with the clean figure
    named first in the write-up. The test sets themselves stay frozen: replacing them now would break
    comparability with every result so far. This rule is written after seeing (c); it changes no
    conclusion.

## Phase 4: training noise and two runs at once (measured)

67. **Training noise is small; two runs at once work at full speed per run.**
    (a) `abl-base-s2` (seed 2026, same mix) against `abl-base`
    (`research/results/phase4/abl-base-s2/comparison.md`): |Δ_seed| = 0.0007 BPB on sinhala, 0.0008
    on romanized_synth, 0.0012 on mixed_synth, 0.0007 on english and 0.0003 on romanized_belebele
    (all 0.1% or less). These are the thresholds of #64b. Three of the five seed differences have
    CIs that exclude zero, which shows why #64b asks for both conditions: the paired CI alone
    treats a 0.1% seed difference as significant.
    (b) The quota check of #65 came out as session-time billing: 10 h 09 m of the weekly 30 h were
    used after three sessions totalling 10 h 07 m (main's last session, abl-base, abl-ro0). The
    first pair (`abl-base-s2` + `abl-ro10`) then trained at 1,279 tokens/s per run, within the
    1,190–1,350 range of single runs, in one 274-minute session: about twice the throughput.

68. **Checkpoint pushes squash the repo history.** abl-tokext stopped at step ~428 with
    `Private storage limit reached` from the Hub. Each checkpoint push replaces the files but
    keeps the old ones in the git history, so the account's private storage had reached 99.3 GB:
    `sfm-cpt-main` alone held 36.6 GB over 60 commits for 0.87 GB of current files, and each
    ablation repo about 5–6 GB. abl-tokext checkpoints are 3.3 GB each, because PEFT saves the
    whole resized embedding matrix. CPT checkpoint and final-adapter pushes now call
    `super_squash_history` after the upload, so a run repo keeps only its current files.
    Squashing deletes the old checkpoints for good; only the latest one is needed to resume,
    and only the final adapter for evaluation.
    The 9 existing checkpoint repos were squashed by hand on 2026-12-28 (each kept its current
    files; abl-tokext its step-367 checkpoint). The Hub's storage-limits page says the quota
    reflects a squash within 36 hours; right after it, the usage still read 99.33 GB.

69. **abl-tokext resumed exactly despite PEFT's "unexpected adapter keys" warning.** On resume and
    on loading for test-set BPB, PEFT warns that `lm_head.token_adapter.trainable_tokens_delta` is
    an unexpected key (Gemma ties `lm_head` to `embed_tokens`, so the trainable-token delta is
    saved under both names). Two checks show it is harmless: the resumed run's step-400
    validation BPB equals the first session's to four decimals on all four sets (sinhala 0.5803,
    romanized 1.9643, mixed 1.4019, english 0.8679), and its test/validation BPB ratios after
    reloading (sinhala 1.034, romanized 1.021, mixed 1.016, english 0.999) match the other seven
    ablations (1.037–1.041, 1.001–1.023, 1.001–1.017, 0.997–1.000).

70. **Phase 4 is written up; the answers at 20M tokens.** `research/phase4.md`, with tables and the
    chart generated by `sfm.eval.phase4_report` from the committed results, and the contamination
    audit re-run so every ablation has clean-subset numbers (it reproduced the earlier overlap
    counts, leak counts and all seven rebuilt mixes exactly). Under #64b: synthetic Romanized data
    is what teaches real Romanized text (Belebele 2.991 BPB with none, 2.239 with 10%, 2.158 with
    15%, 2.114 with 20%), at 0.6–1.2% of Sinhala per step; 10% English keeps English at the base
    model's level (0% ends 1.5% worse than the untrained model); 8,000 added Sinhala tokens give
    −2.1% on Sinhala, compute-matched not text-matched (#64c). No verdict changes on the clean
    subset. Negative results kept in the write-up: CPT main costs 2.4% on English, and SinLlama
    (8B) is still 12.2% better on Sinhala.

71. **Phase 5 instruction data: Aya's human-written Sinhala and English rows only.** Source
    `CohereLabs/aya_dataset` at revision `f9ea0458` (apache-2.0, not gated; checked 2026-12-28):
    14,524 Sinhala rows (10,156 original annotations, 4,368 re-annotations, 69 annotators, the top
    one 47.6%) and 4,194 English rows (3,944 train, 250 test). Aya's test split has no Sinhala, so
    500 Sinhala rows are held out by a hash of the prompt (every answer to one prompt on one side);
    the English held-out set is Aya's test split, and English training rows that share a prompt
    with it are dropped (64 on Kaggle). Cleaning: 3 empty rows, 511 duplicate (prompt, answer) pairs, and
    398 answers beyond 3 per identical prompt are removed. All rows are checked against the
    benchmarks and the frozen eval sets with 50-character windows. 15% of the Sinhala training rows
    get an extra Romanized copy and 10% a mixed-script copy (the Phase 4 romanizer); the held-out
    Sinhala rows all get both, which makes two synthetic held-out sets. The machine-translated
    `CohereLabs/aya_collection_language_split` (`sinhala/`, ~1.4 GB of translated English datasets)
    is left out: translated prompts teach translationese, and the brief asks for real Sinhala
    (BACKLOG). Built on Kaggle (notebook 05a, data id `sft-087a1433b0`): decontamination removed no
    rows; 20,259 training examples (13,210 Sinhala, 1,934 Romanized, 1,324 mixed, 3,791 English) in
    3,616 blocks of 1,024 tokens (3.15M real tokens, 2.32M of them answer tokens); held out 500
    Sinhala, 500 Romanized, 500 mixed and 241 English answers. Kaggle lists Aya's train file before
    the test file, so 9 English test rows that repeat a training (prompt, answer) pair are removed
    as duplicates on the held-out side (a local build, with the other file order, kept 250 and
    dropped 74 training rows). Either way no held-out prompt is in training; the build checks this
    before writing. Some answers are wrong ("the nearest planet is Mars"); Aya is used as it is.

72. **SFT: answer-only loss, packed blocks, a new small LoRA on each start model.** Examples use
    Gemma's turn format (`<start_of_turn>user … <end_of_turn>` then `<start_of_turn>model … <end_of_turn>`;
    both turn tokens are single tokens of the base vocabulary, ids 105 and 106) and are built turn
    by turn; on the real tokenizer the result equals tokenizing the whole string. Labels are −100
    except the answer and its closing `<end_of_turn>`. Examples are packed greedily, in a hash
    order, into 1,024-token blocks with a `labels.npy` beside `blocks.npy`, so training reuses the
    Phase 4 loop unchanged (fp16 + GradScaler, 30-minute Hub checkpoints, exact resume); an example
    can attend to the earlier examples of its block, a common simplification. 525 examples longer
    than a block are dropped, which is 1.17M of 4.31M example tokens (long stories and essays):
    the tuned model sees few long answers (BACKLOG). LoRA r=16, alpha=32 on all linear layers,
    LR 1e-4 with 20 warm-up steps, 16 blocks per step, 2 passes: 452 steps, about 7.4M tokens or
    1.7 h at Phase 4's measured 1,240 tokens/s. Two passes rather than three because 3.6 GPU hours
    are left this week; both runs train at once, one per T4 (#65).

73. **Two start models, merged in float32.** `sft-main` starts from Gemma-3-1B with the Phase 4 main
    adapter merged in; `sft-gemma` runs the same SFT on plain Gemma-3-1B, so the pair measures what
    continued pretraining adds once both models follow instructions. Merging happens on the CPU in
    float32 and is saved in float32 (4 GB): bf16 keeps 8 significant bits, so a LoRA change smaller
    than about 0.4% of a weight would round away. Each merge is checked against base + adapter
    (largest logit difference below 1e-3 of the largest logit; 3.9e-7 on the smoke model). The
    merged CPT model is published privately as `sfm-gemma3-1b-si`, and the tuned `sft-main` merged
    as `sfm-gemma3-1b-si-it` with the chat template. transformers 5 saves only `tokenizer.json`, so
    the base model's `tokenizer.model` is copied in for llama.cpp (the vocabulary is unchanged).

74. **Phase 5 measures: held-out answer BPB, the test-set cost, fixed-prompt samples.** Answer BPB
    is the NLL of the answer's tokens given the chat-formatted prompt, over the answer's UTF-8 bytes
    (the closing turn token is not scored), on four held-out sets: Sinhala (500), synthetic Romanized
    and mixed copies of those (500 each), English (Aya test). Four models: Gemma-3-1B, CPT main,
    sft-gemma, sft-main. All comparisons are paired over the same answers with bootstrap 95% CIs.
    There is no second SFT seed (the quota does not allow it), so the #64b seed rule cannot be
    applied; the report calls an effect clear only when its CI excludes zero and says that seed
    noise is not measured. Plain-text BPB on the frozen test sets, against each run's start model,
    shows whether instruction tuning costs language modelling. Greedy answers (256 new tokens) to
    26 prompts written for this check (configs/sft_prompts.json: 10 Sinhala, 6 Romanized, 5 mixed,
    5 English) are kept as a reading aid, not a score.

75. **GGUF export with llama.cpp pinned at `6a1e889f` (master on 2026-12-28).** At that commit
    `Gemma3ForCausalLM` is registered in `conversion/gemma.py`, and the converter reads Gemma's
    vocabulary from `tokenizer.model` (hence #73's copy). f16 and q8_0 come from
    `convert_hf_to_gguf.py`, Q4_K_M from `llama-quantize` on the f16 file; `llama-quantize`,
    `llama-tokenize` and `llama-completion` are built on the CPU with cmake in notebook 05b (no GPU
    quota). Three checks per file, and nothing is pushed unless all pass:
    (a) token ids equal the Hugging Face tokenizer's on plain Sinhala, Romanized, mixed and English
    texts, whitespace and emoji. `llama-tokenize` does not parse special tokens (`parse_special` is
    false by default and `--parse-special` is accepted only by the imatrix tool), so chat strings
    are not compared there;
    (b) the metadata instead: `<bos>`, `<eos>`, `<pad>` and both turn tokens at the Hugging Face ids,
    `add_bos_token` true, the chat template present and equal, and a vocabulary of 262,144, the
    model's `vocab_size`. The Hugging Face tokenizer lists 262,145, the extra one being
    `<image_soft_token>`, which the converter leaves out;
    (c) greedy answers to three fixed prompts with `llama-completion` (which does parse turn tokens),
    kept in the report. `--log-disable` cannot be used there: it also hides the generated text.
    Checked locally before any Kaggle run: on a random 2-layer Gemma 3 with the real Gemma tokenizer
    the converter, the quantizer and both checks ran (0 mismatches on 35 texts, no metadata
    problems for f16, q8_0 and Q4_K_M), and llama-completion produced text. The tools were built
    with MSYS2 gcc on Windows; Kaggle builds them with Linux gcc, which is not yet tested.

## Phase 5 results

76. **Sample answers are generated one prompt at a time, without padding.** In the first Kaggle run
    (notebook 05, commit `4668a9b`) the fixed prompts were answered in left-padded batches of 8.
    On all four models, prompts 1-7 began with the same junk per model (`books.google.com…` for
    sft-main, `__` for sft-gemma, `n` for CPT main, `raison` for Gemma), and prompts 8-26 were
    normal. Prompts 1-7 are the padded rows of the first batch; prompt 8 is that batch's longest,
    so it had no padding, and the padded rows of later batches were fine. On the CPU the same
    prompts, padded or not, give the same tokens (a small random Gemma 3 with eager and SDPA
    attention, with and without the config's `hybrid` cache), so the cause sits in the GPU path and
    was not pinned down. Padding is needed for it, so `generate` no longer pads: one prompt per
    call. `samples.json` records the generation settings, and a rerun of notebook 05 regenerates
    stale samples without retraining or rescoring. Answer BPB is not affected: it pads on the
    right, so real tokens never attend to padding. The rerun (commit `46e5f2c`, 12 minutes) gave
    normal openings on all 26 prompts for all four models, with the summary tables unchanged.
    Under greedy decoding many answers still repeat a line or sentence until the 256-token limit,
    more often for the two untuned models than for the tuned ones; sft-main answers prompt 1
    (the capital of Sri Lanka) correctly. A reading aid only (#74); decoding for the app is BACKLOG.

77. **Phase 5 results (notebook 05, both runs finished).** Both runs trained 452 steps (7.4M tokens)
    at 1,310 and 1,325 tokens/s, 1.6 h each at once on two T4s; each skipped one step to an fp16
    overflow (GradScaler). Final training loss 1.98 for sft-main and 2.42 for sft-gemma. Held-out
    answer BPB (`research/results/phase5/summary/tables.md`), every CI excluding zero:
    (a) CPT, after SFT (sft-main against sft-gemma): Sinhala −15.4% (0.6121 → 0.5175), Romanized
    −26.5%, mixed −26.2%, English **+6.0%** (0.4549 → 0.4822). Continued pretraining keeps most of
    its Sinhala gain after both models are instruction-tuned (−17.2% before SFT), and keeps its
    English cost (+6.5% before SFT).
    (b) SFT on the CPT model: Sinhala −7.2%, Romanized −3.4%, mixed −3.6%, English −11.7%.
    (c) SFT on plain Gemma: Sinhala −9.1%, Romanized −19.8%, mixed −24.2%, English −11.2%.
    Plain-text BPB on the frozen test sets, against each start model: sft-main costs language
    modelling on every set (Sinhala **+3.9%**, 0.5191 → 0.5391; synthetic Romanized +1.0%, mixed
    +1.7%, English +0.5%, real Romanized +0.2%), a negative result kept in the write-up. sft-gemma
    changes Sinhala by −0.5% and English by +0.3%, and improves Romanized: synthetic −20.3%, mixed
    −22.4% and the real Romanized Belebele text −17.4%, from the 15% Romanized and 10% mixed
    training copies. There is one seed per run (#74), so seed noise is not measured; the Phase 4 seed
    gaps were 0.0003-0.0007 BPB, and the smallest effect here (sft-gemma's English test set,
    +0.0024) is about three times that.

78. **GGUF export on Kaggle (notebook 05b, commit `46e5f2c`, 11 minutes on the CPU).** The Linux
    build at llama.cpp `6a1e889f` worked on the first run (GNU 13.3). All three files passed every
    check (`research/results/phase5/gguf/gguf_report.json`): f16 2.01 GB, q8_0 1.07 GB, Q4_K_M
    0.81 GB, each with 0 token-id mismatches against the Hugging Face tokenizer on 35 texts and no
    metadata problems. They are in the private repo `sfm-gemma3-1b-si-it-GGUF`. Gemma-3-1B's
    hidden size, 1,152, is not a multiple of 256, so `llama-quantize` stores 130 of the 340 tensors
    of the "Q4_K_M" file as q5_0 or q8_0 (6.4 bits per weight in its log), which is why that file
    is 0.81 GB. Greedy answers through `llama-completion` answer both capital prompts correctly in
    all three files (`කොළඹ`, `Colombo`), shorter than the Hugging Face model's full-sentence
    answers in `samples.md`; the GGUF weights are f16 or lower, not fp32, and greedy text can
    diverge. On the Romanized recipe prompt, f16 and q8_0 give the same weak, repetitive answer,
    and Q4_K_M a shorter, different one. What quantization costs is not measured beyond these
    three prompts (BACKLOG).

## Phase 6: evaluation

79. **Scope and order (approved by the owner on 2026-12-29).** All earlier evidence is BPB; Phase 6
    adds task scores. Week 1 (about 1.4 GPU hours left, the owner's estimate to confirm in Kaggle):
    zero-shot multiple-choice accuracy for the four 1B models (gemma-3-1b-pt, cpt-main, sft-gemma,
    sft-main) on Belebele `sin_Sinh`, `sin_Latn`, `eng_Latn` (control) and SinhalaMMLU; on the CPU
    (no quota): BPB on real Romanized comments (#81). Week 2: the same accuracy tests for
    Llama-3-8B, SinLlama and SinhalaGPT, and FLORES+ translation (#83). The blind human evaluation
    of the brief is left out: the owner did not take up the offer of a rating hour (BACKLOG). The
    rules were written down before any run: `research/phase6_preregistration.md`. Design:
    `docs/superpowers/specs/2026-12-29-phase6-eval-design.md`.
80. **Multiple choice is scored by log-likelihood, not by letter.** Each option is the continuation
    `" " + option` of a fixed English-label prompt; the primary metric picks the highest
    log-probability per UTF-8 byte, the secondary the highest total. Lettered options were rejected
    because 1B base models answer them at chance whatever they know, which would measure the answer
    format, not Sinhala. Four full sequences per question would cost about 2.6M tokens per model,
    about 33 minutes on a T4 at the ~1,300 tokens/s measured in Phase 4 BPB scoring, too slow for
    the week's quota; the prompt is therefore run once and its KV cache repeated for the four
    options. Every run checks this against full sequences on its first 4 questions (relative
    tolerance 0.002) and falls back to full sequences on a mismatch or an error. transformers 5.x
    renamed the cache argument from `past_key_values` to `cache`; both are supported.
81. **Real Romanized text: SwaBhasha, test-only.** The hand-collected set planned in Phase 2 was
    never collected. `deshanksuman/SwaBhasha_Transliteration_Sinhala` (`test.csv`, Apache-2.0) has
    12,123 texts typed in Romanized Sinhala by people, each with its Sinhala-script version: real
    Singlish, unlike Belebele `sin_Latn` (formal FLORES text). 6,492 pass the filters (Latin-only,
    a Sinhala version of at least 50 characters and 95% Sinhala letters, duplicates dropped). Some
    rows are formal sentences that look like Sinhala Wikipedia, which is in the training corpus, so
    every candidate's Sinhala side is scanned against the corpus train split and overlapping ones
    are dropped before the 1,000 are taken; the count is reported. The set answers part (c) of the
    research question on real text: the Romanized-share ablations (0/10/15/20%) are scored on it.
    The romanizer agreement (chrF of our romanizer against the typed text) is a diagnostic only;
    the romanizer is not changed on this test data.
82. **SinhalaMMLU: CC BY-NC-ND 4.0, easy level only.** The licence is in the dataset README, not
    the card metadata; research evaluation is allowed, so results store item ids and scores, never
    question text. Only the 14 "easy" files are public (1,734 questions scored, the 3-question
    few-shot file excluded). The paper's results cover all levels, so our numbers are not
    comparable with its table.
83. **Translation protocol.** FLORES+ devtest, 300 sentences per direction (chosen by an id hash),
    5-shot with fixed dev examples, greedy, one prompt per call, cut at the first newline,
    chrF++ with a bootstrap over sentences. Few-shot because 1B base models are not expected to follow a
    zero-shot instruction; the same prompt for the chat models, so all models see identical input.


## Phase 6 results (week 1: multiple choice for the four 1B models)

84. **Two more reference lines, added after the first run.** The pre-registered lines are chance
    (25%) and always giving the most common answer. Looking at the first results, always choosing
    the longest option (in UTF-8 bytes) scores 29.2% on SinhalaMMLU, above every model; on
    Belebele it scores 23–26%. The report now also gives the longest-option and shortest-option
    rules (`option_length_rates` in `sfm/eval/run.py`), and the chart's dotted line is the best of
    the three simple rules. These lines are labelled as added afterwards; no hypothesis is decided
    by them. The report also gives each model's share of predictions per option number: 22–28% for
    every model and test, so no model is just repeating one option number.
85. **Week-1 results** (`research/results/phase6/summary/tables.md`; 16 model × test runs on
    Kaggle, all with the cached-prompt scoring: the check against full sequences differed by at
    most 4.7e-6 relative; 28.2 minutes on two T4s). Against the pre-registered rules:
    - H1 (Belebele Sinhala script, cpt-main vs gemma-3-1b-pt): +1.6 points, 95% CI −0.8 to +4.0.
      No difference shown. All four models are above chance (31.0–33.6%).
    - H2 (Belebele Romanized): +0.6, CI −2.4 to +3.7. No difference shown; every model's interval
      contains 25%, so none is distinguishable from chance.
    - H3 (SinhalaMMLU): +2.1, CI +0.1 to +4.2, an improvement by the pre-registered rule, but a
      weak one: the lower end is near zero, there is no multiple-comparison correction, and both
      CPT models (28.4%, 28.3%) are below the longest-option rule (29.2%, #84).
    - H4 (sft-main vs sft-gemma): Sinhala script +1.3 (CI −0.8 to +3.3), Romanized −0.6 (−3.1 to
      +2.3), SinhalaMMLU +2.0 (+0.1 to +3.8). One of three improves, with the same caveat as H3.
    - H5 (Belebele English control): −3.1 points (CI −5.1 to −1.1), a loss, as allowed for in
      advance; after SFT the gap is −2.1 (−3.9 to −0.3). It agrees in direction with the English
      test-set BPB (+2.4%, #63).
    - H6–H8 wait for notebook 06a (real Romanized BPB) and week 2 (translation).
    The 29% (Sinhala) and 38% (Romanized) BPB gains of CPT (#63) do not show up as accuracy gains
    on these 4-way tests at 1B scale. This is the known risk stated in the pre-registration: the
    accuracy tests sit too close to chance to separate the models.
86. **The real Romanized set: scan every candidate (fix after the first 06a run).** The first
    Kaggle build stopped with "only 326 clean comments, need 1000": of the first 1,500 candidates
    in hash order, 1,174 (78%) share a 50-character window with the corpus train split. The code
    scanned only 1.5 × 1,000 candidates, a shortcut that assumed few overlaps; the pre-registration
    says the first 1,000 clean texts of all candidates. Every one of the 6,492 candidates is now
    scanned; at the measured rate about 1,400 are clean. If fewer than 1,000 are clean, every clean
    text is used down to 300 (fixed now, before any real Romanized score exists); below 300 the
    build fails, and the scan is written to overlap.json first either way. The overlap also shows
    what SwaBhasha is: the card has no description, and its rows are a mix of Wikipedia-style
    sentences (Sinhala Wikipedia is in our corpus) and social-media comments, not mainly comments
    as #81 and the Phase 6 docs first said. The clean set therefore leans towards comments and
    sentences that are not in our corpus. Docs now say "texts", not "comments".
87. **sacrebleu's dependencies are installed explicitly.** The notebooks install
    `requirements-dev.txt` with `--no-deps`, so on Kaggle sacrebleu was present without
    `portalocker`. Week 2 translation crashed at scoring, after the first two models had generated
    their translations (the generations were not saved), and the 06a rerun crashed at the
    romanizer agreement, after the corpus scan. sacrebleu's own dependencies are now in
    `requirements-dev.txt`, and `require_sacrebleu()` (`sfm/eval/run.py`) installs and imports it
    before any model is loaded or any corpus is scanned.
88. **Week-2 multiple-choice results** (`research/results/phase6/summary/tables.md`). Llama-3-8B
    and SinLlama run in 4-bit; their cached-prompt check differed by 0.06–0.31% relative, and the
    four runs above the 0.2% tolerance used full sequences as designed (4-bit kernels round
    differently for different batch shapes). Llama-3-8B on Belebele Sinhala took 69 minutes on the
    full path, against about 7 for SinLlama on the cached one.
    Descriptive, not pre-registered hypotheses:
    - SinLlama vs Llama-3-8B: Sinhala script +5.3 points (95% CI +2.4 to +8.2), SinhalaMMLU +7.1
      (+4.7 to +9.6), English −11.3 (−14.3 to −8.4). Sinhala continued pretraining at 8B does
      raise accuracy, unlike ours at 1B (#85), and loses much more English than ours (−3.1).
    - SinLlama is the only model above the longest-option rule on SinhalaMMLU (35.7%, CI 33.4 to
      38.0, against 29.2%).
    - cpt-main vs Llama-3-8B: Sinhala script −2.4 (−5.4 to +0.3) and SinhalaMMLU −0.2 (−2.5 to
      +2.0), no difference shown, at an eighth of the parameters; English −12.6 (−15.3 to −9.7).
      cpt-main vs SinLlama: −7.8 (−10.6 to −4.9) and −7.3 (−9.7 to −5.0).
    - SinhalaGPT (16.8M parameters) is at chance on every test.
    - Belebele Romanized: every model, the 8B ones included, has an interval that contains 25%.
      Formal text in Latin script defeats all of them.
89. **Real Romanized results (notebook 06a, commit `3474ec6`, 237.7 minutes on the Kaggle CPU).**
    All 6,492 candidates were scanned; 5,011 (77%) share a 50-character window with the corpus,
    so the set is the first 1,000 of the clean texts (short of n: 0). Our romanizer agrees with the
    typed spellings at chrF 71.47 (lowercased). Against the pre-registered rules:
    - H6 (cpt-abl-base, 15% synthetic Romanized, vs cpt-abl-ro0, 0%): real Romanized BPB −18.6%
      (BPB difference −0.639 to −0.593). Lower BPB. The seed gap is −0.2%, so it also passes #64b.
    - H7 (cpt-main vs gemma-3-1b-pt): −30.2% (−1.098 to −1.043). Lower BPB.
    Added after the run, descriptive: the adjacent steps of the Romanized share (10% → 15% −1.8%,
    15% → 20% −1.4%), cpt-main vs cpt-abl-base (100M vs 20M tokens), SFT vs its start model, and
    each model's extra total bits for the texts in Roman letters against the same texts in Sinhala
    script (`script_gap_table` and `total_nll_ratio`). On Sinhala script the Romanized share costs
    +1.7%, +2.3% and +3.4% (10%, 15%, 20% vs 0%; seed gap −0.4%). The script gap is 41% for Gemma,
    56% after CPT without Romanized data and 24% with 15%. The test texts themselves stay on the Hub
    (`sfm-results/phase6/realrom/sets`); git holds the manifest, the overlap scan and the per-text
    scores.
