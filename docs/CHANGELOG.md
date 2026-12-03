# Changelog

## Unreleased — end-to-end hardening before the GPU run

**Evaluation integrity**
- Near-duplicate leakage: the exact-prefix split left thousands of cross-split
  near-duplicates (exact Jaccard up to 0.96; HH-RLHF prompts with and without
  the `Human:` prefix). v3 clusters rows by 5-gram MinHash (bottom-k sketch,
  16x4 bands) and assigns each whole group to one split: 112,332 groups, 8,660
  rows moved, **0 cross-split groups** on re-analysis.
- 13-gram decontamination of train against dev+calib+test+ood: **9,469 rows
  dropped (6.2%)**, **0 contaminated documents** remain.
- New tools: `scripts/v2/near_dup.py` (MinHash report) and
  `scripts/v2/decontaminate.py` (13-gram vs benchmark files or a held-out
  split), wired as `make near-dup` / `make decontaminate`.
- The MinHash sketch was sampling shingles **by position**, so variants of a long
  document looked unrelated; it now keeps a bottom-k sketch, which is
  sample-independent. Clustering uses band buckets rather than pair enumeration,
  because a 300-row template group makes 45k pairs and the cap hid leakage.

**Readiness / operations**
- `scripts/v2/preflight.py`: one command that checks the tokenizer, the corpus,
  the SFT splits, model forward/backward at 512/1024/2048, one MLM step, one SFT
  step, and bundle save/verify/load/predict. It does not train and exits
  non-zero on failure. `make preflight`.
- Makefile rewritten for v3 (auto-detects `.venv`, `CORPUS`/`SFT_DATA`/`RUNS`),
  with `data-status`, `preflight`, `distill`, `near-dup`, `decontaminate`,
  `smoke`, `pilot` and `lint` targets.
- `data_status` now gates on cross-split near-duplicate groups and prints the
  near-duplicate and decontamination reports.

**Policy honesty**
- `src/v2/policy.py`: probability is **withheld** (it was "supported" and quoted
  the invalid 0.829 accuracy). The reason now states the inverted-label defect,
  and `predict --policy` no longer advertises the head.

**Lint**
- `ruff format` applied across the repo; `ruff check` is green (E501 is delegated
  to the formatter, which cannot split long UI strings).

## Distillation data, label repair, review fixes

**P0 data defect fixed**
- `probability` labels were **inverted**: `SUPPORTS` was mapped to
  `PROBABILITY_OPTIONS[1]` ("contradicted"). Fixed in
  `scripts/v2/build_corpus.py`; all 34,216 existing probability rows are repaired
  in `data/v3` with `gold = 1 - gold`, recorded per row and in the manifest.
  The v2.1 probability metrics are invalid and are now flagged in the model card
  and final report.

**Distillation (SFT only, 0% in pretraining)**
- `src/v2/distill.py`: verified programmatic generators for probability
  (evidence-grounded sum/divisibility/primality), abstention (decisive-fact
  presence with hard negatives), choice (multi-step arithmetic with computed
  distractors) and scoring (rubric coverage). `risk` and `preference` are
  forbidden: safety labels stay human and preference has no computable truth.
- Every row is re-verified by an independent parser, deduplicated, and
  13-gram decontaminated against dev/calib/test/OOD. Carriers are excluded from
  shingling (they are shared by design, not contamination).
- `build_distill_corpus.py`: caps overall and per-family share, writes
  `train.parquet` (real + synthetic, shuffled), keeps evaluation splits real,
  and records provenance. `data/v3` = 160,441 rows, 16,044 synthetic (10.00%).
- **Schema bug fixed:** `pyarrow.Table.from_pylist` drops columns missing from
  the first row, which silently removed `synthetic`/`provenance`. Writer now
  uses an explicit schema and asserts the read-back count.
- `--teacher-jsonl` ingests real teacher decisions with agreement filtering;
  `teacher_probs` are persisted for a future soft-label loss (not used today).

**Pretraining correctness (review findings)**
- Dev/train leakage across sequence lengths: the split is now on **documents**,
  a train window must touch only train documents, and dev loss is measured on
  whole held-out documents from a fixed list (no resampling noise, no
  consumption of the training generator).
- P0 crash at the first dev eval: the dev sampler gave up after 8 rounds of
  2× draws at a 1.5% rate. Replaced with the fixed document list.
- `[DEC]`/`[CLS]`/`<task:*>` and the block-0 header were never seen in
  `--tokens-dir` pretraining. `--layout-data`/`--layout-frac` mixes in SFT-layout
  micro-batches (5% in the v3 recipe).
- Loss is now token-weighted across the 512/1024/2048 mix instead of a
  mean-of-means.
- Checkpoints record the total-step schedule and refuse a resume that would
  shift the LR curve; a finished checkpoint is no longer rewritten.
- `--verify-checksums` verifies shard digests at startup; `--long-context-frac`
  and `--layout-frac` are validated.

**SFT / inference**
- SFT resume is guarded by a stream fingerprint; `islice` uses `micro_total`
  (correct after a partial accumulation flush); torch/CUDA RNG is restored.
- `evaluate.py` accepts `--dtype` so test/calib/OOD are measured in the same
  precision as training.
- Bundles persist `max_len_by_family`; `Predictor` prefers it over the code
  constant. `--max-len` now actually overrides the per-family budget.
- Tokenizer construction rejects non-contiguous special-token ids (the MLM mask
  and padding index depend on them).

**Data tooling**
- `scripts/v2/data_status.py`: inventory + consistency gate (manifest vs
  parquet, synthetic only in train, no synthetic risk/preference, budgets).
- `data/README.md`, `docs/DISTILLATION.md`.

## Corpus v3 (1B) and the 4090 recipe

**Data**
- Corpus v3 built on Colab CPU: **1,000,000,785 tokens**, 872,650 documents,
  21 immutable `uint16` shards. Mix: FineWeb 28.5%, peS2o 15.0%, OpenWebText
  12.0%, Wikipedia 11.0%, PG19 10.0%, arXiv 6.0%, Gutenberg 6.0%, OpenWebMath
  6.0%, S2ORC 4.0%, domain 1.5%. Books 16%, academic 25%, 61.7% of sampled
  documents ≥1024 tokens.
- 1200-word chunking for books/papers (so one book is not one sample), Gutenberg
  header/footer stripping, and global 256-char-prefix dedup on top of exact dedup.
- All 21 shards verified: max token id 16383, `offset[-1] == len(array)`,
  per-shard doc/token counts match the manifest, `SHA256SUMS` written.
- Not yet done (documented, not hidden): MinHash/SimHash near-dup and 13-gram
  benchmark decontamination.

**Training**
- `src/v2/tokens_corpus.py`: memmapped shard reader with packed `seq`-token
  windows, 1-based per-document `block_ids` (no cross-document attention), and a
  deterministic hash-based train/dev split.
- `pretrain_mlm.py`: `--tokens-dir`, `--tokens-target`, `--seq-plan`,
  `--long-context-frac`, `--dtype auto|bf16|fp16|fp32`, fused AdamW, optional
  `torch.compile`.
- Exact resume: the checkpoint now stores the torch/CUDA/MPS RNG states and the
  *next* unconsumed micro-batch. Verified: resume after step 3 reproduces steps
  4-6 with a 0.0 loss difference.
- `src/v2/data.py`: per-family context budgets (probability 384, abstention 640,
  choice/preference/risk 1024, scoring 2048), applied in training, evaluation and
  inference; `FamilyBatcher` buckets rows by length so 2048 batches stop paying
  for the longest row in the batch.
- `train_sft.py`: per-family budgets from the batcher, bf16 support, fused AdamW.
- `configs/v3/train_1b.yaml`: full 1B recipe plus the 30-minute smoke-test gate.

## v2.1.0

**Model / training**
- Fine-tune on the full 144,397-row train split, 1 epoch, context 576.
- Family weighting: choice ×2.0, scoring ×1.5, risk ×1.5.
- Test accuracy improved: probability 0.804 → **0.829** *(later found invalid: the labels were inverted; see the correction above)*, abstention 0.725 →
  **0.738**, preference 0.607 → **0.644**, choice 0.280 → **0.329**, scoring
  pairwise 0.481 → **0.536**, risk AUROC 0.576 → **0.696**.

**Calibration**
- Per-family abstention thresholds replace the pooled threshold (which made a
  0.79-confidence probability call abstain).
- Per-category risk temperatures replace the single clamped scalar.
- Risk thresholds are refit on the calibrated calibration probabilities.

**Security / correctness**
- Content text is encoded with special-token matching disabled
  (`V2Tokenizer.encode_text`): user input cannot forge `[DEC]` / `[OPT]`.
- MLM mask is generated on the correct device for CUDA.
- MLM checkpoints are keyed to optimizer steps, not micro-batches.
- SFT `total_steps` accounts for gradient accumulation.

**Packaging / operations**
- Export writes `SHA256SUMS`; `from_bundle` rejects a tampered bundle.
- `scripts/v2/verify_bundle.py`: checksum + load + deterministic smoke test.
- `scripts/v2/predict.py`: JSON CLI with reliability and warnings.
- `src/v2/policy.py`: supported vs experimental heads.
- GitHub Actions CI on Python 3.11/3.12.
- Docs: README, architecture, model card, deployment, final report.

## v2.0.0 — v2 rewrite

- Removed the v1 marker/cosine model and its 28k-line tree.
- Laya-class `[DEC]` decision slot after each option.
- Block-isolated option attention, shared logical positions, zero-init fusion.
- Own 16k byte-level BPE tokenizer and own MLM pretraining (no pretrained
  weights).
- CORAL scoring head, ASL risk head.
- Document-disjoint 70/10/10/8/2 splits; `calib` and `ood` splits.
- Per-family evaluation, chance-corrected accuracy, multiclass NLL/Brier, ECE,
  selective accuracy, calibrated risk thresholds.
- v1 preserved only as the `v1-final` git tag.

## v1-final — tag

The pre-rewrite marker/cosine implementation, kept for rollback and audit. Its
reported 0.788 accuracy was an artifact of gold always sitting in option slot 0.
