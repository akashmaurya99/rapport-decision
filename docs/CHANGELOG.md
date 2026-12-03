# Changelog

## Unreleased — corpus v3 (1B) and the 4090 recipe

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
- Test accuracy improved: probability 0.804 → **0.829**, abstention 0.725 →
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
