# Changelog

## v2.1.0 — current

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
