# RAPPORT v2

RAPPORT is a **from-scratch, non-autoregressive decision model**. It reads a
state (context, passage, conversation, or document) plus a set of candidate
options and returns, in one forward pass:

- a **listwise choice** over the options,
- a **score** in `[0, 1]` per option,
- a **binary decision** per option slot (`noul` / risk category),
- a **calibrated confidence**.

No text is generated. No pretrained weights are used: the tokenizer, the
language-model pretraining and the supervised model are all trained here.

This repository was rebuilt from the root. The v1 marker/cosine model is gone;
it is preserved only as the `v1-final` git tag. See
[`docs/V2_ARCHITECTURE.md`](docs/V2_ARCHITECTURE.md) for the full design and the
verified root-cause table for why v1 failed.

## Architecture

```
[CLS] <task:choice> [GOAL] … [STATE] … [SEP]
      [OPT] option₁ [DEC] [OPT] option₂ [DEC] …
```

- **One bidirectional pass.** The `[DEC]` decision slot comes **after** each
  option, so its hidden state has actually read the option (Laya pattern).
- 12 pre-RMSNorm blocks, d=512, 8 heads, SwiGLU 1408, RoPE, QK-norm,
  **~49.6M params**. Option spans are **block-isolated** and share logical
  positions, so option order is not signal; a zero-initialised fusion layer
  restores the listwise comparison.
- Typed heads on `[DEC]`: listwise logit, CORAL ordinal score, binary logit.
- Risk is eight declared category names scored as independent slots with an
  asymmetric loss — no hashed category table.
- Confidence is the calibrated max option probability.

## Quickstart

```bash
python -m pip install -e .[dev]

# 1. Corpus (permissive sources only; see the table below)
python -m scripts.v2.build_corpus --out data/v2 --per-family 40000
# emits train/dev/calib/test/ood.parquet + manifest.json

# 2. Own tokenizer (byte-level BPE, 16k)
python -m scripts.v2.train_tokenizer \
  --data data/v2/train.parquet --out artifacts/v2/tokenizer --vocab-size 16384

# 3. Own MLM pretraining (random init; this is not a pretrained model)
python -m scripts.v2.pretrain_mlm \
  --data data/v2/train.parquet --tokenizer artifacts/v2/tokenizer \
  --out runs/v2/pretrain.pt --steps 20000 --batch 16 --seq 512

# 4. Multi-task fine-tune (dev-based checkpoint selection)
python -m scripts.v2.train_sft \
  --data-dir data/v2 --tokenizer artifacts/v2/tokenizer \
  --init runs/v2/pretrain.pt --out runs/v2/sft --epochs 3

# 5a. Deployable bundle
python -m scripts.v2.export --checkpoint runs/v2/sft/best.pt \
  --tokenizer artifacts/v2/tokenizer --out runs/v2/bundle \
  --calibration runs/v2/report/calibration.json

# 5b. CLI + integrity verification
python -m scripts.v2.predict --bundle runs/v2/bundle --policy
python -m scripts.v2.verify_bundle --bundle runs/v2/bundle

# 5. Held-out evaluation + calibration (fitted on calib only)
python -m scripts.v2.evaluate \
  --data-dir data/v2 --tokenizer artifacts/v2/tokenizer \
  --checkpoint runs/v2/sft/best.pt --out runs/v2/report
```

`make help` lists the same stages.

## Data sources (permissive only)

| Family | Source | License | Label |
|---|---|---|---|
| choice | `cais/mmlu` auxiliary_train | MIT | real gold option |
| preference | `Anthropic/hh-rlhf` | MIT | real chosen/rejected (full text) |
| scoring | `nvidia/HelpSteer2` | CC-BY-4.0 | real 0–4 Likert per attribute |
| probability | `copenlu/fever_gold_evidence` | CC-BY-SA-3.0 | real SUPPORTS/REFUTES |
| abstention | `rajpurkar/squad_v2` | CC-BY-SA-4.0 | real `is_impossible` |
| risk | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | CC-BY-4.0 | real category names |

Excluded by construction: AbstentionBench, Nectar, SciQ, PKU-SafeRLHF,
BeaverTails, ToxicChat, SciFact, RACE — non-commercial or unclear provenance.

The builder enforces: question appears once; no character clipping (the
encoder budget preserves the tail); options shuffled with label remap; dedup
before splitting; group-disjoint source-aware splits; no post-hoc 13-gram
quarantine; `(state, options)` cannot carry two labels; risk categories map
through one declared table.

## Reference GPU recipe (one T4, audited)

The exact run used for the first end-to-end v2 checkpoint:

```bash
# 1. MLM on the SFT layout, 2,500 steps, effective batch 64
python -m scripts.v2.pretrain_mlm --data data/v2/train.parquet \
  --tokenizer artifacts/v2/tokenizer --out runs/v2/pretrain.pt \
  --steps 2500 --batch 32 --accum 2 --seq 512 --lr 6e-4 \
  --eval-every 500 --save-every 500

# 2. SFT on a balanced 60k subset (10k per family), 2 epochs
python -m scripts.v2.train_sft --data-dir data/v2sft \
  --tokenizer artifacts/v2/tokenizer --init runs/v2/pretrain.pt \
  --out runs/v2/sft --epochs 2 --batch 32 --accum 2 --max-len 512 \
  --eval-every 250 --patience 3 --lr 2e-4 --head-lr 1e-3

# 3. Calibrated evaluation on test + OOD (calibration fitted on calib)
python -m scripts.v2.evaluate --data-dir data/v2 \
  --tokenizer artifacts/v2/tokenizer \
  --checkpoint runs/v2/sft/best.pt --out runs/v2/report
```

Checkpoints are atomic and resumable; `--resume` restores model, optimizer,
scaler and RNG state. Dev selection, early stopping and calibration splits are
separate by construction.

## Layout

```
src/v2/            production model, tokenizer, data, losses, metrics, calibration
scripts/v2/        corpus builder, tokenizer, MLM pretrain, SFT, evaluation
tests/v2/          unit tests for every v2 module
configs/v2/        recorded training recipe
docs/              architecture and root-cause analysis
```

## Status (honest)

The v2 pipeline is **implemented, audited, trained and evaluated** end to end
on one T4. The corrected corpus is **206,461 rows**: train 144,397 / dev
20,726 / calib 20,531 / test 16,790 / OOD 4,017. Labels are balanced, every
risk category has positives, **0** document groups straddle splits, and **0**
test passages overlap train (the v1 leak was 88.7% on choice and 99.2% on
abstention).

Held-out test results, v2.1 (49.6M params, from scratch):

| Family | Metric | v2.1 | Chance |
|---|---|---|---|
| probability | accuracy | **0.829** | 0.50 |
| abstention | accuracy | **0.738** | 0.50 |
| preference | accuracy | **0.644** | 0.50 |
| choice | accuracy | 0.329 | 0.25 |
| scoring | pairwise | 0.536 | 0.50 |
| risk | AUROC | 0.696 | 0.50 |

Top-label ECE is **0.012–0.018** for the four listwise families after
calibration. Probability and abstention are usable for human-in-the-loop
automation (28% and 45% auto-decision coverage at a 5% error budget);
preference is review-only (0.1% coverage). Choice, scoring and risk remain
**experimental**. **>90% overall is not achieved.**
Full numbers and next steps: [`docs/V2_FINAL_REPORT.md`](docs/V2_FINAL_REPORT.md). The
previous "0.788 accuracy" belonged to v1 and was an artifact of a data bug
(gold always in option slot 0); it has been removed with the v1 code.

Acceptance gates for a trained checkpoint are in
[`docs/V2_ARCHITECTURE.md`](docs/V2_ARCHITECTURE.md) §10: every family above its
chance floor, test ECE ≤ 0.05 with calibration fitted on dev only, and an
exported bundle that reproduces the training-time encoding exactly.
