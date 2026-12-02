# RAPPORT v2 — final run report

Run: `final-run` on one Colab T4 (16 GB), Dec 2026.
Code: `7786f68` (audited v2). Corpus: 206,461 rows, document-disjoint splits.
Model: 49,637,382 parameters, trained from scratch (own tokenizer + own MLM).

## Artifacts

| Artifact | Path |
|---|---|
| MLM checkpoint | `runs/v2/pretrain.pt` (2,500 optimizer steps, final loss 3.56) |
| SFT best checkpoint | `runs/v2/sft/best.pt` (dev-selected, step 1000) |
| Test + OOD report | `runs/v2/report/report.json`, `ood_report.json` |
| Calibration map | `runs/v2/report/calibration.json` |
| Deployable bundle | `runs/v2/bundle/` (safetensors + tokenizer + calibration) |

## Test results (16,790 held-out rows)

| Family | Metric | Value | Chance / baseline |
|---|---|---|---|
| choice | accuracy | **0.2797** | 0.25 |
| choice | chance-corrected | 0.0396 | 0 |
| preference | accuracy | **0.6071** | 0.50 |
| preference | chance-corrected | 0.2143 | 0 |
| probability | accuracy | **0.8043** | 0.50 |
| probability | chance-corrected | 0.6086 | 0 |
| abstention | accuracy | **0.7249** | 0.50 |
| abstention | chance-corrected | 0.4498 | 0 |
| scoring | MAE | **0.2310** | row-mean ≈ 0.238 |
| scoring | normalized MAE | 0.0303 | 0 |
| scoring | Spearman | 0.0442 | 0 |
| scoring | pairwise accuracy | **0.4807** | 0.50 |
| risk | AUROC macro | **0.5757** | 0.50 |
| risk | AP macro | 0.1146 | base rate |
| risk | macro-F1 @0.5 | 0.1517 | — |
| risk | balanced accuracy | 0.5000 | 0.50 |

### Calibration (fitted on `calib`, measured on test)

| Family | ECE before | ECE after | Temperature |
|---|---|---|---|
| choice | 0.0324 | **0.0204** | 2.10 |
| preference | 0.0397 | **0.0205** | 1.55 |
| probability | 0.0286 | **0.0330** | 1.08 |
| abstention | 0.0395 | **0.0154** | 0.77 |

Top-label ECE ≤ 0.05 holds for all four listwise families. Risk binary
temperature hit the 5.0 clamp; risk calibration is **not** acceptable.

Selective prediction: abstention threshold 0.881, coverage at ≤5% selective
error = **10.5%**. That is a low coverage; the confidence ranking is weak.

## OOD results (document-disjoint, 4,017 rows)

| Family | Metric | Value |
|---|---|---|
| choice | accuracy | 0.2768 |
| preference | accuracy | 0.6184 |
| probability | accuracy | 0.8125 |
| abstention | accuracy | 0.7674 |
| scoring | MAE | 0.2298 |
| risk | AUROC macro | 0.5908 |

OOD tracks in-distribution closely (no major drop), so the corpus split is not
hiding distribution-shift failure. The weakness is capability, not shift.

## Acceptance gates

| Gate | Result |
|---|---|
| Every family above chance on test | **FAIL** — choice 0.2797 vs 0.25 is marginal; scoring pairwise 0.4807 is below chance; risk balanced accuracy 0.5 is chance |
| Test ECE ≤ 0.05 (listwise) | **PASS** (0.015–0.033) |
| Risk thresholds fail-closed | **PASS** (calibrated thresholds 0.831–0.836; F1 at thresholds 0.076) |
| Exported bundle reproduces encoding | **PASS** (bundle loads; deterministic smoke prediction) |
| No fabricated / constant labels | **PASS** (corpus audit + tests) |

## Verdict

**The pipeline works; the model is only partially useful.**

- **Usable now:** calibrated binary decisions — `probability` (0.80),
  `abstention` (0.72), and `preference` (0.61). These are real, above-chance,
  calibrated signals and can drive a human-in-the-loop routing layer.
- **Not usable:** `choice` (0.28 vs 0.25), `scoring` (pairwise 0.48), `risk`
  (AUROC 0.58, macro-F1 0.15). These families need more capability, not a
  threshold tweak.
- **>90% overall is not achieved and is not realistic** for a 49.6M model
  trained from scratch on 41M pretraining tokens + 60k SFT rows on one T4.
  The v1 "0.788" number was a data artifact and is gone.

## Why the remaining families are weak

1. **Choice** is passage-grounded reading comprehension (MMLU auxiliary_train
   is RACE/ARC-style). A 49.6M encoder with ~1.3 epochs of MLM has not learned
   enough language/reading to rank four options reliably. It beats chance by
   only ~3 points.
2. **Scoring** is a 5-level ordinal task with only ~12.7k train rows. CORAL
   removed the regression-to-the-mean failure mode, but the signal is still
   below pairwise chance on test.
3. **Risk** is 8-label multi-label safety with ~2.3k positives in dev and a
   long-tail taxonomy. AUROC 0.58 is a weak detector and should not be shipped
   as a safety gate.

## What would move the needle

1. **More from-scratch pretraining.** 41M tokens is ~1.3 epochs of the corpus.
   A 3–5× larger MLM budget (plus Wikipedia/Books) is the cheapest real gain
   for choice.
2. **Longer context for choice.** Test truncation still occurs at 512; a
   per-family 768/1024 budget for choice would preserve more of the passage.
3. **Scoring data.** More real responses per prompt and per-attribute targets;
   pairwise/listwise supervision rather than a two-response contrast.
4. **Risk data.** More balanced positives per category and a human-audited
   gold slice; do not ship the current detector.
5. **Capacity.** If the target is genuinely >90%, a 49M from-scratch model on
   one T4 is the bottleneck; that requires a larger model and substantially
   more compute/data (or a matched pretrained encoder, which this project
   deliberately does not use).
