# RAPPORT v2 — final run report

Current version: **v2.1** (improved fine-tune). Baseline: v2.0.
Hardware: 1× Google Colab T4 (16 GB). No pretrained weights.
Code: `a8d3d18` (hardened). Model: 49,637,382 parameters, from scratch.
Release artifact: `runs/v2/bundle_v21` (regenerate with `export` to attach `SHA256SUMS`).

## What ran

| Stage | v2.0 | v2.1 |
|---|---|---|
| Tokenizer | 16k BPE from scratch | same |
| MLM pretraining | 2,500 micro-batches (~41M tokens), loss 3.56 | same checkpoint |
| SFT data | 60k balanced subset | **full 144,397 train**, 1 epoch |
| SFT context | 512 | **576** |
| Loss weighting | equal | **choice ×2.0, scoring ×1.5, risk ×1.5** |
| Checkpoint selection | dev macro score | dev macro score, best 0.3466 |
| Calibration | pooled abstention threshold | **per-family thresholds** |
| Export | bundle | `bundle_v21` |

## Test results (16,790 held-out rows)

| Family | Metric | v2.0 | **v2.1** | Chance |
|---|---|---|---|---|
| probability | accuracy | 0.8043 | **0.8288** | 0.50 |
| probability | ECE (calibrated) | 0.0330 | **0.0131** | — |
| abstention | accuracy | 0.7249 | **0.7384** | 0.50 |
| abstention | ECE (calibrated) | 0.0154 | **0.0133** | — |
| preference | accuracy | 0.6071 | **0.6444** | 0.50 |
| preference | ECE (calibrated) | 0.0205 | **0.0181** | — |
| choice | accuracy | 0.2797 | **0.3289** | 0.25 |
| choice | chance-corrected | 0.0396 | **0.1053** | 0 |
| scoring | pairwise | 0.4807 | **0.5361** | 0.50 |
| scoring | Spearman | 0.0442 | **0.1362** | 0 |
| scoring | MAE | 0.2310 | 0.2336 | — |
| risk | AUROC macro | 0.5757 | **0.6956** | 0.50 |
| risk | macro-F1 | 0.1517 | **0.1612** | — |

Every family is now above its chance floor on test. The weak families improved
the most: choice +4.9 points, scoring pairwise +5.5, risk AUROC +12.0.

## Calibration and selective prediction (v2.1)

> **Correction (post-hoc):** the probability numbers in this report
> (0.8288 accuracy, OOD 0.8328, "supported") were computed against **inverted
> labels** — a `SUPPORTS` claim was labelled "contradicted". The model learned
> the inversion, so these numbers measure agreement with the defect, not task
> accuracy. They must not be quoted. The defect is fixed at the source and
> repaired in `data/v3`; the v3 run is the first valid measurement. Abstention,
> choice, preference, scoring and risk were not affected.

Per-family temperatures: choice 1.72, preference 1.38, probability 1.17,
abstention 2.08. Top-label ECE after calibration: **0.012–0.018**.

Per-family abstention thresholds at a strict ≤5% selective error:

| Family | Threshold | Auto-decision coverage |
|---|---|---|
| probability | 0.914 | **28.0%** |
| abstention | 0.817 | **44.8%** |
| preference | 0.948 | **0.07%** (review-only) |
| choice | 1.01 | 0% (always review) |

`abstained = true` means *do not auto-decide*; the ranked output is still
returned for human review. Preference is therefore a decision-support head, not
an autonomous one.

Risk calibration still fails (binary temperature hits the 5.0 clamp); risk
remains **experimental** and must never be an automated safety gate.

## OOD (document-disjoint, 4,017 rows)

| Family | Metric | v2.1 |
|---|---|---|
| probability | accuracy | 0.8328 |
| abstention | accuracy | 0.7773 |
| preference | accuracy | 0.6360 |
| choice | accuracy | 0.3166 |
| scoring | pairwise | 0.5606 |
| risk | AUROC | 0.7294 |

OOD tracks in-distribution; the remaining gap is capability, not distribution
shift.

## Acceptance gates

| Gate | Result |
|---|---|
| Every family above chance | **PASS** (choice 0.329, scoring 0.536, risk balanced 0.537) |
| Listwise ECE ≤ 0.05 after calibration | **PASS** (0.012–0.018) |
| Risk thresholds fail-closed | **PASS** (per-category thresholds fitted) |
| Export reproduces training encoding | **PASS** |
| No fabricated / constant labels | **PASS** |
| Enterprise-ready choice/scoring/risk | **FAIL** — still weak |

## Verdict

**v2.1 is a materially better model, but the supported scope is unchanged.**

- **Supported (decision support):** abstention (0.738), preference (0.644,
  review-only). Probability is **withheld**: its 0.829 measured agreement with
  the inverted label mapping, not accuracy.
- **Experimental:** choice (0.329), scoring (pairwise 0.536), risk (AUROC 0.696,
  macro-F1 0.161). Do not automate.
- **>90% overall: not achieved.** A 49.6M model trained from scratch on ~41M
  pretraining tokens + 144k SFT rows on one T4 is the binding constraint.

## Artifacts

```
runs/v2/pretrain.pt                 MLM (loss 3.56)
runs/v2/sft_v21/best.pt             v2.1 dev-selected checkpoint (score 0.3466)
runs/v2/report_v21/report.json     final test metrics + per-family thresholds
runs/v2/report_v21/ood_report.json OOD metrics
runs/v2/report_v21/calibration.json
runs/v2/bundle_v21/                release bundle (weights, tokenizer, calibration, policy; export adds SHA256SUMS)
```

## Post-v2.1 hardening (no retraining required)

Root fixes applied after the v2.1 metrics were measured:

1. **Structure-injection vulnerability** — content text is now encoded with
   special-token matching disabled; a `[DEC]` in user input is ordinary text.
2. **Risk calibration model** — per-category temperatures replace the single
   clamped scalar; thresholds are refit on the calibrated probabilities. This
   is a calibration fix, not a capability fix: risk remains experimental.
3. **Bundle integrity** — `SHA256SUMS` is written on export and verified on
   load; a tampered bundle is rejected. `verify_bundle` checks and smoke-tests.
4. **Per-family abstention thresholds** — the pooled threshold is gone.
5. **Document identity** — corpus grouping uses full-document text (2048
   chars), not a 400-char prefix, for the next corpus generation.
6. **CI** — unit tests + CLI policy check on Python 3.11/3.12.

These do not change the v2.1 accuracy numbers; they close correctness,
security and deployment gaps. Re-run `evaluate` + `export` to emit the new
calibration (risk temperatures) into a bundle.

## What would move the needle further

1. **3–5× more MLM** (only ~41M tokens so far). Choice is the clearest beneficiary.
2. **Choice-specific longer context** (768–1024) instead of 576.
3. **More scoring supervision** (multiple real responses per prompt, per-attribute).
4. **More balanced risk positives** and a human-audited safety slice.
5. **Capacity/compute.** If >90% is a hard requirement, this model class on one
   T4 cannot reach it; that needs a larger model and far more training (or a
   matched pretrained encoder, which this project deliberately avoids).
