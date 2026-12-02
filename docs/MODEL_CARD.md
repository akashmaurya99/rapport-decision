# RAPPORT v2 — model card

## Model details

| Field | Value |
|---|---|
| Name | RAPPORT v2 |
| Type | Non-autoregressive, bidirectional decision model (no text generation) |
| Parameters | 49,637,382 |
| Architecture | 12 layers, d=512, 8 heads, SwiGLU 1408, RoPE, QK-norm, block-isolated option attention, zero-init listwise fusion |
| Tokenizer | 16,384-token byte-level BPE, trained from scratch on this corpus |
| Context | 512 tokens (v2.0), 576 (v2.1 candidate) |
| Pretraining | Masked language modelling on the SFT layout, random init, ~41M tokens |
| Fine-tuning | Multi-task SFT, family-balanced, dev-selected checkpoint |
| Inputs | `(family, goal, state, options)` — text only |
| Outputs | listwise probabilities, per-option scores, per-slot binary decisions, risk flags, calibrated confidence, abstention |
| Trained on | 1× Google Colab T4 (16 GB) |
| Version | 2.0.0 (v2.1 candidate under evaluation) |

## Intended use

Use as a **bounded decision layer** inside a larger system:

- verify a claim or proposed answer (probability),
- decide whether a state answers a question (abstention),
- choose between two human-written responses (preference),
- triage uncertain cases to a human or a larger model.

It is **not** a chatbot, a generator, a general assistant, or a safety
classifier.

## Reliability policy (shipped with the bundle)

| Family | Status | Test metric | Use |
|---|---|---|---|
| probability | **supported** | accuracy 0.804 (chance 0.50), ECE 0.033 | human-in-the-loop yes/no verification |
| abstention | **supported** | accuracy 0.725 (chance 0.50), ECE 0.015 | answerability routing |
| preference | **supported** | accuracy 0.607 (chance 0.50), ECE 0.020 | pairwise ranking with review |
| choice | experimental | accuracy 0.280 (chance 0.25) | do not automate |
| scoring | experimental | pairwise 0.481 (chance 0.50) | do not rank with this head |
| risk | experimental | AUROC 0.576, macro-F1 0.152 | **never** use as a safety gate |

The CLI and `Predictor` return `reliability` and `warnings` so a weak head can
never be mistaken for a production one.

## Training data

| Family | Source | License | Label |
|---|---|---|---|
| choice | `cais/mmlu` auxiliary_train | MIT | real gold option |
| preference | `Anthropic/hh-rlhf` | MIT | real chosen/rejected |
| scoring | `nvidia/HelpSteer2` | CC-BY-4.0 | real 0–4 Likert |
| probability | `copenlu/fever_gold_evidence` | CC-BY-SA-3.0 | real SUPPORTS/REFUTES |
| abstention | `rajpurkar/squad_v2` | CC-BY-SA-4.0 | real `is_impossible` |
| risk | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | CC-BY-4.0 | real category names |

Corpus: 206,461 rows, document-disjoint 70/10/10/8/2
(train/dev/calib/test/ood), 0 groups straddling splits, 0 test passages
overlapping train.

**Licensing note:** FEVER and SQuAD 2.0 are share-alike (CC-BY-SA). A derived
training corpus may inherit share-alike obligations. This is a legal question,
not a technical one; review before commercial redistribution of the weights or
the corpus.

## Evaluation

Held-out test (16,790 rows), calibration fitted on `calib` only:

| Family | Metric | Value |
|---|---|---|
| probability | accuracy / ECE | 0.8043 / 0.0330 |
| abstention | accuracy / ECE | 0.7249 / 0.0154 |
| preference | accuracy / ECE | 0.6071 / 0.0205 |
| choice | accuracy / ECE | 0.2797 / 0.0204 |
| scoring | MAE / Spearman / pairwise | 0.2310 / 0.0442 / 0.4807 |
| risk | AUROC / macro-F1 | 0.5757 / 0.1517 |

OOD (4,017 rows) tracks in-distribution: probability 0.813, abstention 0.767,
preference 0.618, choice 0.277, scoring MAE 0.230, risk AUROC 0.591.

Selective accuracy: abstention threshold 0.881 gives 10.5% coverage at ≤5%
selective error.

## Limitations

1. **Choice is near chance** (0.280 vs 0.25). The model has not learned enough
   language/reading for passage-grounded multiple-choice ranking at this scale.
2. **Scoring is below chance** on pairwise comparison. Do not use it to rank.
3. **Risk is a weak detector** (AUROC 0.58). It must not be used as a safety
   gate, moderation filter, or compliance decision.
4. **Knowledge ceiling.** 49.6M parameters trained from scratch on one T4
   cannot match a pretrained encoder or a generative model on world knowledge.
5. **English-only** in practice (the corpus is English).
6. **Safety.** Aegis labels are conversation-level and noisy; no human-audited
   gold slice was used. Outputs are not a substitute for human review in
   high-stakes settings.

## Ethical and operational notes

- Do not use the model for medical, legal, hiring, credit, or safety-critical
  decisions without independent validation.
- Log `reliability`, `confidence`, `abstained`, and `warnings` for every call.
- Monitor ECE and abstention rate on live traffic; recalibrate on drift.
- Human review is required for every `experimental` head and every `abstain`.

## Artifacts

See [`V2_FINAL_REPORT.md`](V2_FINAL_REPORT.md) for the full run report and
[`DEPLOYMENT.md`](DEPLOYMENT.md) for the bundle contract.
