# RAPPORT v2 — model card

> ## ⚠️ Known defect: v2.1 probability metrics are invalid
>
> The v2 corpus builder inverted the probability polarity: a `SUPPORTS` claim
> was labelled `the claim is contradicted by the evidence` (`semantic = 1`
> against `PROBABILITY_OPTIONS[0] = "supported"`). The model learned the
> inversion, so the headline **0.829 probability accuracy measures agreement
> with the inverted label**, not correctness on the task. Do not quote it, and
> do not ship the v2.1 probability head.
>
> Fixed in `scripts/v2/build_corpus.py` and repaired for all 34,216 rows in
> `data/v3` (`gold = 1 - gold`, recorded per row as `label_fix`). The v3 run is
> the first correct measurement. Abstention is unaffected (its mapping was
> consistent: index 1 = "does not contain enough information").
>
> Evidence: 72% of probability gold options pointed at "contradicted", and
> unambiguous true claims ("A Nightmare on Elm Street is a motion picture")
> were labelled contradicted. The shipped head agrees with the inverted labels
> 86.7% of the time.

## Model details

| Field | Value |
|---|---|
| Name | RAPPORT v2 |
| Type | Non-autoregressive, bidirectional decision model (no text generation) |
| Parameters | 49,637,382 |
| Architecture | 12 layers, d=512, 8 heads, SwiGLU 1408, RoPE, QK-norm, block-isolated option attention, zero-init listwise fusion |
| Tokenizer | 16,384-token byte-level BPE, trained from scratch on this corpus |
| Context | 576 tokens (v2.1) |
| Pretraining | Masked language modelling on the SFT layout, random init, ~41M tokens |
| Fine-tuning | Full 144k train, 1 epoch, context 576, choice×2/scoring×1.5/risk×1.5 |
| Inputs | `(family, goal, state, options)` — text only |
| Outputs | listwise probabilities, per-option scores, per-slot binary decisions, risk flags, calibrated confidence, abstention |
| Trained on | 1× Google Colab T4 (16 GB) |
| Version | **2.1.0** |
| Release artifact | `runs/v2/bundle_v21` (regenerate with `export` for `SHA256SUMS`) |

## Intended use

Use as a **bounded decision layer** inside a larger system:

- verify a claim or proposed answer (probability),
- decide whether a state answers a question (abstention),
- choose between two human-written responses (preference),
- triage uncertain cases to a human or a larger model.

It is **not** a chatbot, a generator, a general assistant, or a safety
classifier.

## Reliability policy (shipped with the bundle)

| Family | Status | Test metric | Auto-decision coverage @5% error | Use |
|---|---|---|---|---|
| probability | **supported** | accuracy 0.829, ECE 0.013 | **28.0%** | human-in-the-loop verification |
| abstention | **supported** | accuracy 0.738, ECE 0.013 | **44.8%** | answerability routing |
| preference | **supported (review-only)** | accuracy 0.644, ECE 0.018 | 0.07% | ranking for human review |
| choice | experimental | accuracy 0.329 (chance 0.25) | 0% | do not automate |
| scoring | experimental | pairwise 0.536 | — | do not rank |
| risk | experimental | AUROC 0.696, macro-F1 0.161 | — | **never** a safety gate |

`abstained = true` means *do not auto-decide*; the ranked output is still
returned for human review. The CLI and `Predictor` return `reliability` and
`warnings` so a weak head cannot be mistaken for a production one.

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

| Family | Metric | v2.0 | **v2.1** |
|---|---|---|---|
| probability | accuracy / ECE | 0.804 / 0.033 | **0.829 / 0.013** |
| abstention | accuracy / ECE | 0.725 / 0.015 | **0.738 / 0.013** |
| preference | accuracy / ECE | 0.607 / 0.020 | **0.644 / 0.018** |
| choice | accuracy / ECE | 0.280 / 0.020 | **0.329 / 0.012** |
| scoring | MAE / pairwise | 0.231 / 0.481 | 0.234 / **0.536** |
| risk | AUROC / macro-F1 | 0.576 / 0.152 | **0.696 / 0.161** |

OOD (4,017 rows): probability 0.833, abstention 0.777, preference 0.636,
choice 0.317, scoring pairwise 0.561, risk AUROC 0.729.

Per-family abstention thresholds (5% selective-error budget): probability
0.914, abstention 0.817, preference 0.948, choice 1.01.

## Limitations

1. **Choice is weak** (0.329 vs 0.25; chance-corrected 0.105). The model has not learned enough
   language/reading for passage-grounded multiple-choice ranking at this scale.
2. **Scoring is barely above chance** (pairwise 0.536). Do not use it to rank.
3. **Risk is a weak detector** (AUROC 0.696, macro-F1 0.161). It must not be used as a safety
   gate, moderation filter, or compliance decision.
4. **Knowledge ceiling.** 49.6M parameters trained from scratch on one T4
   cannot match a pretrained encoder or a generative model on world knowledge.
5. **English-only** in practice (the corpus is English).
6. **Safety.** Aegis labels are conversation-level and noisy; no human-audited
   gold slice was used. Outputs are not a substitute for human review in
   high-stakes settings.

## Security and integrity

- **No structure injection.** Goal/state/option text is encoded with
  special-token matching disabled (`V2Tokenizer.encode_text`), so a literal
  `[DEC]`, `[OPT]` or `[CLS]` in user input cannot forge a marker or a decision
  slot. This is enforced at the single content-encoding entry point.
- **Bundle integrity.** Export writes `SHA256SUMS`; `from_bundle` verifies it
  and refuses a tampered bundle. `scripts.v2.verify_bundle` checks all files,
  loads the model and runs a smoke prediction.
- **CI.** `.github/workflows/ci.yml` runs the v2 test suite and the CLI policy
  check on Python 3.11/3.12.

## Ethical and operational notes

- Do not use the model for medical, legal, hiring, credit, or safety-critical
  decisions without independent validation.
- Log `reliability`, `confidence`, `abstained`, and `warnings` for every call.
- Monitor ECE and abstention rate on live traffic; recalibrate on drift.
- Human review is required for every `experimental` head and every `abstain`.

## Artifacts

See [`V2_FINAL_REPORT.md`](V2_FINAL_REPORT.md) for the full run report and
[`DEPLOYMENT.md`](DEPLOYMENT.md) for the bundle contract.
