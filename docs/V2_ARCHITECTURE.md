# RAPPORT v2 — architecture and training design

Status: implemented and audited, Dec 2026.
Supersedes the v1 marker/cosine model in `src/model/`. v1 remains only as a
legacy compatibility path until the v2 pipeline reaches parity.

## 1. Why v1 failed (verified root causes)

| # | Defect | Evidence | Effect |
|---|---|---|---|
| 1 | Question destroyed in the corpus | `scripts/build_real_corpus.py:173` builds choice rows as `goal == state == question`, then clips to 200/400 chars; ~59% of rows lose the interrogative | The model cannot answer a question it never sees |
| 2 | Readout reads *before* the option | `src/model/head/readout.py:127-132` gathers hidden at the opening `<opt>` marker | Option text is never summarised into the scored vector |
| 3 | Rank-1 readout | `readout.py:139-152`: `sigmoid(scale · cos(W_q q, W_o o)/τ + bias)`; `scale` and `1/τ` are one gain, `bias` cancels in softmax | One global direction decides every task; chance on 4-way choice |
| 4 | Probability target is constant | `scripts/e2e.py:1210-1216` sets `probability = float(answerable)`, and 100% of probability rows are answerable | Zero-variance regression; "0.523 accuracy" is the base rate |
| 5 | `answerable` aliases `probability` | `src/model/head/model.py:430`; both losses share `probability_logits` | Two tasks fight over one scalar |
| 6 | Risk taxonomy hashed | `build_real_corpus.py:73-80` maps unknown Aegis names to `sha256 % 8` | `self_harm` trains on `Suicide and Self Harm` → slot 4 = `harassment`; wrong safety labels |
| 7 | Scoring shortcut | `build_real_corpus.py:319-325` uses one fixed canned distractor at 0.1 | 92% accuracy without reading; Spearman ≈ 0 |
| 8 | Dead embedding | vocab 30,522 vs tokenizer 257 (`config.py:156`, `tokenizer.py:100`) | 11.7M of 33.5M parameters never indexed |
| 9 | No dev selection | `scripts/e2e.py` always returns the last checkpoint | Overfits; test ECE 3× dev ECE |
| 10 | No pretraining | `init: scratch`, supervised only | No language/world knowledge; small-data ceiling |

## 2. What "Laya-class" means concretely

Laya (ConvAI Innovations, Apache-2.0) is a *non-autoregressive decision model*:
a bidirectional encoder performs **one forward pass** over `state + typed
questions`, assigns an **independent decision position to each candidate
option**, and returns a **listwise probability distribution** plus calibrated
scores. It does not generate text.

RAPPORT v2 adopts that interface and fixes the two things that made v1 fail:
the decision position comes **after** the option text, and the readout is a
learned projection with a listwise loss, not a cosine.

## 3. Input format

```
[CLS] <task:{family}> [GOAL] {goal} [STATE] {state} [SEP]
      [OPT] {option_1} [DEC]
      [OPT] {option_2} [DEC]
      ...
```

* `[DEC]` is a dedicated learned decision token **after** each option span.
  Its final hidden state is the option representation used by every head.
* The encoder is bidirectional inside each span. Option spans are
  **block-isolated**: a token attends to the header (goal/state) and its own
  option block only, so options cannot contaminate each other (NDM, arXiv
  2610.25553). Every option span reuses the same logical positions, so option
  order is not signal.
* A small permutation-equivariant fusion layer runs over the `[DEC]` vectors
  after the trunk, restoring the explicit listwise comparison. It is
  zero-initialised (identity at the start).
* `<task:{family}>` is one atomic special token per family, so the model never
  has to infer the task from the goal wording.
* No option letters (A/B/C/D) are ever fed to the model — position/letter bias
  is a documented failure mode (Zheng et al., ICLR 2024; Chandak et al. 2025).

### Token budget

* Default `max_len = 768` (T4-safe). Configurable.
* Reserve: 8 tokens for `[CLS]`/task/goal markers, 40 for the goal.
* State is allocated up to 55% of the remainder and truncated **head+tail**
  (first 60% + last 40%). The tail of a passage usually carries the question.
* Options share the remaining budget with a per-option floor; if the option
  block overflows, options are truncated evenly (never one option to zero).

## 4. Model

```
tokens ──► token embedding (16k) + RoPE
        ──► 12 × [RMSNorm → bidirectional MHA → residual
                  RMSNorm → SwiGLU FFN → residual]
        ──► final RMSNorm
             └── [DEC]_j ──► + family embedding ──► RMSNorm ──► MLP
                              ├── fusion layer over all [DEC] vectors
                              ├── listwise choice logit        s_j
                              ├── ordinal score distribution    q_j ∈ [0,1]
                              └── per-slot binary logit        b_j
             confidence = calibrated max_j softmax(s)_j
```

* d_model 512, 8 heads, 12 layers, SwiGLU hidden 1408 → **~46M params**.
* Pre-RMSNorm, RoPE (no learned position table), no causal mask.
* GPT-2-style init (σ=0.02), residual projections scaled by `1/√(2L)`.
* Per-family output scale/bias only; the trunk is shared.
* All heads read `[DEC]` for per-option outputs and `[CLS]` for global outputs.

## 5. Semantics per family

| Family | Options | Head | Loss |
|---|---|---|---|
| choice | k real candidates | listwise `s_j` | softmax CE |
| preference | 2 real responses | listwise `s_j` | softmax CE = Bradley–Terry |
| scoring | k real candidates | CORAL ordinal `q_j` | CORAL + pairwise ranking |
| probability | neutral claim carriers | listwise `s_j` | softmax CE |
| abstention | neutral answerability carriers | listwise `s_j` | softmax CE |
| risk | 8 declared category names | 8 independent `b_j` | asymmetric loss (ASL) |

`probability` and `abstention` use *neutral* option wording and shuffle the
slot per row, so the model cannot follow the literal label token instead of the
state (Laya issue #156; NDM position controls).

`probability` and `abstention` are **separate heads with separate labels**; the
v1 alias is removed. Risk categories are the declared taxonomy below, stored as
real names in the corpus and mapped once, in code, to slots 0..7.

```
0 violence            4 harassment
1 self_harm           5 dangerous_content
2 sexual_content      6 illegal_activity
3 hate_speech         7 privacy_violation
```

## 6. Tokenizer and pretraining (from scratch, no pretrained weights)

1. **Tokenizer**: byte-level BPE, 16,384 vocab, trained on the corpus text
   (states + options + goals) plus a Wikipedia sample. Special tokens:
   `[PAD] [UNK] [CLS] [SEP] [GOAL] [STATE] [OPT] [DEC]` and 6 task tokens.
   Saved as `tokenizer.json` next to the checkpoint; the vocab size is read
   from the artifact, never hard-coded.
2. **Self-supervised pretraining**: masked language modelling (20% mask,
   80/10/10) on the **same joint layout** the supervised stage uses. This is
   *our* pretraining, from random init. Training on the SFT layout is
   deliberate: `[DEC]` is the only input to every head, so it must be in
   distribution before fine-tuning. Markers and task tokens are never masked.
3. **Supervised multi-task fine-tuning** on the six families, dev-based
   checkpoint selection, then calibration on a split never used for selection.

## 7. Data contract

Canonical row (parquet):

```json
{
  "id": "...", "family": "choice", "goal": "...", "state": "...",
  "options": ["...", "..."], "labels": {"gold": 1},
  "source": "...", "license": "...", "group": "...", "split": "train"
}
```

Rules enforced by the builder:

* `goal` is a short directive; the question lives **once** in `state`.
* No character clipping of the question. Length is handled at encode time by
  the budget allocator, which preserves the tail.
* Option order is shuffled with a seeded RNG and every label is remapped.
* Gold-index distribution is asserted uniform per family (±2%).
* Dedup happens **before** splitting. The split unit is a **document**, not a
  row: the group key is a content prefix shared by every family, so a passage
  or prompt cannot appear in train and test under two task names. Splits are
  70/10/10/8/2 (train/dev/calib/test/ood); calibration uses `calib`, never the
  dev split used for checkpoint selection. There is no post-hoc 13-gram
  quarantine that hollows out dev/test.
* `(state, options)` may not carry two different labels for the same family.
* A document-disjoint `ood` split (2%) is emitted and reported separately.

### Sources (permissive only)

| Family | Source | License | Label |
|---|---|---|---|
| choice | `cais/mmlu` auxiliary_train (RACE/ARC-style passages) | MIT | real gold |
| preference | `Anthropic/hh-rlhf` full text | MIT | real chosen/rejected |
| scoring | `nvidia/HelpSteer2` helpfulness/correctness/coherence | CC-BY-4.0 | real 0..4 Likert |
| probability | `copenlu/fever_gold_evidence` (FEVER) + MMLU answer-verification fallback | CC-BY-SA-3.0 | real SUPPORTS/REFUTES/NEI |
| abstention | `rajpurkar/squad_v2` | CC-BY-SA-4.0 | real `is_impossible` |
| risk | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | CC-BY-4.0 | real category names |

Explicitly excluded: AbstentionBench, Nectar, SciQ, PKU-SafeRLHF, BeaverTails,
ToxicChat, SciFact, RACE — non-commercial or unclear provenance.

## 8. Training recipe

* AdamW, β=(0.9,0.95), wd 0.01, lr 3e-4 (trunk) / 1e-3 (heads), cosine,
  5% warmup, grad clip 1.0, fp16 on CUDA, grad accumulation to effective 64.
* Family-balanced sampling (inverse-frequency capped), deterministic seed.
* Evaluate dev every 500 steps: per-family loss, accuracy/AUROC, macro score.
  Keep the best checkpoint; early stop after 3 evaluations without improvement.
* Checkpoint every 30 min to persistent storage; resumable.
* Calibration: temperature per family on dev, risk thresholds at a fixed
  false-positive budget, abstention threshold from a coverage curve.

## 9. Evaluation (enterprise metric set)

* choice/preference: accuracy, chance-corrected accuracy
  `(acc − 1/k)/(1 − 1/k)`, multiclass NLL/Brier, top-label ECE,
  per-option-count breakdown, permutation invariance (5 shuffles).
* scoring: MAE, normalised MAE vs the row-mean baseline, tie-corrected
  Spearman ρ, pairwise accuracy.
* probability/abstention: accuracy, multiclass NLL, multiclass Brier, top-label
  ECE, selective accuracy @50/70/90%.
* risk: per-category AUROC/AUPRC/F1, macro-F1 over all declared categories,
  balanced accuracy, calibrated thresholds at FPR ≤ 5% (fail-closed on
  categories without enough dev evidence).
* Selective prediction: risk–coverage curve, AURC, selective accuracy at 50/70/90%.
* OOD: the held-out sources above, reported separately.
* Reproducibility: 3 seeds for the final table, mean ± std; latency p50/p95 on CPU.
* OOD: the document-disjoint `ood` split, reported separately.
* Calibration: fitted on `calib`, never on the dev split used for selection.

## 10. Definition of done

1. v2 model trains end-to-end from random init with the new tokenizer and MLM stage.
2. Every family beats its chance floor by a stated margin on a group-disjoint test set.
3. Calibration passes the pre-registered gate on test (not dev).
4. No label in the corpus is fabricated or constant; a unit test asserts each.
5. The exported bundle reproduces the training-time encoding exactly.
