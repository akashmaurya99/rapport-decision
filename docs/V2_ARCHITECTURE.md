# RAPPORT v2 — architecture and implementation

Status: **implemented, audited, trained and evaluated** (Dec 2026).
Release: **v2.1**. Model: 49,637,382 parameters, from scratch (no pretrained
weights). This document describes what the code actually does; it is not a
proposal.

---

## 1. Why v1 failed (verified root causes)

v1 is removed; the table is kept so the redesign is auditable.

| # | Defect | Effect |
|---|---|---|
| 1 | Choice rows set `goal == state == question`, clipped to 200/400 chars | ~59% of rows lost the interrogative; chance-level choice |
| 2 | Readout gathered the hidden state at the opening `<opt>` marker | The option text was never summarised into the scored vector |
| 3 | Rank-1 cosine readout; `scale`/`1/τ` one gain and `bias` cancels in softmax | One global direction decided every task |
| 4 | Probability target constant (`answerable=True` for 100% of rows) | Zero-variance head; "accuracy" was the base rate |
| 5 | `answerable` aliased `probability`, sharing logits | Two tasks fought over one scalar |
| 6 | Risk names hashed with `sha256 % 8` | `self_harm` trained on the wrong slot |
| 7 | Scoring used one fixed canned distractor at 0.1 | 92% shortcut without reading |
| 8 | Embedding 30,522 rows vs tokenizer vocab 257 | 35% of parameters dead |
| 9 | No dev selection; last checkpoint always used | Test ECE 3× dev ECE |
| 10 | No pretraining | No language/reading ability |

Every one of these is fixed in v2. The old code is the `v1-final` git tag.

---

## 2. Interface

Input: `(family, goal, state, options)` — text only.
Output: a typed decision, never generated text.

```
[CLS] <task:{family}> [GOAL] {goal} [STATE] {state} [SEP]
      [OPT] {option_1} [DEC]
      [OPT] {option_2} [DEC]
      ...
```

- `[DEC]` is a learned decision token **after** each option span. Its final
  hidden state is the option representation used by every head.
- `<task:{family}>` is one atomic special token per family.
- No option letters (A/B/C/D) are fed to the model.

### Token budget

- `V2Config.max_len` defaults to **768**; the reference v2.1 run used **576**.
- Allocation is **two-pass**: options are allocated first (up to 65% of the
  available budget, with a per-option floor), then the state receives the
  remainder. This is what removed the v1 truncation bug (v1 reserved 55% for
  the state before looking at options and truncated 38% of choice passages).
- State and options are truncated **head+tail** (60% head / 40% tail), so the
  question or decisive conclusion survives.
- `encode_row` guarantees `len(input_ids) <= max_len`.

---

## 3. Model

```
tokens ──► embedding (16k) + RoPE
        ──► 12 × [RMSNorm → block-isolated MHA → residual
                  RMSNorm → SwiGLU FFN → residual]
        ──► final RMSNorm
             └── [DEC]_j ──► + family embedding ──► RMSNorm ──► MLP
                              ├── zero-init fusion over all [DEC] vectors
                              ├── listwise choice logit
                              ├── CORAL ordinal score distribution
                              └── per-slot binary logit
             confidence = calibrated max softmax(choice logits)
```

| Component | Value |
|---|---|
| Parameters | **49,637,382** |
| Layers / width / heads | 12 / 512 / 8 |
| FFN | SwiGLU, hidden 1408 |
| Position | RoPE (no learned table), shared logical positions per option span |
| Norm | pre-RMSNorm; QK-norm on every head |
| Attention | bidirectional; a token attends to header block (id 0) and its own option block only |
| Fusion | one transformer layer over the `[DEC]` vectors, `out_proj` zero-initialised |
| Init | GPT-2-style σ=0.02; residual projections scaled by `1/√(2L)` |

**Why block-isolated attention + shared positions:** options cannot contaminate
each other and option order is not signal (NDM, arXiv 2610.25553). The fusion
layer then compares options explicitly, so listwise information is not lost.

There is **no separate confidence MLP**: v1 had a 527k-parameter head that was
never supervised. Confidence is the calibrated maximum option probability.

`[DEC]` is in-distribution at SFT start (pretraining uses the same layout) but
it is not itself a masked MLM target. Adding a contrastive/swap objective at
`[DEC]` is a roadmap item, not an implemented feature.

---

## 4. Heads and losses

| Family | Options | Head | Loss |
|---|---|---|---|
| choice | k real candidates | listwise logit | softmax CE |
| preference | 2 real responses | listwise logit | softmax CE (= Bradley–Terry at k=2) |
| scoring | k real candidates | CORAL ordinal | CORAL + pairwise ranking |
| probability | neutral claim carriers | listwise logit | softmax CE |
| abstention | neutral answerability carriers | listwise logit | softmax CE |
| risk | 8 declared categories | 8 binary logits | asymmetric loss (ASL) |

- **CORAL** avoids regression-to-the-mean on the five-level scoring target.
- **ASL** handles the long-tailed multi-label risk head.
- **Neutral carriers** (`"the claim is supported..."` vs `"the claim is
  contradicted..."`) and a shuffled slot stop the model from following the
  literal `true`/`false` label token instead of the state.
- Padding is always excluded by a finite-logit mask; padded slots cannot
  produce NaN or dilute a per-row normalizer.

Declared risk taxonomy (one table, no hashing):

```
0 violence            4 harassment
1 self_harm           5 dangerous_content
2 sexual_content      6 illegal_activity
3 hate_speech         7 privacy_violation
```

---

## 5. Tokenizer (from scratch)

- Byte-level BPE, **16,384** vocab, trained on the project corpus.
- Special tokens: `[PAD] [UNK] [CLS] [SEP] [MASK] [GOAL] [STATE] [OPT] [DEC]`
  plus one `<task:{family}>` per family.
- `[PAD]` is id 0; the vocab size is read from the artifact, never hard-coded.
- **Structure/content separation.** `encode_text()` encodes untrusted content
  with special-token matching disabled (same BPE model and decoder, no added
  tokens). A literal `[DEC]` or `[OPT]` in user text becomes ordinary tokens and
  cannot forge a marker or decision slot. `encode()` still matches specials and
  is used only for trusted structure and tests.

---

## 6. Pretraining (from scratch)

- Objective: masked language modelling, **20%** mask, 80/10/10 replacement.
- **Same joint layout as SFT** (`[CLS] <task> [GOAL] [STATE] [OPT] ... [DEC]`),
  so special tokens and `[DEC]` are in-distribution before fine-tuning.
- Markers, `[DEC]` and task tokens are **never masked**; only content tokens are.
- Reference run: 2,500 micro-batches at batch 32 × accum 2 (= 1,250 optimizer
  steps, ~41M tokens), final loss **3.56**.
- Loss is computed only on masked positions (not all 512 positions), which is
  both correct and much faster.
- `--steps` counts **optimizer steps**; checkpoints are atomic and resumable
  (model, optimizer, scaler, generator state).

---

## 6.1 Pretraining at scale: corpus v3 (1B tokens) and the sharded loader

The 1B corpus is a **flat, pre-tokenised stream**, not a table of rows.
`scripts/v2/build_pretrain_corpus.py` writes immutable `uint16` shards of 50M
tokens, `[SEP]` between documents, and a `docs_*.npy` array of cumulative
document ends. Tokenisation therefore happens once, on CPU, and the GPU loop is
pure matmul.

`src/v2/tokens_corpus.py` reads that layout:

- **Packing, not padding.** A sample is a contiguous `seq`-token window, so
  every position carries a real token. At 2048 that is roughly a third more
  useful tokens per step than one-document-per-row with padding.
- **Block isolation.** `block_ids` are 1-based per document *inside* the window.
  Block 0 is never used in pretraining, so no document shares a "header" and no
  document attends to another; packing does not leak across documents.
- **Document-level split.** `split_of_doc` is a pure hash of the *document*
  index. Splitting by window id is wrong when the length changes: a 2048-token
  dev window is four 512-token windows, ~94% of which would also be training
  windows. A training window is used only if every document it touches is a
  train document (~1.5% of windows are dropped), and dev loss is measured on
  whole held-out documents, padded, from one fixed list sampled at startup.
- **Length schedule.** `--seq-plan "512:0.35,1024:0.25,2048:0.40"` draws the
  window length per micro-batch, and the last `--long-context-frac` of the run is
  pinned to the longest length so the 2048 bucket is trained, not just visited.
- **Token budget instead of step count.** `--tokens-target` derives the steps
  from tokens/step, which is how a 1B-token run is actually specified.
- **Layout mix.** The raw stream has no `[CLS]`, `[GOAL]`, `[STATE]`, `[OPT]`,
  `[DEC]` or `<task:*>` tokens and never exercises the block-0 header, so a
  `--layout-frac` share of micro-batches is encoded from SFT rows on the fly.
  Without it, the decision slots and the header attention pattern are unseen
  until SFT. The 1B recipe uses 5%.
- **Token-weighted accumulation.** A 512-token micro-batch used to carry the
  same weight as a 2048-token one (mean-of-means). Each micro-batch is now
  scaled by `seq / (avg_seq * accum)`, restoring a per-token mean.
- **Exact resume.** The checkpoint stores the sampler generator, the global
  torch/CUDA/MPS RNG states, the schedule it was written for, and the *next
  unconsumed* micro-batch cursor. Dev loss draws from a fixed document list and
  no longer consumes the training generator, so eval frequency cannot change the
  training stream. Verified: a run interrupted after step 3 reproduces steps 4-6
  with a maximum loss difference of `0.0`, and identical dev losses.

### Corpus v3 composition (1,000,000,785 tokens, 872,650 documents, 21 shards)

| Source | Tokens | Share | License |
|---|---:|---:|---|
| FineWeb-Edu `sample-100BT` | 284.5M | 28.5% | ODC-BY-1.0 |
| peS2o (documents ≥2048 tokens) | 150.0M | 15.0% | ODC-BY (inherited) |
| OpenWebText | 120.0M | 12.0% | CC0-1.0 |
| Wikipedia `20231101.en` | 110.0M | 11.0% | CC-BY-SA-4.0 |
| PG19 books | 100.1M | 10.0% | Apache-2.0 |
| Dolma arXiv | 60.0M | 6.0% | ODC-BY |
| Project Gutenberg | 60.1M | 6.0% | MIT |
| OpenWebMath | 60.0M | 6.0% | ODC-BY |
| S2ORC full | 40.0M | 4.0% | ODC-BY |
| RAPPORT v3 domain text | 15.3M | 1.5% | project |

Books 16.0%, academic 25.0%, web/reference 51.5%, domain 1.5%. A 2,520-document
sample is **61.7% ≥1024 tokens** (p50/p90/p99 = 1,551/2,049/2,049), which is
what makes the 2048 bucket meaningful.

**Honest limitations of corpus v3** (also in the corpus card on Drive):

1. **No MinHash/SimHash near-duplicate pass.** FineWeb and Wikipedia are
   upstream-deduped; PG19, Gutenberg, OpenWebText and the academic mirrors are
   not. Exact and 256-char-prefix dedup only. Train ~1 epoch, not 4.
2. **No 13-gram benchmark decontamination.** Benchmark numbers from this run
   cannot be called contamination-free.
3. **Academic mirrors overlap** (peS2o ≈ S2ORC ≈ Dolma-arXiv are largely the same
   papers), so the effective unique academic share is below 25%.
4. **Domain share is 1.5%**, not the 20-25% a decision model wants; the v3 text
   does not yield 200M unique tokens. Behaviour comes from SFT.

---

## 7. Data contract and splits

Canonical row:

```json
{
  "id": "...", "family": "choice", "goal": "...", "state": "...",
  "options": ["...", "..."], "labels": {"gold": 1},
  "source": "...", "license": "...", "group": "...", "split": "train"
}
```

Enforced by `scripts/v2/build_corpus.py`:

- question appears **once**, in `state`; `goal` is a short directive;
- no character clipping; the budget allocator preserves the tail;
- options shuffled with seeded RNG and every label remapped;
- dedup **before** split;
- split unit is a **document**, identified by normalized text (2048 chars), not
  a row or a short prefix; the same group key is used across families;
- splits: **70% train / 10% dev / 10% calib / 8% test / 2% ood**, group-disjoint;
- calibration uses `calib`, never the dev split used for checkpoint selection;
- `(state, options)` cannot carry two labels;
- risk uses real category names and one declared mapping; unknown categories are
  dropped and counted, never hashed;
- `manifest.json` records counts, balances, risk positives and integrity checks.

Reference corpus: **206,461 rows** — train 144,397 / dev 20,726 / calib 20,531 /
test 16,790 / OOD 4,017. Zero document groups straddle splits; zero test
passages overlap train.

**v3 re-split (near-duplicate safe):** the same 206,461 rows, clustered by
5-gram MinHash so that a near-duplicate cannot straddle a split (the exact-prefix
key left thousands of cross-split near-duplicates, up to 0.96 Jaccard), then
dropping train rows that share a 13-gram with an evaluation split (9,469 rows).
Result: train 158,713 / dev 18,513 / calib 17,873 / test 14,363 / OOD 3,401, with
**0 cross-split groups** and **0 contaminated documents**. v3 metrics are
measured on these sets.

Sources: `cais/mmlu` auxiliary_train, `Anthropic/hh-rlhf`,
`nvidia/HelpSteer2`, `copenlu/fever_gold_evidence`, `rajpurkar/squad_v2`,
`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`. FEVER and SQuAD 2.0 are
CC-BY-SA; review share-alike obligations before commercial redistribution.

---

## 8. Training

Reference recipes (one T4):

| Stage | v2.0 | v2.1 |
|---|---|---|
| MLM | 2,500 micro-batches (~41M tokens) | same checkpoint |
| SFT data | 60k balanced subset | **full 144,397 train** |
| SFT epochs | 2 | 1 |
| SFT context | 512 | **576** |
| Family weights | equal | **choice 2.0, scoring 1.5, risk 1.5** |
| Optimizer | AdamW β=(0.9,0.95), wd 0.01, cosine, 5% warmup, clip 1.0 | same |
| Precision | fp16 on CUDA | same |
| Selection | dev macro score (chance-corrected) | best 0.3466 |
| Checkpoints | atomic, resumable, best/last | same |

Bugs fixed during the audit: gradient accumulation zeroed every micro-batch;
tied MLM embedding registered twice; MLM logits computed over all tokens;
checkpoint cadence keyed to micro-batches; resume restarted at lr=0; a missing
`--init` silently trained from scratch; `best.pt` fallback shipped an
unselected model. None of these remain.

### Per-family context budgets and bucketing

`src/v2/data.py` declares one budget per family:

| Family | Budget | Why |
|---|---:|---|
| probability | 384 | a yes/no question plus a short passage |
| abstention | 640 | question, evidence, and the "insufficient evidence" option |
| choice | 1024 | four answer options |
| preference | 1024 | two long replies |
| risk | 1024 | eight category options |
| scoring | 2048 | long documents scored against each other |

`collate(..., max_len=None)` resolves the family's budget, so the probability
family no longer pays for a 2048-token allocation and scoring is no longer
truncated to 768. `FamilyBatcher` also buckets rows by a character-count proxy
before batching: at 2048 a batch that mixes a 200-token row with a 2,000-token
row pays the padding cost on every row. Bucketing changes batch composition, not
how often a row is seen.

SFT resume is guarded by a **stream fingerprint** (batch, accumulation, epochs,
seed, family weights, row counts, budgets). Replaying by micro-batch index is only
safe if the stream is identical; changing any of those now fails loudly instead
of silently training on the wrong rows.

The exported bundle records `max_len_by_family`, and `Predictor` prefers it over
the code constant, so editing `FAMILY_MAX_LEN` cannot silently change how an
older bundle encodes its inputs.

AMP: `--dtype auto` picks **bf16** on Ampere/Ada, which removes `GradScaler`
from the 4090 recipe; fp16 still falls back to a scaler. AdamW uses the fused
CUDA kernel when available. `--compile` enables `torch.compile` with dynamic
shapes, because the length schedule changes `seq` between micro-batches.

---

## 9. Calibration

Fitted on `calib`, never on dev or test:

- **Listwise temperature** per family (choice 1.72, preference 1.38,
  probability 1.17, abstention 2.08 in v2.1).
- **Per-category risk temperature** (`risk_temperatures`): one scalar for eight
  independent heads is not a valid calibration model; each category is fitted
  separately, with degeneracy guards and a `[0.25, 10]` bound.
- **Risk thresholds** per category at FPR ≤ 5%, fitted on the *calibrated*
  calibration probabilities; a category without enough evidence gets `1.01`
  (never fires, fail-closed).
- **Abstention threshold per family** from a coverage curve at ≤5% selective
  error. The pooled `abstention_threshold` is kept only for backward
  compatibility and is never used when a family threshold exists.

Top-label ECE on test after calibration: **0.012–0.018** for the four listwise
families. Risk calibration remains weak; risk is gated as experimental.

---

## 10. Evaluation

Per-family only; no pooled accuracy across different option counts.

- choice/preference: accuracy, chance-corrected accuracy
  `(acc − 1/k)/(1 − 1/k)`, multiclass NLL, multiclass Brier, top-label ECE,
  selective accuracy @50/70/90%.
- scoring: MAE, normalized MAE vs row-mean, tie-corrected Spearman, pairwise
  accuracy.
- probability/abstention: accuracy, multiclass NLL/Brier, ECE, selective
  accuracy.
- risk: per-category AUROC/AP, macro-F1 over **all** declared categories,
  balanced accuracy (recall+specificity), F1/balanced accuracy at calibrated
  thresholds, Brier/NLL macro.
- OOD: document-disjoint `ood` split, reported separately.

All calibration is fitted on `calib`; test and OOD are never used for fitting.

---

## 11. Deployment

- `scripts/v2/export.py` writes `model.safetensors`, `config.json`,
  `tokenizer.json`, `tokenizer_meta.json`, `calibration.json`, `policy.json`,
  `README.md` and **`SHA256SUMS`**.
- `Predictor.from_bundle` verifies `SHA256SUMS` and refuses a tampered bundle;
  it also checks schema version, family order and risk taxonomy.
- `scripts/v2/verify_bundle.py` verifies every digest, loads the model and runs
  a deterministic smoke prediction.
- `scripts/v2/predict.py` is the CLI (single request or JSON batch, grouped by
  family). It returns `reliability` and `warnings`.
- `src/v2/policy.py` defines supported (`abstention`, `preference`) vs
  experimental (`probability`, `choice`, `scoring`, `risk`) heads. Probability is
  withheld because the v2.1 head learned the corpus's inverted label mapping.
- CI (`.github/workflows/ci.yml`) runs the test suite and the CLI policy check
  on Python 3.11/3.12.

---

## 12. Results and gates (v2.1)

| Gate | Result |
|---|---|
| Every family above chance on test | **PASS** (choice 0.329, scoring pairwise 0.536, risk balanced 0.537) |
| Listwise ECE ≤ 0.05 after calibration | **PASS** (0.012–0.018) |
| Risk thresholds fail-closed | **PASS** |
| Bundle integrity + encoding parity | **PASS** (checksums + verifier) |
| No fabricated/constant labels | **PASS** (audit + tests) |
| Enterprise-ready choice/scoring/risk | **FAIL** (still weak) |
| >90% overall accuracy | **NOT ACHIEVED** |

Supported scope: abstention 0.738, preference 0.644 (review-only). Probability is
withheld: the v2.1 head learned the corpus's inverted label mapping, so its 0.829
measured the defect. Experimental: choice 0.329, scoring pairwise 0.536, risk
AUROC 0.696 / macro-F1 0.161.

---

## 13. Definition of done (next generation)

1. 3–5× more MLM tokens (Wikipedia/Books/CC) — the biggest lever for choice.
2. Per-family context: 768–1024 for choice.
3. More scoring supervision (multiple real responses per prompt) and more
   balanced risk positives + a human-audited slice.
4. A contrastive/swap objective at `[DEC]` during pretraining.
5. 3 seeds with confidence intervals, EMA/SWA, optional permutation averaging.
6. A truly external OOD source per family (not only a document holdout).
7. Capacity increase (80–120M) if the target remains >90%.
