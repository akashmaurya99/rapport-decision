# Distillation and synthetic data policy

This document answers one question honestly: **how much of the training data may
be LLM-generated, and where does it go?**

## 1. The short answer

| Stage | Size today | Allowed synthetic share | Reasoning |
|---|---|---|---|
| MLM pretraining | 1,000,000,785 tokens | **0–5%** (0% in the current run) | The 1B real-token corpus is the asset. Generic LLM prose is lower-diversity and over-smoothed; recursively generated text degrades distribution tails. Verified "textbook" data can help (Phi-1 used ~7%), but only under heavy filtering, which is not what a 10% generic injection is. |
| SFT / decision episodes | 158,713 rows | **10–30%** | This is where distillation pays: teacher decisions on the student's exact task distribution, hard negatives and counterfactuals. 10% (15,871 rows) is the current, conservative first injection. |
| Dev / calib / test / OOD | 62,064 rows | **0%** | Synthetic evaluation data measures the generator, not the model. Enforced in code. |
| Risk / safety labels | 23,854 rows | **0%** | Safety labels must be human. Enforced in code: the generator cannot emit `risk`. |
| Tokenizer training | corpus sample | **0%** | Synthetic text would skew the 16k BPE merge statistics. |

So "10% of the whole dataset" is honoured — but **in SFT, not in pretraining**.
10% of the 1B corpus (100M tokens) is the allocation this project rejects.

## 2. Why not 10% synthetic pretraining

1. **Diversity is the product.** A 49.6M encoder with 16k vocab learns
   representations from variety: registers, domains, syntax. Synthetic text
   collapses toward the teacher's style, which is exactly the opposite.
2. **Data collapse is documented.** Training on recursively generated text
   erodes low-probability regions of the distribution. At 1B tokens the real
   corpus is already Chinchilla-optimal for 49.6M parameters; replacing 10% of it
   with a narrower distribution is a net loss.
3. **The failure is invisible in the loss.** MLM loss can improve while
   downstream choice/scoring/risk get worse. There is no cheap local signal to
   catch it, which is why the safe default is zero.
4. **Where synthetic data *does* work,** it is verified, task-shaped and gated
   (Phi-1's textbook data, TinyStories in its narrow toy domain). This project
   follows that pattern for SFT instead.

## 3. What "distillation" means for a decision encoder

The student never writes prose; it emits a structured decision. So distillation
here is **label distillation on decision episodes**, not text generation:

| Form | Status |
|---|---|
| Teacher labels for the student's exact `(goal, state, options)` | supported (`--teacher-jsonl`) |
| Teacher probabilities stored per row (`teacher_probs`) | supported and persisted, **not** consumed by the current loss |
| Soft-label KD loss (KL over options) | **not implemented** — the objective is hard-label cross-entropy |
| Teacher rationales as extra text | not used (the student has no decoder) |

The current `teacher_probs` field exists so a future KD loss can use it without
rebuilding the corpus. Until then, do not describe this run as "soft-label
distillation".

## 4. What was actually generated

Without a teacher API in this environment, the 15,871 rows are **programmatic**,
not teacher output. They are real ground truth, computed and then re-verified by
an independent parser:

| Family | Rows | What it teaches | Verification |
|---|---:|---|---|
| probability | 4,235 | whether a claim is supported by provided evidence: sum comparisons ("greater than / less than / exactly"), divisibility (affirmative and negated), primality ("is prime" / "is composite") | recompute the arithmetic from the claim and evidence text |
| abstention | 4,771 | whether the state contains the decisive fact: sufficient, non-decisive filler, and **wrong-entity** contexts that name the capital of a *different* city | parse the city, look up its country, check whether the decisive sentence is about *that* city |
| choice | 4,790 | multi-step arithmetic; distractors are named reasoning slips (forgot a term, wrong sign, dropped a day), at least one far from the answer | recompute the answer; exactly one option may match and it must be gold |
| scoring | 2,075 | rubric coverage in prose replies that mix affirmative and **negated** mentions | count only affirmative mentions; substring counting gives the wrong score |
| risk | 0 | — | forbidden |
| preference | 0 | — | forbidden (no computable ground truth) |

Absolute counts include the spacing of the cap; per-family shares are 17.4% of
that family's merged training set (cap 20%).

If a row fails re-verification at build time or after the merge, the build
**fails** rather than shipping it.

### 4.1 Shortcut audit (why these rows are not token puzzles)

An independent review of the first build found **zero label errors but real
shortcut defects**: every probability row was solvable by "does the evidence
contain a ×", every abstention row by "does the string *is the capital of*
appear", and every scoring row by counting rubric phrases. The generators were
rebuilt so that **surface form no longer predicts the label**, and each build
now records the measurement:

| Rule a model could learn instead of the task | Measured on this build |
|---|---|
| probability: "no × in the evidence => supported" | **0.510** (chance 0.5) |
| abstention: "any capital sentence => answerable" | **0.749** (fails on wrong-entity rows) |
| abstention: "count the questioned city's mentions => answerable" | **0.508** (was 1.000; the mention count is now held constant) |
| choice: "the gold is in the unique ±1 option pair" | **0.500** (the pair is gold+distractor or two distractors) |
| scoring: "count every rubric phrase mentioned" | **1.000 mislabel rate** (negations break it) |

These are stored in `distill.shortcut_audit` in the manifest and asserted in
`tests/v2/test_distill.py`, so a regression in template design fails CI.

A 20-row audit sample cannot validate corpus-level diversity or a corpus-level
rule: it is too small, and one reviewed sample contained none of the `is prime`
claims that are 17% of the corpus. The recorded audit is computed over every
row; use it, not a sample, to judge a shortcut.

### 4.2 Near-duplicate leakage in the split (found and fixed)

MinHash over the 206,461 real rows found **4,775 cross-split pairs at estimated
Jaccard >= 0.8**, with exact Jaccard up to **0.96** between train and test:
HH-RLHF prompts with and without the `Human:` prefix, apostrophe variants,
lightly clipped quotes. The v2 split keyed on an exact document prefix, so a
variant could land on both sides of a split, and a test metric computed on that
corpus would partly measure memorisation.

`data/v3` clusters rows by 5-gram MinHash (64 hashes, 16x4 bands, bottom-k
sketch) and assigns each **whole group** to one split: 112,332 groups covering
94,129 near-duplicate rows (largest group 282), 8,660 rows moved. Re-running the
analyser on the rebuilt corpus reports **0 cross-split groups**.

A second pass drops train rows that share a **13-gram** with any evaluation
split: 9,469 of 152,311 rows (6.2%). `scripts/v2/decontaminate.py` then reports
**0 contaminated documents** against dev+calib+test+ood.

This changes the split sizes and therefore the evaluation sets:
train 158,713 (142,842 real + 15,871 synthetic) / dev 18,513 / calib 17,873 /
test 14,363 / ood 3,401. v3 metrics are measured on these sets, not on the v2.1
ones.

## 5. Quality bar (all enforced)

- `validate_corpus_row` on every row (option uniqueness, label contract, ranges).
- Independent re-verification by a second code path; zero tolerance.
- Exact deduplication at the row level, plus deduplication against real train.
- 13-gram decontamination against dev/calib/test/OOD (62,064 reference rows,
  chunked so memory stays bounded). Option *carriers* are excluded from
  shingling, because every probability row legitimately shares them.
- **Shortcut audit** per build (`distill.shortcut_audit`), plus per-family
  unique-state counts, so template monotony is visible before training.
- Per-row provenance: `synthetic`, `provenance`, `verified_by`.
- Caps: overall share of the merged train set **and** per-family share, both
  checked after generation.
- The written parquet is read back and the synthetic count is asserted, so a
  schema regression cannot silently turn synthetic rows into "real" ones.

## 6. The gate

A 10% injection is a hypothesis, not a fact. Ship it only if:

1. `data/v3` beats the real-only baseline on the **real** dev split, per family;
2. no family regresses beyond noise (especially `scoring`, which is smallest);
3. calibration on `calib` still holds (ECE not worse).

If it does not clear that bar, rebuild with `--max-share 0`. Keeping 0% is a
successful outcome, not a failure.

## 7. How to run

```bash
# current build: real v2 corpus + repaired probability labels + 10% verified rows
python -m scripts.v2.build_distill_corpus --real-dir data/v2 --out data/v3 --max-share 0.10

# real teacher transcript (one JSON object per line, fields:
#   family, goal, state, options, labels, teacher_probs?, teacher_model?)
python -m scripts.v2.build_distill_corpus --real-dir data/v2 --out data/v3 \
  --max-share 0.10 --teacher-jsonl runs/teacher/decisions.jsonl

# audit the result
python -m scripts.v2.data_status --sft-dir data/v3
```

## 8. Known limits

- **Real FEVER rows are claim-only.** The v2 corpus stored the claim but not the
  FEVER evidence sentences, so for those rows "supported/contradicted by the
  evidence" means the model's world knowledge. The generated probability rows do
  include an explicit `Evidence:` line. Adding the real evidence text means
  re-fetching FEVER and rebuilding all splits — a deliberate next step, not a
  silent edit.
- Some real claims are inherently ambiguous ("Cowboy was performed in 2004",
  "One More Light features the vocals of a rapper" — album vs song). That is
  source noise, not a generator defect.

- Programmatic rows are **template-diverse, not open-domain**. They do not
  replace real teacher transcripts.
- No MinHash near-duplicate pass on the SFT corpus (exact dedup only).
- Decontamination covers the project's evaluation splits, not public benchmarks.
- The probability polarity defect described in `MODEL_CARD.md` means the v2.1
  probability numbers are invalid; the v3 run is the first correct measurement.
