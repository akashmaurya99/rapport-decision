# RAPPORT v2

**A from-scratch, non-autoregressive decision model.** No pretrained weights:
the tokenizer, the language-model pretraining and the supervised model are all
trained in this repository.

RAPPORT reads a state (passage, context, conversation, or document) plus a set
of candidate options and returns, in **one forward pass**:

- a **listwise distribution** over the options,
- a **score** in `[0, 1]` per option,
- a **binary decision** per slot (`noul` / risk category),
- a **calibrated confidence** and an explicit **abstention** decision.

It never generates text. It is a bounded decision layer, not a chatbot.

Current release: **v2.1** · 49,637,382 parameters · 65 tests · Python 3.11/3.12.

---

## Results (held-out test, 16,790 rows)

| Family | Metric | v2.1 | Chance | Status |
|---|---|---|---|---|
| probability | accuracy / ECE | **invalid** (inverted labels) | 0.50 | **withheld** |
| abstention | accuracy / ECE | **0.738 / 0.013** | 0.50 | **supported** |
| preference | accuracy / ECE | **0.644 / 0.018** | 0.50 | **supported (review-only)** |
| choice | accuracy / chance-corrected | 0.329 / 0.105 | 0.25 | experimental |
| scoring | pairwise / Spearman | 0.536 / 0.136 | 0.50 | experimental |
| risk | AUROC / macro-F1 | 0.696 / 0.161 | 0.50 | experimental |

OOD (4,017 document-disjoint rows): probability 0.833, abstention 0.777,
preference 0.636, choice 0.317, scoring pairwise 0.561, risk AUROC 0.729.

Calibration is fitted on a dedicated `calib` split, never on dev or test.
Per-family abstention thresholds at a 5% selective-error budget: probability
0.914 (28% auto coverage), abstention 0.817 (45%), preference 0.948 (0.1%,
review-only), choice 1.01 (always review).

**Honest limits:** choice, scoring and risk are not enterprise-ready.
**>90% overall is not achieved.** See
[`docs/V2_FINAL_REPORT.md`](docs/V2_FINAL_REPORT.md) and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Architecture

```
[CLS] <task:choice> [GOAL] … [STATE] … [SEP]
      [OPT] option₁ [DEC] [OPT] option₂ [DEC] …
```

- **One bidirectional pass.** The `[DEC]` slot comes **after** each option, so
  its hidden state has read the option (Laya pattern).
- 12 pre-RMSNorm blocks, d=512, 8 heads, SwiGLU 1408, RoPE, QK-norm.
- **Option spans are block-isolated** and share logical positions, so option
  order is not signal; a zero-initialised fusion layer over the `[DEC]` vectors
  restores the listwise comparison.
- Heads on `[DEC]`: listwise logit, **CORAL** ordinal score, binary logit.
- Risk is eight declared category names with an **asymmetric loss** — no hashed
  taxonomy.
- Content text is encoded with special-token matching disabled, so user input
  cannot forge `[DEC]`/`[OPT]` structure.

Full design: [`docs/V2_ARCHITECTURE.md`](docs/V2_ARCHITECTURE.md).

---

## Install

```bash
python -m pip install -e ".[dev]"
```

## Quickstart (reference v2.1 recipe, one T4)

```bash
# 1. Build the corpus: train/dev/calib/test/ood + manifest
python -m scripts.v2.build_corpus --out data/v2 --per-family 40000

# 2. Train the tokenizer from scratch (byte-level BPE, 16k)
python -m scripts.v2.train_tokenizer \
  --data data/v2/train.parquet --out artifacts/v2/tokenizer --vocab-size 16384

# 3. MLM pretraining from random init, on the SFT layout
#    --steps counts OPTIMIZER steps (batch 32 x accum 2 = effective 64)
python -m scripts.v2.pretrain_mlm \
  --data data/v2/train.parquet --tokenizer artifacts/v2/tokenizer \
  --out runs/v2/pretrain.pt --steps 1250 --batch 32 --accum 2 --seq 512 \
  --lr 6e-4 --eval-every 250 --save-every 250

# 4. Multi-task SFT (full train, choice/scoring/risk upweighted)
python -m scripts.v2.train_sft \
  --data-dir data/v2 --tokenizer artifacts/v2/tokenizer \
  --init runs/v2/pretrain.pt --out runs/v2/sft_v21 \
  --epochs 1 --batch 32 --accum 2 --max-len 576 \
  --eval-every 250 --patience 3 --lr 2e-4 --head-lr 1e-3 \
  --family-weights "choice=2.0,scoring=1.5,risk=1.5"

# 5. Held-out evaluation + calibration (fitted on calib only)
python -m scripts.v2.evaluate \
  --data-dir data/v2 --tokenizer artifacts/v2/tokenizer \
  --checkpoint runs/v2/sft_v21/best.pt --out runs/v2/report_v21

# 6. Deployable bundle (weights + tokenizer + calibration + policy + SHA256SUMS)
python -m scripts.v2.export \
  --checkpoint runs/v2/sft_v21/best.pt \
  --tokenizer artifacts/v2/tokenizer \
  --out runs/v2/bundle_v21 \
  --calibration runs/v2/report_v21/calibration.json

# 7. Verify integrity + load + deterministic smoke prediction
python -m scripts.v2.verify_bundle --bundle runs/v2/bundle_v21

# 8. CLI
python -m scripts.v2.predict --bundle runs/v2/bundle_v21 --policy
python -m scripts.v2.predict --bundle runs/v2/bundle_v21 \
  --family probability --goal "Is the claim true?" \
  --state "Water boils at 100C at sea level." \
  --option "the claim is supported by the evidence" \
  --option "the claim is contradicted by the evidence"

# 9. Tests
python -m pytest tests/v2 -q
```

`make help` lists the same stages. Checkpoints are atomic and resumable
(`--resume` restores model, optimizer, scaler, sampler and torch/CUDA/MPS RNG
state; a resumed run reproduces the remaining losses exactly).

### Pretraining at scale (corpus v3, 1B tokens)

The 1B corpus is 21 immutable `uint16` shards of a **flat token stream**
(`[SEP]`-separated documents), built on Colab CPU and stored on Google Drive:

| | |
|---|---|
| Tokens | 1,000,000,785 |
| Documents | 872,650 |
| Shards | 21 × 50M tokens (last two partial) |
| Size | ~2.0 GB |
| Long-form | 61.7% of sampled docs ≥1024 tokens |
| Mix | web 51.5% · academic 25.0% · books 16.0% · domain 1.5% |

```bash
# 0. One-time: build it on CPU (no GPU time)
python -m scripts.v2.build_pretrain_corpus --out data/rapport_corpus_1b \
  --tokenizer artifacts/v2/tokenizer --target-tokens 1000000000 \
  --shard-tokens 50000000 --domain-quota 20000000 --fineweb-quota 285000000 \
  --wikipedia-quota 110000000 --openwebtext-quota 120000000 \
  --pg19-quota 100000000 --pes2o-quota 150000000 --arxiv-quota 60000000 \
  --gutenberg-quota 60000000 --openwebmath-quota 60000000 --s2orc-quota 40000000

# 1. Pretrain from random init: packed windows, mixed 512/1024/2048 context
python -m scripts.v2.pretrain_mlm \
  --tokens-dir data/rapport_corpus_1b --tokenizer data/rapport_corpus_1b/input/tokenizer \
  --out runs/v3/pretrain.pt --tokens-target 1000000000 \
  --batch 24 --accum 3 --seq-plan "512:0.35,1024:0.25,2048:0.40" \
  --long-context-frac 0.25 --lr 6e-4 --warmup 1000 \
  --dtype bfloat16 --compile --eval-every 500 --save-every 250

# 2. SFT: per-family budgets resolved automatically (probability 384 ... scoring 2048)
python -m scripts.v2.train_sft --data-dir data/v3 \
  --tokenizer data/rapport_corpus_1b/input/tokenizer \
  --init runs/v3/pretrain-best.pt --out runs/v3/sft \
  --epochs 3 --batch 16 --accum 4 --dtype bfloat16 \
  --family-weights "choice=2.0,scoring=1.5,risk=1.5"
```

`--tokens-dir` reads `manifest.json` + `shards/` via `src/v2/tokens_corpus.py`
(memmap, `uint16`), packs `seq`-token windows with no padding and isolates the
documents inside a window with `block_ids`. `--seq-plan` and `--long-context-frac`
train the long-context bucket instead of merely visiting it. See
`configs/v3/train_1b.yaml` for the full recipe and the 30-minute 4090 gate.

**Honest corpus limits:** exact + 256-char-prefix dedup only (no MinHash), no
13-gram benchmark decontamination, and the academic mirrors overlap. Train one
epoch, and do not call benchmark numbers contamination-free.

### Distillation data: 10% in SFT, 0% in pretraining

Synthetic tokens are added where they can be verified and where they change
behaviour, not where they dilute the language corpus:

| Stage | Synthetic share |
|---|---|
| MLM pretraining (1B tokens) | **0%** (policy allows 0–5%, verified only) |
| SFT (`data/v3`, 158,713 rows) | **10%** — 15,871 re-verified rows |
| dev / calib / test / OOD | **0%**, enforced at build time |
| risk / safety labels | **0%**, enforced at build time |
| tokenizer training | **0%** |

```bash
# real corpus + repaired probability labels + capped, verified distillation rows
python -m scripts.v2.build_distill_corpus --real-dir data/v2 --out data/v3 --max-share 0.10

# inventory + consistency gate (non-zero exit means do not spend GPU time)
python -m scripts.v2.data_status --sft-dir data/v3
```

Every synthetic row carries `synthetic`, `provenance` and `verified_by`, is
re-verified by an independent parser, deduplicated, and 13-gram decontaminated
against all evaluation splits. The rows are programmatic and verified
(arithmetic evidence checking, evidence-sufficiency, rubric coverage); a
`--teacher-jsonl` path ingests genuine teacher decisions. The full policy, the
reasoning behind the percentages and the gate are in
[`docs/DISTILLATION.md`](docs/DISTILLATION.md). Data inventory and Drive paths: [`docs/DATA_LAYOUT.md`](docs/DATA_LAYOUT.md).

> **Known defect in v2.1:** the v2 corpus builder inverted the probability
> labels (`SUPPORTS` pointed at "contradicted"). The v2.1 probability metrics
> measure agreement with that inversion and **must not be quoted**. `data/v3`
> repairs all 34,216 probability rows (`gold = 1 - gold`, recorded per row), so
> the v3 run is the first correct measurement. See
> [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Inference API

```python
from src.v2.predictor import Predictor, DecisionRequest

model = Predictor.from_bundle("runs/v2/bundle_v21", device="cpu")
result = model.predict(DecisionRequest(
    family="probability",
    goal="Is the claim true?",
    state="Water boils at 100C at sea level.",
    options=("the claim is supported by the evidence",
             "the claim is contradicted by the evidence"),
))
print(result.as_dict())
# {..., "confidence": 0.94, "abstained": False,
#  "reliability": "supported", "warnings": []}
```

`DecisionResult` always includes `reliability` (`supported` / `experimental` /
`abstain`) and `warnings`. Weak heads cannot silently look production-ready.

---

## Local UI (test all six heads)

```bash
python -m pip install -e ".[ui]"
RAPPORT_BUNDLE=/path/to/bundle .venv/bin/python app.py
# open http://127.0.0.1:7860
```

The UI shows the per-option probabilities/scores/binary outputs, calibrated
confidence, abstention, `reliability`, warnings, and the policy table. It loads
the bundle's `SHA256SUMS` and refuses a tampered bundle.

## Reliability policy

| Family | Status | Meaning |
|---|---|---|
| probability | **withheld** | v2.1 learned an inverted label mapping; do not use until the v3 retrain |
| abstention | supported | 45% auto coverage at 5% error |
| preference | supported (review-only) | ranking signal; 0.1% auto coverage |
| choice / scoring / risk | experimental | never automate; see warnings |

`abstained = true` means *do not auto-decide*; the ranked output is still
returned for human review. Risk must **never** be used as a safety gate.

---

## Data sources (permissive only)

| Family | Source | License | Label |
|---|---|---|---|
| choice | `cais/mmlu` auxiliary_train | MIT | real gold option |
| preference | `Anthropic/hh-rlhf` | MIT | real chosen/rejected |
| scoring | `nvidia/HelpSteer2` | CC-BY-4.0 | real 0–4 Likert |
| probability | `copenlu/fever_gold_evidence` | CC-BY-SA-3.0 | real SUPPORTS/REFUTES |
| abstention | `rajpurkar/squad_v2` | CC-BY-SA-4.0 | real `is_impossible` |
| risk | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | CC-BY-4.0 | real categories |

Excluded by construction: AbstentionBench, Nectar, SciQ, PKU-SafeRLHF,
BeaverTails, ToxicChat, SciFact, RACE — non-commercial or unclear provenance.

**Licensing note:** FEVER and SQuAD 2.0 are share-alike (CC-BY-SA). A derived
corpus or weights may inherit obligations; review before commercial
redistribution.

Corpus invariants enforced by the builder:

- question once, in `state`; no character clipping (budget preserves the tail);
- options shuffled with label remap; gold balanced;
- dedup before splitting; **document-level**, cross-family groups (2048-char
  identity, not a 400-char prefix);
- 70/10/10/8/2 train/dev/calib/test/ood; 0 groups straddle splits;
- no post-hoc 13-gram quarantine that hollows out dev/test;
- `(state, options)` cannot carry two labels;
- one declared risk taxonomy, never hashed.

---

## Layout

```
src/v2/
  config.py        architecture + family/risk taxonomy
  tokenizer.py     content-safe byte-level BPE
  data.py          row contract, budgeted encoder, collator, sampler
  model.py         block-isolated encoder + decision slots + fusion
  losses.py        listwise CE, CORAL, pairwise, ASL
  metrics.py       per-family, chance-corrected, ECE/AUROC/AP
  calibration.py   per-family temperature, per-category risk temperature/thresholds
  predictor.py     bundle loader, postprocess, reliability
  policy.py        supported vs experimental heads
  bundle.py        SHA256SUMS write/verify
scripts/v2/
  build_corpus.py  data builder
  train_tokenizer.py
  pretrain_mlm.py
  train_sft.py
  evaluate.py
  export.py
  predict.py       CLI
  verify_bundle.py integrity + smoke test
  checksum.py
tests/v2/          65 tests
configs/v2/        recorded recipe
docs/              architecture, model card, deployment, final report
.github/workflows/ci.yml
```

The v1 marker/cosine implementation is removed; it exists only as the
`v1-final` git tag.

---

## Security and integrity

- **No structure injection:** content is encoded with `encode_text` (no
  special-token matching). A literal `[DEC]` in user text is ordinary text.
- **Checksummed bundles:** export writes `SHA256SUMS`; `from_bundle` rejects a
  tampered bundle; `verify_bundle` checks every file, loads the model and runs a
  smoke prediction.
- **CI:** tests + CLI policy check on Python 3.11/3.12.

## Docs

- [Architecture](docs/V2_ARCHITECTURE.md)
- [Model card](docs/MODEL_CARD.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Final report](docs/V2_FINAL_REPORT.md)
- [Changelog](docs/CHANGELOG.md)
