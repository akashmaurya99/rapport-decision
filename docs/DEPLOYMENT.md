# Deploying a RAPPORT v2 bundle

## Bundle layout

```
bundle/
  model.safetensors     weights (49.6M params)
  config.json           architecture + schema version + taxonomy
  tokenizer.json        byte-level BPE (16,384)
  tokenizer_meta.json   vocab/special-token metadata
  calibration.json      per-family temperature, risk thresholds, abstention
  policy.json           per-family reliability status and warnings
  README.md             load example
```

Generate it with:

```bash
python -m scripts.v2.export \
  --checkpoint runs/v2/sft/best.pt \
  --tokenizer artifacts/v2/tokenizer \
  --out runs/v2/bundle \
  --calibration runs/v2/report/calibration.json
```

## Load and predict (Python)

```python
from src.v2.predictor import Predictor, DecisionRequest

model = Predictor.from_bundle("runs/v2/bundle", device="cpu")
result = model.predict(DecisionRequest(
    family="probability",
    goal="Is the claim true?",
    state="Water boils at 100C at sea level.",
    options=("the claim is supported", "the claim is contradicted"),
))
print(result.as_dict())
```

`DecisionResult` provides:

| Field | Meaning |
|---|---|
| `probabilities` | listwise distribution (listwise families only) |
| `scores` | per-option score (scoring only) |
| `binary` | per-slot probability (risk only) |
| `risk_flags` | calibrated boolean flags (risk only) |
| `confidence` | calibrated max probability |
| `abstained` | the calibrated abstention threshold asked for a human |
| `reliability` | `supported`, `experimental`, or `abstain` |
| `warnings` | why a head is not production-ready |
| `truncated` | input exceeded the family's context budget |

### Context budgets

Inference uses the same per-family budgets as training, so a request is encoded
exactly the way the model saw that family:

| Family | Budget |
|---|---:|
| probability | 384 |
| abstention | 640 |
| choice / preference / risk | 1024 |
| scoring | 2048 |

`scoring` is the expensive one: a 2,048-token request is ~5x the compute of a
probability call. Batch scoring requests, or reduce the budget deliberately (and
re-evaluate), rather than expecting probability-level latency from it.


## CLI

```bash
# one request
python -m scripts.v2.predict --bundle runs/v2/bundle \
  --family probability --goal "Is the claim true?" \
  --state "Water boils at 100C at sea level." \
  --option "the claim is supported" --option "the claim is contradicted"

# batch (JSON array; groups by family internally)
python -m scripts.v2.predict --bundle runs/v2/bundle --json requests.json

# print the reliability policy only
python -m scripts.v2.predict --policy
```

The CLI exits non-zero on an invalid request (unknown family, duplicate
options, wrong risk taxonomy). It never silently maps a risk request onto a
different taxonomy.

## Gating rules (mandatory)

1. Reject or route to a human if `reliability == "experimental"`.
2. Reject or route to a human if `abstained` is true.
3. Never use `risk` as an automated safety gate.
4. For `scoring`, do not rank when `pairwise` validation is not above the
   baseline for your domain.
5. Persist `reliability`, `warnings`, `confidence`, and `abstained` with every
   decision for audit.

## Latency and batching

- CPU: batch requests of the same family. The model is one forward pass; there
  is no generation loop.
- GPU: `Predictor(..., device="cuda")` and `predict_batch` with a batch of
  same-family requests.
- Cold start is dominated by loading the 49.6M-parameter weights and tokenizer.
- Measure p50/p95 on your hardware; do not assume the training-time numbers.

## Calibration and drift

`calibration.json` is fitted on the `calib` split, never on test:

- `temperatures[family]` — softmax temperature;
- `risk_thresholds[category]` — per-category threshold at FPR ≤ 5% on calib
  (fail-closed: a category without enough evidence gets `1.01`, i.e. never
  fires);
- `risk_temperatures[category]` — one temperature per risk category (a single
  scalar for eight independent heads is not a valid calibration model);
- `abstention_thresholds[family]` — per-family confidence below which a human
  must review (the pooled `abstention_threshold` is kept only for backward
  compatibility). v2.1: probability 0.914 (28% auto coverage), abstention
  0.817 (45%), preference 0.948 (0.1%, review-only), choice 1.01 (always
  review).

Recalibrate when live ECE or abstention rate drifts. Keep the calibration map
versioned with the weights; never edit it by hand.

## Versioning

- `config.json` carries `schema_version`, the family order, and the risk
  taxonomy. `Predictor.from_bundle` refuses a bundle whose schema, family order
  or taxonomy does not match the code.
- Keep the checkpoint, tokenizer, calibration and policy together. A weights
  file without its tokenizer and calibration is not a deployable artifact.
- Tag every deployment (`v2.0.0`, `v2.1.0`, …) and record the git commit.

## Checksums

`export` and `Predictor.save_bundle` write `SHA256SUMS` automatically, and
`Predictor.from_bundle` refuses a bundle whose digests do not match. Verify
explicitly with:

```bash
python -m scripts.v2.verify_bundle --bundle runs/v2/bundle_v21
```

It checks every file, loads the model, and runs a deterministic smoke
prediction. Manual fallback:

```bash
cd runs/v2/bundle
sha256sum model.safetensors tokenizer.json config.json calibration.json policy.json \
  > SHA256SUMS
```

Verify before loading in production.

## Supported scope

Only `abstention` and `preference` are `supported` (preference is review-only).
`probability` is **withheld**: the v2.1 head learned the inverted label mapping
of the corpus (see `MODEL_CARD.md`), so its 0.829 "accuracy" is agreement with
the defect.
`choice`, `scoring`, and `risk` are `experimental`. That is a deliberate,
evidence-based gate, not a missing feature.
