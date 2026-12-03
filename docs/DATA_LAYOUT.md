# Data layout and inventory

Two corpora, two jobs. Nothing here is a pretrained weight.

| Path | What it is | Size | Where it lives |
|---|---|---|---|
| `data/rapport_corpus_1b/` | **pretraining**: 1,000,000,785 tokens, 872,650 docs, 21 `uint16` shards | 2.0 GB | Google Drive, `/content/drive/MyDrive/rapport_corpus_1b` |
| `data/rapport_corpus/` | 300M pilot corpus (6 shards) | 600 MB | Google Drive, `/content/drive/MyDrive/rapport_corpus` |
| `data/v2/` | **real SFT corpus**: 206,461 rows, 5 splits | 136 MB | this repo |
| `data/v3/` | **SFT for the v3 run**: real rows + 15,871 verified distillation rows (10%), near-dup-safe split | 136 MB | this repo |

The 1B corpus is ~2 GB, so it is not committed. Mount Drive, or copy it to a
local NVMe before training:

```bash
# on the GPU box (Drive mounted at /content/drive, or use rclone)
cp -r /content/drive/MyDrive/rapport_corpus_1b /data/rapport_corpus_1b
sha256sum -c /data/rapport_corpus_1b/SHA256SUMS     # 42 lines
```

## Pretraining corpus layout

```
rapport_corpus_1b/
  manifest.json           totals, per-shard sha256, per-source stats
  README.md               corpus card (mix, filters, honest limitations)
  SHA256SUMS
  input/tokenizer/        tokenizer.json, tokenizer_meta.json  (16,384 BPE)
  shards/tokens_00000.bin ... tokens_00020.bin   uint16 LE
  shards/docs_00000.npy   ... docs_00020.npy     cumulative document end offsets
```

- Shards 19 and 20 are partial (45.5M and 4.5M tokens) because the 1B target was
  hit mid-shard. **Read sizes from the offsets; never assume 50M.**
- Documents are separated by `[SEP]`; `docs_*.npy` holds cumulative ends.
- The corpus contains **no** `[CLS]`/`[GOAL]`/`[OPT]`/`[DEC]`/`<task:*>` tokens.
  That is why pretraining mixes in 5% SFT-layout rows (`--layout-data`): it keeps
  the decision slots and the block-0 header in distribution.
- Mix: FineWeb 28.5%, peS2o 15%, OpenWebText 12%, Wikipedia 11%, PG19 10%,
  arXiv 6%, Gutenberg 6%, OpenWebMath 6%, S2ORC 4%, domain 1.5%.
- Honest limits: exact + prefix dedup only, no 13-gram benchmark
  decontamination, academic mirrors overlap. Train one epoch.
- The near-duplicate tool now exists and is tested; run it on the shards before
  the final run (it reads the corpus, so it needs the Drive copy local):

  ```bash
  python -m scripts.v2.near_dup --tokens-dir /data/rapport_corpus_1b \
    --tokenizer /data/rapport_corpus_1b/input/tokenizer --limit 200000 \
    --out /data/rapport_corpus_1b/near_dup_report.json
  ```

  `--limit 200000` samples 200k documents (a few minutes on CPU); `--limit 0`
  scans all 872,650. Record the rate in the run notes: if it is high, rebuild
  the shards rather than hoping it does not matter.

## SFT corpus layout (`data/v3`)

```
data/v3/
  train.parquet        158,713 rows = 142,842 real + 15,871 synthetic
  dev.parquet           18,513 rows (real only, checkpoint selection)
  calib.parquet         17,873 rows (real only, calibration)
  test.parquet          14,363 rows (real only, held-out report)
  ood.parquet            3,401 rows (real only, shift test)
  distill.parquet       15,871 rows (the synthetic subset, on its own)
  manifest.json         counts, provenance, caps, label fixes, verification
  distill_report.json   generator-level statistics
  README.md             generated corpus card
```

Per-row provenance fields: `synthetic`, `provenance` (`programmatic:<generator>`
or `teacher`), `verified_by`, and `label_fix` (on repaired probability rows).

Splits are **near-duplicate safe**: the v2 corpus keyed splits on an exact
document prefix, which left thousands of cross-split near-duplicates (up to
0.96 Jaccard). v3 clusters rows by 5-gram MinHash and assigns each whole cluster
to one split; the rebuilt corpus reports **0 cross-split groups**. Train rows
that share a 13-gram with any evaluation split are dropped (9,469 rows, 6.2%),
so `scripts/v2/decontaminate.py` reports **0 contaminated documents**. Both are
re-checkable with `make near-dup` and `make decontaminate`.

**Important:** the v2 builder inverted the probability polarity. All 34,216
probability rows across the five splits are repaired with `gold = 1 - gold`, and
the repair is recorded per row and in the manifest. See
[`docs/MODEL_CARD.md`](MODEL_CARD.md) — the shipped v2.1 probability
numbers are invalid.

## Check before you spend GPU time

```bash
python -m scripts.v2.data_status                     # inventory + consistency
python -m scripts.v2.data_status --sft-dir data/v3 --tokens-dir /data/rapport_corpus_1b
```

It verifies manifest/parquet counts, that evaluation splits have no synthetic
rows, that `risk`/`preference` are never synthetic, and prints the per-family
context budgets. Non-zero exit means do not train.

## Train

```bash
# 1. pretrain from scratch on the 1B stream (0% synthetic)
python -m scripts.v2.pretrain_mlm \
  --tokens-dir /data/rapport_corpus_1b \
  --tokenizer /data/rapport_corpus_1b/input/tokenizer \
  --out runs/v3/pretrain.pt --tokens-target 1000000000 \
  --batch 24 --accum 3 --seq-plan "512:0.35,1024:0.25,2048:0.40" \
  --long-context-frac 0.25 --lr 6e-4 --warmup 1000 --dtype bfloat16 --compile \
  --layout-data data/v3/train.parquet --layout-frac 0.05 \
  --eval-every 500 --save-every 250

# 2. SFT on real + 10% verified distillation
python -m scripts.v2.train_sft --data-dir data/v3 \
  --tokenizer /data/rapport_corpus_1b/input/tokenizer \
  --init runs/v3/pretrain-best.pt --out runs/v3/sft \
  --epochs 3 --batch 16 --accum 4 --dtype bfloat16 \
  --family-weights "choice=2.0,scoring=1.5,risk=1.5"
```

Full recipe and the 30-minute GPU gate: [`configs/v3/train_1b.yaml`](../configs/v3/train_1b.yaml).
Synthetic-data policy: [`docs/DISTILLATION.md`](DISTILLATION.md).
