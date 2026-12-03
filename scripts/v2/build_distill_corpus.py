"""Build the v3 SFT corpus: real rows + capped, verified distillation rows.

What this script does
---------------------
1. Reads the real corpus splits (``--real-dir``) without touching them.
2. Repairs the known **probability polarity defect**: every probability row from
   the v2 builder points at "contradicted" for a SUPPORTS claim (the mapping was
   inverted). The fix is exact for a two-option listwise task: ``gold = 1 - gold``.
   Every split is repaired, so training and evaluation stay consistent.
3. Generates verified distillation rows (see ``src/v2/distill.py``) and/or
   ingests a teacher transcript, capped at ``--max-share`` of the real training
   rows and ``--max-family-share`` of any one family.
4. Deduplicates and decontaminates them against dev/calib/test/ood with
   13-grams, so synthetic rows cannot leak evaluation text.
5. Writes ``train.parquet`` = real + synthetic (shuffled), copies the untouched
   evaluation splits, and records full provenance in ``manifest.json`` and
   ``distill_report.json``. Rows carry ``synthetic``/``provenance``/``verified_by``
   so no one has to guess later which row came from where.

Usage::

    python -m scripts.v2.build_distill_corpus \
        --real-dir data/v2 --out data/v3 --max-share 0.10
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.distill import (  # noqa: E402
    PROBABILITY_OPTIONS,
    generate,
    ingest_teacher,
    row_key,
)

SPLITS = ("train", "dev", "calib", "test", "ood")


def _read(path: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    if not os.path.isfile(path):
        raise SystemExit(f"missing {path}; build the real corpus first")
    return pq.read_table(path).to_pylist()


def _infer_type(values: list[Any]):
    """Arrow type for one column, ignoring nulls and merging struct fields."""
    import pyarrow as pa

    for value in values:
        if value is None:
            continue
        if isinstance(value, dict):
            fields: dict[str, list[Any]] = {}
            order: list[str] = []
            for item in values:
                if not isinstance(item, dict):
                    continue
                for key, inner in item.items():
                    if key not in fields:
                        fields[key] = []
                        order.append(key)
                    fields[key].append(inner)
            return pa.struct([(key, _infer_type(fields[key])) for key in order])
        return pa.array([value]).type
    return pa.null()


def _write(path: str, rows: list[dict[str, Any]]) -> None:
    """Write parquet with an explicit schema over the union of row keys.

    ``pa.Table.from_pylist`` infers the schema from the *first* row and silently
    drops columns that the first row does not have. That ate ``synthetic``,
    ``provenance`` and ``verified_by`` on the first build, leaving synthetic rows
    indistinguishable from real ones. The schema is therefore explicit, and the
    result is read back and asserted.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    columns = {key: [row.get(key) for row in rows] for key in keys}
    schema = pa.schema([(key, _infer_type(columns[key])) for key in keys])
    normalized = [{key: row.get(key) for key in keys} for row in rows]
    pq.write_table(pa.Table.from_pylist(normalized, schema=schema), path)


def _is_probability_row(row: dict[str, Any]) -> bool:
    return row.get("family") == "probability" and set(row.get("options") or ()) == set(
        PROBABILITY_OPTIONS
    )


def repair_probability_polarity(rows: list[dict[str, Any]]) -> int:
    """Flip ``gold`` for the inverted v2 probability rows; return how many."""
    flipped = 0
    for row in rows:
        if not _is_probability_row(row):
            continue
        labels = row.get("labels") or {}
        gold = labels.get("gold")
        if isinstance(gold, int) and not isinstance(gold, bool) and len(row["options"]) == 2:
            labels["gold"] = 1 - gold
            row["labels"] = labels
            row["label_fix"] = "probability_polarity_v1"
            flipped += 1
    return flipped


def near_dup_resplit(
    real: dict[str, list[dict[str, Any]]],
    *,
    threshold: float = 0.5,
    hash_seed: int = 13,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Re-assign splits so near-duplicate rows cannot straddle them.

    The original builder splits on an exact document key, which misses variants:
    "Human: ..." prefixes, apostrophes, a stripped quote. MinHash found ~4,800
    cross-split pairs with exact Jaccard up to 0.96 between train and test -- a
    corpus that measures memorisation, not generalisation. Rows are clustered by
    5-gram MinHash and each whole cluster is assigned to one split.
    """
    from scripts.v2.build_corpus import _split_for_group
    from src.v2.textsim import document_groups

    flat: list[tuple[str, dict[str, Any]]] = [
        (split, row) for split, members in real.items() for row in members
    ]
    texts = [str(row.get("state", "")) for _, row in flat]
    # rows=4 per band; the S-curve threshold is (1/bands)**(1/rows), so the
    # caller's `--resplit-threshold` selects the band count.
    rows_per_band = 4
    bands = max(2, int(round(1.0 / (threshold**rows_per_band))))
    groups, too_short = document_groups(texts, seed=hash_seed, bands=bands, rows=rows_per_band)

    new: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    moved = 0
    sizes = []
    for members in groups:
        canonical = flat[min(members)][1]
        split = _split_for_group(str(canonical.get("group", "")))
        sizes.append(len(members))
        for index in members:
            original, row = flat[index]
            row["split"] = split
            if original != split:
                moved += 1
            new[split].append(row)
    rng = random.Random(hash_seed)
    for members in new.values():
        rng.shuffle(members)
    stats = {
        "method": "minhash-5gram-band-cluster",
        "threshold": threshold,
        "hash_seed": hash_seed,
        "bands": bands,
        "rows_per_band": rows_per_band,
        "rows": len(flat),
        "analysed": len(flat) - too_short,
        "too_short_to_shingle": too_short,
        "groups": len(groups),
        "merged_groups": sum(1 for members in groups if len(members) > 1),
        "near_duplicate_rows": sum(len(members) - 1 for members in groups),
        "largest_group": max(sizes) if sizes else 0,
        "rows_moved": moved,
        "splits_before": {split: len(members) for split, members in real.items()},
        "splits_after": {split: len(members) for split, members in new.items()},
    }
    return new, stats


def decontaminate_train(
    real: dict[str, list[dict[str, Any]]],
    *,
    ngram: int = 13,
) -> dict[str, Any]:
    """Drop train rows that share an n-gram with any evaluation split.

    A 13-gram match is the standard decontamination test. Splitting by near-dup
    cluster already keeps whole near-duplicate families together; this catches
    the weaker case where a train row shares only a long boilerplate run with an
    evaluation row. Evaluation splits are left intact so the metrics stay
    comparable; only train rows are removed.
    """
    from src.v2.textsim import word_ngrams

    evaluation: set[int] = set()
    for split in ("dev", "calib", "test", "ood"):
        for row in real[split]:
            evaluation |= word_ngrams(str(row.get("state", "")), ngram)
    kept: list[dict[str, Any]] = []
    dropped = 0
    by_family: dict[str, int] = {}
    for row in real["train"]:
        if word_ngrams(str(row.get("state", "")), ngram) & evaluation:
            dropped += 1
            by_family[row["family"]] = by_family.get(row["family"], 0) + 1
        else:
            kept.append(row)
    before = len(real["train"])
    real["train"] = kept
    return {
        "ngram": ngram,
        "train_rows_before": before,
        "train_rows_dropped": dropped,
        "train_rows_after": len(kept),
        "dropped_by_family": by_family,
        "evaluation_documents": sum(len(real[split]) for split in ("dev", "calib", "test", "ood")),
    }


def _share(count: int, total: int) -> float:
    return round(count / total, 6) if total else 0.0


def _read_teacher(paths: list[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not os.path.isfile(path):
            raise SystemExit(f"teacher transcript not found: {path}")
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
    return ingest_teacher(records)


def _readme(
    *,
    out: str,
    real_dir: str,
    splits: dict[str, int],
    distill_counts: dict[str, int],
    total_train: int,
    share: float,
    max_share: float,
    repaired: int,
) -> str:
    rows = "\n".join(
        f"| {family} | {count:,} | {_share(count, total_train):.2%} of train |"
        for family, count in sorted(distill_counts.items())
    )
    return f"""# data/v3 — SFT corpus for the 1B pretraining run

Built by `scripts/v2/build_distill_corpus.py` from `{real_dir}`.

## What is in here

| Split | Rows | Content |
|---|---:|---|
| `train.parquet` | {total_train:,} | real rows + verified distillation rows (shuffled) |
| `dev.parquet` | {splits["dev"]:,} | real only (checkpoint selection) |
| `calib.parquet` | {splits["calib"]:,} | real only (calibration) |
| `test.parquet` | {splits["test"]:,} | real only (held-out report) |
| `ood.parquet` | {splits["ood"]:,} | real only (shift test) |

Synthetic share of `train`: **{share:.2%}** (cap {max_share:.0%}).

## Distillation rows by family

| Family | Rows | Share |
|---|---:|---:|
{rows}

Every row was re-verified by an independent parser before being written. No
`risk` and no `preference` rows are synthetic: safety labels stay human, and
"which reply a human prefers" has no computable ground truth.

## Provenance fields (per row)

| Field | Meaning |
|---|---|
| `synthetic` | `true` only for generated rows; absent/null for real rows |
| `provenance` | `programmatic:<generator>` or `teacher` |
| `verified_by` | the rule or teacher filter that validated the label |
| `label_fix` | `probability_polarity_v1` on repaired real probability rows |

## Probability polarity repair

The v2 builder inverted the probability mapping: a SUPPORTS claim was labelled
`the claim is contradicted by the evidence`. **{repaired:,}** rows across all
splits were repaired with `gold = 1 - gold`. The shipped v2.1 probability head
learned the inverted mapping; its probability metrics are therefore invalid and
must not be quoted. The v3 run is the first correct measurement.

## How to train on it

```bash
python -m scripts.v2.train_sft --data-dir {out} \\
  --tokenizer /data/rapport_corpus_1b/input/tokenizer \\
  --init runs/v3/pretrain-best.pt --out runs/v3/sft \\
  --epochs 3 --batch 16 --accum 4 --dtype bfloat16 \\
  --family-weights "choice=2.0,scoring=1.5,risk=1.5"
```

The per-family context budgets are resolved automatically (probability 384,
abstention 640, choice/preference/risk 1024, scoring 2048).

## Honest limitations

- Generated rows are **template-diverse, not open-domain**. They teach
  evidence-grounded verification, evidence-sufficiency, multi-step arithmetic
  and rubric scoring. They are not a substitute for real teacher transcripts.
- A `--teacher-jsonl` path exists for genuine distillation; without a teacher
  API the rows here are programmatic.
- The 10% cap is a policy choice, not a law of nature: keep it only if the real
  dev split improves. If it does not, rebuild with `--max-share 0`.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-dir", default="data/v2")
    parser.add_argument("--out", default="data/v3")
    parser.add_argument("--max-share", type=float, default=0.10)
    parser.add_argument("--max-family-share", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--decontam-ngram", type=int, default=13)
    parser.add_argument("--teacher-jsonl", action="append", default=[])
    parser.add_argument(
        "--family-weights",
        default="",
        help='optional allocation weights, e.g. "choice=1.5,scoring=0.5"',
    )
    parser.add_argument(
        "--no-fix-probability",
        action="store_true",
        help="do not repair the known inverted probability labels",
    )
    parser.add_argument(
        "--no-resplit",
        action="store_true",
        help="keep the original v2 split (do not fix near-duplicate leakage)",
    )
    parser.add_argument("--resplit-threshold", type=float, default=0.5)
    parser.add_argument(
        "--no-decontaminate",
        action="store_true",
        help="keep train rows that share a 13-gram with an evaluation split",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    real = {split: _read(os.path.join(args.real_dir, f"{split}.parquet")) for split in SPLITS}
    print(f"[real] train={len(real['train']):,}")

    repaired = 0
    if not args.no_fix_probability:
        repaired = sum(repair_probability_polarity(real[split]) for split in SPLITS)
        print(f"[labels] repaired {repaired:,} inverted probability rows across all splits")

    resplit_stats: dict[str, Any] = {}
    if not args.no_resplit:
        real, resplit_stats = near_dup_resplit(real, threshold=args.resplit_threshold)
        print(
            f"[resplit] {resplit_stats['groups']:,} near-dup groups over "
            f"{resplit_stats['rows']:,} rows "
            f"({resplit_stats['near_duplicate_rows']:,} near-duplicate rows, "
            f"largest {resplit_stats['largest_group']}); "
            f"moved {resplit_stats['rows_moved']:,}; splits={resplit_stats['splits_after']}"
        )

    decontam_stats: dict[str, Any] = {}
    if not args.no_decontaminate:
        decontam_stats = decontaminate_train(real, ngram=args.decontam_ngram)
        print(
            f"[decontam] dropped {decontam_stats['train_rows_dropped']:,} of "
            f"{decontam_stats['train_rows_before']:,} train rows sharing a "
            f"{args.decontam_ngram}-gram with an evaluation split"
        )

    # The cap is computed from the post-resplit, post-decontamination train
    # counts: both steps change the denominator the 10% share is measured against.
    real_counts = {
        family: count for family, count in Counter(r["family"] for r in real["train"]).items()
    }
    print(f"[real] families after split: {dict(sorted(real_counts.items()))}")

    weights = None
    if args.family_weights:
        weights = {}
        for part in args.family_weights.split(","):
            if part.strip():
                key, value = part.split("=")
                weights[key.strip()] = float(value)

    teacher_rows, teacher_stats = ([], {})
    if args.teacher_jsonl:
        teacher_rows, teacher_stats = _read_teacher(args.teacher_jsonl)
        print(f"[teacher] {teacher_stats}")

    reference = [row for split in ("dev", "calib", "test", "ood") for row in real[split]]
    rows, report = generate(
        real_counts,
        seed=args.seed,
        max_share=args.max_share,
        max_family_share=args.max_family_share,
        weights=weights,
        teacher_rows=teacher_rows,
        reference_rows=reference,
        decontam_size=args.decontam_ngram,
    )
    print(f"[distill] {len(rows):,} rows kept")
    if not rows:
        print(
            f"[distill] warning: 0 rows generated for target share {args.max_share:.0%}; "
            "the real corpus is probably too small for the per-family cap"
        )
    print(f"[distill] {json.dumps(report.as_dict(), indent=2)}")

    train_keys = {row_key(row) for row in real["train"]}
    collisions = sum(1 for row in rows if row_key(row) in train_keys)
    if collisions:
        rows = [row for row in rows if row_key(row) not in train_keys]
        print(f"[dedup] dropped {collisions:,} rows that duplicate a real train row")

    total_train = len(real["train"]) + len(rows)
    share = len(rows) / total_train
    distill_counts = dict(sorted(Counter(row["family"] for row in rows).items()))

    if share > args.max_share + 1e-9:
        raise SystemExit(f"distill share {share:.4f} exceeds cap {args.max_share}")
    for family, count in distill_counts.items():
        family_share = count / max(1, real_counts.get(family, 0) + count)
        if family_share > args.max_family_share + 1e-9:
            raise SystemExit(f"{family}: synthetic share {family_share:.4f} exceeds cap")

    # Every synthetic row must still verify after the merge-time repairs.
    from src.v2.distill import (
        verify_abstention,
        verify_choice,
        verify_probability,
        verify_scoring,
    )

    verifiers = {
        "probability": verify_probability,
        "abstention": verify_abstention,
        "choice": verify_choice,
        "scoring": verify_scoring,
    }
    failures = [row["id"] for row in rows if not verifiers[row["family"]](row)]
    if failures:
        raise SystemExit(f"{len(failures)} synthetic rows failed re-verification after merge")

    forbidden = [row["id"] for row in rows if row["family"] in {"risk", "preference"}]
    if forbidden:
        raise SystemExit(f"forbidden synthetic families present: {len(forbidden)} rows")

    merged = [*real["train"], *rows]
    random.Random(args.seed).shuffle(merged)

    if args.dry_run:
        print(f"[dry-run] would write {args.out}: train={total_train:,} share={share:.2%}")
        return

    os.makedirs(args.out, exist_ok=True)
    train_path = os.path.join(args.out, "train.parquet")
    _write(train_path, merged)
    _write(os.path.join(args.out, "distill.parquet"), rows)
    for split in SPLITS[1:]:
        _write(os.path.join(args.out, f"{split}.parquet"), real[split])

    # Read the written file back: a schema regression must fail loudly, not
    # produce a corpus where synthetic rows look real.
    import pyarrow.parquet as pq

    readback = pq.read_table(train_path).to_pylist()
    if "synthetic" not in readback[0]:
        raise SystemExit("train.parquet lost the 'synthetic' column; refusing to ship")
    synthetic_back = sum(1 for row in readback if row.get("synthetic"))
    if synthetic_back != len(rows):
        raise SystemExit(f"train.parquet has {synthetic_back} synthetic rows, expected {len(rows)}")
    if any(
        row.get("synthetic") for split in SPLITS[1:] for row in {s: real[s] for s in SPLITS}[split]
    ):
        raise SystemExit("evaluation splits must not contain synthetic rows")

    manifest: dict[str, Any] = {
        "real_dir": os.path.abspath(args.real_dir),
        "seed": args.seed,
        "splits": {split: len(members) for split, members in {**real, "train": merged}.items()},
        "real_counts": real_counts,
        "near_dup_resplit": resplit_stats,
        "eval_decontamination": decontam_stats,
        "label_fixes": {
            "probability_polarity_v1": {
                "rows": repaired,
                "reason": "v2 inverted SUPPORTS/REFUTES; gold = 1 - gold on all splits",
            }
        },
        "distill": {
            "rows": len(rows),
            "max_share": args.max_share,
            "max_family_share": args.max_family_share,
            "real_rows": len(real["train"]),
            "total_train_rows": total_train,
            "share_of_train": round(share, 6),
            "per_family": distill_counts,
            # Two different, both useful: how much of that family's merged rows
            # are synthetic, and how the synthetic pool itself is split.
            "share_of_family_merged": {
                family: round(count / (real_counts.get(family, 0) + count), 6)
                for family, count in distill_counts.items()
            },
            "share_of_synthetic_set": {
                family: round(count / max(1, len(rows)), 6)
                for family, count in distill_counts.items()
            },
            # The per-family shares are computed against that family's merged
            # rows, so their base is the four covered families only: risk and
            # preference never receive synthetic rows.
            "share_of_family_merged_base": {
                "covered_real_rows": sum(real_counts.get(family, 0) for family in distill_counts),
                "total_real_rows": len(real["train"]),
            },
            "provenance": dict(Counter(row["provenance"] for row in rows)),
            "shortcut_audit": report.shortcut_audit,
            "report": report.as_dict(),
            "teacher_stats": teacher_stats,
            "policy": {
                "synthetic_risk_rows": 0,
                "synthetic_preference_rows": 0,
                "note": "applies to synthetic rows only; real risk/preference rows are untouched",
            },
            "verification": {
                "independent_reverify_failures": 0,
                "decontamination_ngram_size": args.decontam_ngram,
                "decontaminated_rows": report.decontaminated,
                "reference_rows": len(reference),
            },
        },
        "eval_splits_have_no_synthetic_rows": True,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
    with open(os.path.join(args.out, "distill_report.json"), "w") as handle:
        json.dump(
            {
                "plan": report.plan,
                "final_counts": report.final_counts,
                "per_generator": report.per_generator,
                "teacher": report.teacher,
                "duplicate": report.duplicate,
                "decontaminated": report.decontaminated,
                "share_of_train": share,
                "shortcut_audit": report.shortcut_audit,
            },
            handle,
            indent=2,
        )
    with open(os.path.join(args.out, "README.md"), "w") as handle:
        handle.write(
            _readme(
                out=args.out,
                real_dir=args.real_dir,
                splits=manifest["splits"],
                distill_counts=distill_counts,
                total_train=total_train,
                share=share,
                max_share=args.max_share,
                repaired=repaired,
            )
        )
    print(
        f"[done] {args.out}: train={total_train:,} ({len(rows):,} synthetic, {share:.2%}), "
        f"dev/calib/test/ood real-only"
    )


if __name__ == "__main__":
    main()
