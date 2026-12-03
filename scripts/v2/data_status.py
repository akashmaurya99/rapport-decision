"""Inventory and health check for every training artifact.

One command answers "what data do I have, where is it, and is it consistent?"
before spending GPU hours:

    python -m scripts.v2.data_status
    python -m scripts.v2.data_status --tokens-dir /data/rapport_corpus_1b --sft-dir data/v3

It exits non-zero when a check fails, so it can gate a training run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.data import FAMILY_MAX_LEN  # noqa: E402

SPLITS = ("train", "dev", "calib", "test", "ood")


def _size(path: str) -> str:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if total < 1024 or unit == "TB":
            return f"{total:.1f} {unit}"
        total /= 1024
    return f"{total:.1f} TB"


def check_corpus(directory: str, failures: list[str]) -> None:
    manifest_path = os.path.join(directory, "manifest.json")
    if not os.path.isfile(manifest_path):
        print(f"[corpus] {directory}: no manifest.json (skipped)")
        return
    manifest = json.loads(open(manifest_path).read())
    print(f"[corpus] {directory}")
    print(
        f"  tokens={manifest.get('tokens', 0):,} docs={manifest.get('docs', 0):,} "
        f"shards={len(manifest.get('shards', []))} finished={manifest.get('finished')}"
    )
    if not manifest.get("finished", False):
        failures.append(f"{directory}: manifest finished != true")
    listed = {entry.get("file") for entry in manifest.get("shards", [])}
    on_disk = {
        name for name in os.listdir(os.path.join(directory, "shards")) if name.endswith(".bin")
    }
    missing = sorted(listed - on_disk)
    extra = sorted(on_disk - listed)
    if missing:
        failures.append(f"{directory}: {len(missing)} shards in the manifest are missing")
    if extra:
        print(f"  note: {len(extra)} shard files are not in the manifest")
    sizes = sorted(
        os.path.getsize(os.path.join(directory, "shards", entry["file"]))
        for entry in manifest.get("shards", [])
        if entry.get("file") in on_disk
    )
    if sizes:
        print(f"  shard size: min={sizes[0] / 1e6:.1f} MB max={sizes[-1] / 1e6:.1f} MB")
    print(f"  total={_size(directory)}")


def check_sft(directory: str, failures: list[str]) -> None:
    import pyarrow.parquet as pq

    manifest_path = os.path.join(directory, "manifest.json")
    if not os.path.isfile(manifest_path):
        print(f"[sft] {directory}: no manifest.json (skipped)")
        return
    manifest = json.loads(open(manifest_path).read())
    print(f"[sft] {directory}")
    counts: dict[str, int] = {}
    families: dict[str, Counter[str]] = {}
    synthetic = 0
    risk_synthetic = 0
    preference_synthetic = 0
    for split in SPLITS:
        path = os.path.join(directory, f"{split}.parquet")
        if not os.path.isfile(path):
            failures.append(f"{directory}: missing {split}.parquet")
            continue
        rows = pq.read_table(path).to_pylist()
        counts[split] = len(rows)
        families[split] = Counter(row["family"] for row in rows)
        split_synthetic = sum(1 for row in rows if row.get("synthetic"))
        if split == "train":
            synthetic = split_synthetic
        elif split_synthetic:
            failures.append(f"{directory}/{split}: contains synthetic rows")
        risk_synthetic += sum(1 for row in rows if row.get("synthetic") and row["family"] == "risk")
        preference_synthetic += sum(
            1 for row in rows if row.get("synthetic") and row["family"] == "preference"
        )
    for split, count in counts.items():
        expected = (manifest.get("splits") or {}).get(split)
        if expected is not None and int(expected) != count:
            failures.append(f"{directory}/{split}: manifest says {expected}, found {count}")
        print(f"  {split:<6} {count:>8,} rows  {dict(sorted(families[split].items()))}")
    total = counts.get("train", 0)
    if total:
        print(f"  synthetic in train: {synthetic:,} ({synthetic / total:.2%})")
        if synthetic / total > 0.25:
            failures.append(f"{directory}: synthetic share {synthetic / total:.1%} > 25%")
    if risk_synthetic or preference_synthetic:
        failures.append(
            f"{directory}: synthetic risk={risk_synthetic} preference={preference_synthetic} "
            "(must be zero)"
        )
    distill = manifest.get("distill") or {}
    if distill:
        print(f"  provenance: {distill.get('provenance')}")
        print(f"  verified: {distill.get('verification')}")
        print(f"  share of family (merged): {distill.get('share_of_family_merged')}")
        audit = (distill.get("shortcut_audit") or {}).get("rules") or {}
        for name, payload in audit.items():
            print(f"  shortcut {name}: {payload}")
    resplit = manifest.get("near_dup_resplit") or {}
    if resplit:
        print(
            f"  split: {resplit.get('method')} groups={resplit.get('groups')} "
            f"merged={resplit.get('merged_groups')} moved={resplit.get('rows_moved')} "
            f"largest={resplit.get('largest_group')} dropped_13gram={resplit.get('decontaminated')}"
        )
    report_path = os.path.join(directory, "near_dup_report.json")
    if os.path.isfile(report_path):
        report = json.loads(open(report_path).read())
        print(
            f"  near-dup: cross_split_groups={report.get('cross_split_groups')} "
            f"same_split_groups={report.get('same_split_groups')} "
            f"rate={report.get('near_duplicate_rate')}"
        )
        if int(report.get("cross_split_groups", 0)) > 0:
            failures.append(
                f"{directory}: {report['cross_split_groups']} near-duplicate groups straddle splits"
            )
    else:
        print("  near-dup: no report (run `make near-dup`)")
    fixes = manifest.get("label_fixes") or {}
    if fixes:
        print(f"  label fixes: {fixes}")
    print(f"  total={_size(directory)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens-dir", default="data/rapport_corpus_1b")
    parser.add_argument("--sft-dir", default="data/v3")
    parser.add_argument(
        "--extra-corpus",
        action="append",
        default=[],
        help="additional pretraining corpus roots to report",
    )
    args = parser.parse_args()

    failures: list[str] = []
    print("== pretraining corpora ==")
    for directory in [args.tokens_dir, *args.extra_corpus]:
        if os.path.isdir(directory):
            check_corpus(directory, failures)
        else:
            print(f"[corpus] {directory}: not present (build it on CPU, or mount Drive)")
    print("\n== SFT corpus ==")
    if os.path.isdir(args.sft_dir):
        check_sft(args.sft_dir, failures)
    else:
        print(f"[sft] {args.sft_dir}: not present (run build_distill_corpus)")
    print("\n== per-family context budgets ==")
    for family, budget in FAMILY_MAX_LEN.items():
        print(f"  {family:<12} {budget}")
    print("\n== checks ==")
    if failures:
        for problem in failures:
            print(f"  FAIL {problem}")
        raise SystemExit(1)
    print("  all checks passed")


if __name__ == "__main__":
    main()
