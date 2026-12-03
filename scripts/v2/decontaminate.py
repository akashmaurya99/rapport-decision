"""13-gram decontamination against a benchmark or any reference text.

A 13-gram match is the standard definition of "this benchmark item is in the
training data". This tool scans a corpus and reports (and optionally removes)
any document that shares a 13-gram with the reference set.

    # does the training split contain any held-out test text?
    python -m scripts.v2.decontaminate --parquet data/v3/train.parquet \
        --benchmark data/v3/test.parquet --fail-on-overlap

    # real benchmark files (parquet or jsonl; text field auto-detected)
    python -m scripts.v2.decontaminate --sft-dir data/v3 \
        --benchmark benchmarks/mmlu_test.parquet --out report.json

`--sft-dir` scans every split and writes a report. `--parquet` scans one file and
can write a filtered copy with `--filtered-out`; rewriting a split corpus is a
deliberate rebuild, so it is never the default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.textsim import word_ngrams  # noqa: E402

TEXT_FIELDS = ("text", "state", "question", "prompt", "content", "input")


def _rows(path: str) -> list[dict]:
    if path.endswith(".jsonl"):
        rows = []
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _text_of(row: dict) -> str:
    for field in TEXT_FIELDS:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def reference_grams(paths: list[str], size: int) -> tuple[set[int], int]:
    grams: set[int] = set()
    documents = 0
    for path in paths:
        for row in _rows(path):
            text = _text_of(row)
            if not text:
                continue
            documents += 1
            grams |= word_ngrams(text, size)
    if not grams:
        raise SystemExit("benchmark files contained no usable text")
    return grams, documents


def scan(
    rows: list[dict], grams: set[int], size: int, split: str = ""
) -> tuple[list[dict], int, list[dict]]:
    contaminated: list[dict] = []
    examples: list[dict] = []
    for row in rows:
        text = _text_of(row)
        if not text:
            continue
        overlap = word_ngrams(text, size) & grams
        if not overlap:
            continue
        contaminated.append(row)
        if len(examples) < 5:
            examples.append(
                {
                    "id": str(row.get("id", ""))[:24],
                    "split": split or str(row.get("split", "")),
                    "shared_ngrams": len(overlap),
                    "text": text[:200],
                }
            )
    return contaminated, len(rows), examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", default="")
    parser.add_argument("--parquet", default="")
    parser.add_argument("--benchmark", action="append", required=True)
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--out", default="")
    parser.add_argument("--filtered-out", default="")
    parser.add_argument("--fail-on-overlap", action="store_true")
    args = parser.parse_args()

    if bool(args.sft_dir) == bool(args.parquet):
        raise SystemExit("pass exactly one of --sft-dir / --parquet")
    if len(args.benchmark) > 1 and args.filtered_out:
        raise SystemExit("--filtered-out applies to a single corpus file")

    grams, benchmark_documents = reference_grams(args.benchmark, args.ngram)
    report: dict = {
        "ngram": args.ngram,
        "benchmark_documents": benchmark_documents,
        "benchmark_ngrams": len(grams),
        "splits": {},
    }
    total_documents = 0
    total_contaminated = 0
    contaminated_ids: list[str] = []
    for item in args.benchmark:
        report.setdefault("benchmark_files", []).append(os.path.abspath(item))

    sources: list[tuple[str, list[dict]]] = []
    if args.sft_dir:
        import pyarrow.parquet as pq

        for split in ("train", "dev", "calib", "test", "ood"):
            path = os.path.join(args.sft_dir, f"{split}.parquet")
            if os.path.isfile(path):
                sources.append((split, pq.read_table(path).to_pylist()))
    else:
        sources.append((os.path.basename(args.parquet), _rows(args.parquet)))

    for split, rows in sources:
        contaminated, scanned, examples = scan(rows, grams, args.ngram, split)
        total_documents += scanned
        total_contaminated += len(contaminated)
        contaminated_ids.extend(str(row.get("id", "")) for row in contaminated)
        report["splits"][split] = {
            "documents": scanned,
            "contaminated": len(contaminated),
            "rate": round(len(contaminated) / max(1, scanned), 6),
            "examples": examples,
        }
        print(
            f"[decontam] {split}: {len(contaminated)} / {scanned} documents "
            f"share a {args.ngram}-gram"
        )

    report["documents"] = total_documents
    report["contaminated"] = total_contaminated
    report["contaminated_rate"] = round(total_contaminated / max(1, total_documents), 6)

    if args.filtered_out:
        import pyarrow as pa
        import pyarrow.parquet as pq

        keep = [row for row in sources[0][1] if str(row.get("id", "")) not in set(contaminated_ids)]
        pq.write_table(pa.Table.from_pylist(keep), args.filtered_out)
        report["filtered_rows"] = len(keep)
        print(f"[decontam] wrote {len(keep):,} rows -> {args.filtered_out}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"[decontam] report -> {args.out}")

    if total_contaminated:
        for split, payload in report["splits"].items():
            for example in payload["examples"][:2]:
                print(f"  {split} {example['id']}: {example['shared_ngrams']} shared n-grams")
                print(f"    {example['text'][:110]}")
    if args.fail_on_overlap and total_contaminated:
        raise SystemExit(f"{total_contaminated} contaminated document(s)")
    print("[decontam] clean" if not total_contaminated else "[decontam] overlap found")


if __name__ == "__main__":
    main()
