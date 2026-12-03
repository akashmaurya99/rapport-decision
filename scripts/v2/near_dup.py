"""MinHash near-duplicate report for a corpus.

Exact dedup misses paraphrased or lightly edited duplicates, which inflate a
"1B token" corpus and, worse, can put the same document in train and test. This
tool estimates Jaccard similarity with MinHash + banding and reports clusters.

    # SFT corpus (all splits; cross-split pairs are the dangerous ones)
    python -m scripts.v2.near_dup --sft-dir data/v3 --out data/v3/near_dup_report.json

    # pretraining shards (decode with the corpus tokenizer)
    python -m scripts.v2.near_dup --tokens-dir /data/rapport_corpus_1b \
        --limit 200000 --out near_dup_1b.json

It reports; it does not rewrite a corpus. Deleting documents invalidates the
manifest and every checksum, which is a deliberate rebuild, not a side effect.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _sft_texts(directory: str):
    import pyarrow.parquet as pq

    documents: list[tuple[str, str, str]] = []  # (split, id, text)
    for split in ("train", "dev", "calib", "test", "ood"):
        path = os.path.join(directory, f"{split}.parquet")
        if not os.path.isfile(path):
            continue
        for row in pq.read_table(path, columns=["id", "state"]).to_pylist():
            documents.append((split, str(row["id"]), str(row["state"])))
    return documents


def _shard_texts(directory: str, tokenizer_path: str, limit: int):
    from src.v2.tokenizer import V2Tokenizer
    from src.v2.tokens_corpus import TokenCorpus

    corpus = TokenCorpus(directory, dev_permille=15)
    tokenizer = V2Tokenizer.load(tokenizer_path)
    total = corpus.num_docs if limit <= 0 else min(limit, corpus.num_docs)
    documents = []
    for doc_id in range(total):
        documents.append((-1, str(doc_id), tokenizer.decode(corpus.document(doc_id))))
    return documents


def analyse(
    documents: list[tuple[str, str, str]],
    *,
    threshold: float = 0.5,
    num_hashes: int = 64,
    bands: int = 16,
    rows: int = 4,
    seed: int = 13,
) -> dict:
    """Cluster documents by band LSH and report cross-split groups.

    Clustering is bucket-based, not pair-based: a 300-row template group would
    produce 45k pairs and a pair cap would silently truncate the search.
    """
    if len(documents) < 2:
        raise SystemExit("need at least two documents")
    from src.v2.textsim import document_groups

    texts = [text for _, _, text in documents]
    groups, too_short = document_groups(
        texts, num_hashes=num_hashes, seed=seed, bands=bands, rows=rows
    )
    split_of = [split for split, _, _ in documents]

    duplicate_groups = [group for group in groups if len(group) > 1]
    near_duplicate_documents = sum(len(group) - 1 for group in duplicate_groups)
    cross_groups = [
        group for group in duplicate_groups if len({split_of[index] for index in group}) > 1
    ]

    def example(group: list[int]) -> dict:
        left = group[0]
        right = (
            next(index for index in group[1:] if split_of[index] != split_of[left])
            if split_of[left] != split_of[group[1]]
            else group[1]
        )
        return {
            "left": {
                "split": split_of[left],
                "id": documents[left][1],
                "text": documents[left][2][:160],
            },
            "right": {
                "split": split_of[right],
                "id": documents[right][1],
                "text": documents[right][2][:160],
            },
        }

    return {
        "documents": len(documents),
        "analysed": len(documents) - too_short,
        "too_short_to_shingle": too_short,
        "threshold": threshold,
        "bands": bands,
        "rows": rows,
        "groups": len(groups),
        "duplicate_groups": len(duplicate_groups),
        "largest_group": max((len(group) for group in groups), default=0),
        "near_duplicate_documents": near_duplicate_documents,
        "near_duplicate_rate": round(
            near_duplicate_documents / max(1, len(documents) - too_short), 4
        ),
        "cross_split_groups": len(cross_groups),
        "cross_split_documents": sum(len(group) for group in cross_groups),
        "same_split_groups": len(duplicate_groups) - len(cross_groups),
        "interpretation": (
            "same-split groups are expected: one passage can carry several task rows. "
            "cross-split groups are leakage and must be zero."
        ),
        "examples": [example(group) for group in (cross_groups or duplicate_groups)[:5]],
        "params": {"num_hashes": num_hashes, "bands": bands, "rows": rows, "seed": seed},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-dir", default="")
    parser.add_argument("--tokens-dir", default="")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--limit", type=int, default=0, help="0 = every document")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.sft_dir and args.tokens_dir:
        raise SystemExit("choose one of --sft-dir / --tokens-dir")
    if args.sft_dir:
        documents = _sft_texts(args.sft_dir)
        source = args.sft_dir
    elif args.tokens_dir:
        if not args.tokenizer:
            raise SystemExit("--tokens-dir needs --tokenizer")
        documents = _shard_texts(args.tokens_dir, args.tokenizer, args.limit)
        source = args.tokens_dir
    else:
        raise SystemExit("pass --sft-dir or --tokens-dir")

    report = analyse(documents, threshold=args.threshold)
    report["source"] = source
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    if report["examples"]:
        print("\nexamples:")
        for item in report["examples"]:
            print(
                f"  {item['left']['split']}/{item['right']['split']} "
                f"{item['left']['id']} <-> {item['right']['id']}"
            )
            print(f"    {item['left']['text'][:110]}")
            print(f"    {item['right']['text'][:110]}")
    if args.out:
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
