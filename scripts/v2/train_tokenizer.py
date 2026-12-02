"""Train the RAPPORT v2 byte-level BPE tokenizer from scratch.

Usage::

    python -m scripts.v2.train_tokenizer --data data/v2/train.parquet \
        --out artifacts/v2/tokenizer --vocab-size 16384 --wiki-rows 2000
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.tokenizer import DEFAULT_VOCAB_SIZE, train_tokenizer  # noqa: E402


def corpus_texts(rows: Iterable[dict]) -> Iterable[str]:
    for row in rows:
        yield row["goal"]
        yield row["state"]
        for option in row["options"]:
            yield option


def wikipedia_texts(limit: int) -> Iterable[str]:
    if limit <= 0:
        return
    from datasets import load_dataset

    dataset = load_dataset(
        "wikipedia", "20220301.en", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index >= limit:
            return
        text = record.get("text")
        if isinstance(text, str):
            # Bound each article so one long page cannot dominate the merges.
            yield text[:20_000]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/v2/train.parquet")
    parser.add_argument("--out", default="artifacts/v2/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    parser.add_argument("--wiki-rows", type=int, default=0)
    args = parser.parse_args()

    from scripts.v2.common import read_rows

    rows = read_rows(args.data)
    if not rows:
        raise SystemExit(f"no rows at {args.data}; build the corpus first")
    print(f"tokenizer corpus: {len(rows)} rows + {args.wiki_rows} wikipedia pages")

    def stream() -> Iterable[str]:
        yield from corpus_texts(rows)
        yield from wikipedia_texts(args.wiki_rows)

    tokenizer = train_tokenizer(stream(), args.out, vocab_size=args.vocab_size)
    print(f"tokenizer vocab={tokenizer.vocab_size} saved to {args.out}")


if __name__ == "__main__":
    main()
