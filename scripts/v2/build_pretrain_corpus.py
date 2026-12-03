"""Build a resumable pretraining corpus as uint16 shards.

Designed for a low-RAM CPU box (Colab free: 2 vCPU / 12 GB) and a persistent
Drive directory. Each shard is immutable and checksummed; the manifest lets a
new session resume by skipping already-consumed documents per source.

Usage:
    python -m scripts.v2.build_pretrain_corpus \
        --out /content/drive/MyDrive/rapport_corpus \
        --tokenizer /content/drive/MyDrive/rapport_corpus/input/tokenizer \
        --domain-parquet /content/drive/MyDrive/rapport_corpus/input/train.parquet \
        --target-tokens 300000000 --shard-tokens 50000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Iterable, Iterator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from src.v2.tokenizer import V2Tokenizer  # noqa: E402

PII = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+|\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){13,19}\b"
)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE = re.compile(r"[ \t]+")
BLANKLINES = re.compile(r"\n{3,}")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL.sub(" ", text)
    text = SPACE.sub(" ", text)
    text = BLANKLINES.sub("\n\n", text)
    return text.strip()


def quality_ok(text: str) -> bool:
    if not 200 <= len(text) <= 200_000:
        return False
    words = WORD.findall(text)
    if len(words) < 50:
        return False
    mean_len = sum(len(w) for w in words) / len(words)
    if not 3.0 <= mean_len <= 12.0:
        return False
    if len(set(w.lower() for w in words)) / len(words) < 0.10:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        repeated = len(lines) - len(set(lines))
        if repeated / len(lines) > 0.20:
            return False
    if PII.search(text):
        return False
    return True


def head_tail(text: str, max_words: int = 1200) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    head = int(max_words * 0.6)
    tail = max_words - head
    return " ".join(words[:head] + ["…"] + words[-tail:])


def chunks(text: str, max_words: int = 1200) -> Iterator[str]:
    words = text.split()
    if len(words) <= max_words:
        yield text
        return
    step = max_words
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + step])
        if len(piece.split()) >= 200:
            yield piece


def doc_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def source_fingerprint(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def iter_domain(path: str, skip_docs: int = 0) -> Iterator[str]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["goal", "state", "options"])
    for index, row in enumerate(table.to_pylist()):
        if index < skip_docs:
            continue
        options = row.get("options") or []
        yield clean(str(row.get("state", "")) + "\n\n" + "\n".join(str(o) for o in options))


def iter_fineweb(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu", "sample-100BT", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text


def iter_wikipedia(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "wikimedia/wikipedia", "20231101.en", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text[:80_000]


def iter_openwebtext(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset("Skylion007/openwebtext", streaming=True, split="train")
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text


def _strip_gutenberg(text: str) -> str:
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start >= 0:
        text = text[start:]
    if end >= 0:
        text = text[:end]
    return text


def iter_pg19(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset("emozilla/pg19", "default", streaming=True, split="train")
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield _strip_gutenberg(text)


def iter_pes2o(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "NoahEJ/peS2o-over-2048-tokens", "default", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text


def iter_arxiv(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "emozilla/dolma-v1_7-arxiv", "default", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text


def iter_gutenberg(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "sedthh/gutenberg_english", "default", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("TEXT")
        if isinstance(text, str):
            yield _strip_gutenberg(text)


def iter_openwebmath(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "open-web-math/open-web-math", "default", streaming=True, split="train"
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text


def iter_s2orc(skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        "AlgorithmicResearchGroup/s2orc_full",
        "default",
        streaming=True,
        split="train",
        columns=["text"],
    )
    for index, record in enumerate(dataset):
        if index < skip_docs:
            continue
        text = record.get("text")
        if isinstance(text, str):
            yield text


SOURCES = {
    "domain": (iter_domain, "v3-domain"),
    "fineweb": (iter_fineweb, "HuggingFaceFW/fineweb-edu sample-100BT (ODC-BY-1.0)"),
    "wikipedia": (iter_wikipedia, "wikimedia/wikipedia 20231101.en (CC-BY-SA-4.0)"),
    "openwebtext": (iter_openwebtext, "Skylion007/openwebtext (CC0 packaging)"),
    "pg19": (iter_pg19, "emozilla/pg19 (Apache-2.0)"),
    "pes2o": (iter_pes2o, "NoahEJ/peS2o-over-2048-tokens (ODC-BY inherited)"),
    "arxiv": (iter_arxiv, "emozilla/dolma-v1_7-arxiv (ODC-BY)"),
    "gutenberg": (iter_gutenberg, "sedthh/gutenberg_english (MIT)"),
    "openwebmath": (iter_openwebmath, "open-web-math/open-web-math (ODC-BY)"),
    "s2orc": (iter_s2orc, "AlgorithmicResearchGroup/s2orc_full (ODC-BY)"),
}


# ---------------------------------------------------------------------------
# Shard writer
# ---------------------------------------------------------------------------


class ShardWriter:
    def __init__(
        self,
        out_dir: Path,
        tokenizer: V2Tokenizer,
        shard_tokens: int,
        target_tokens: int,
    ) -> None:
        self.out = out_dir
        self.shards_dir = out_dir / "shards"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.tok = tokenizer
        self.shard_tokens = shard_tokens
        self.target_tokens = target_tokens
        self.manifest_path = out_dir / "manifest.json"
        self.manifest = self._load_manifest()
        self.buffer: list[int] = []
        self.doc_ends: list[int] = []
        self.shard_index = len(self.manifest.get("shards", []))
        self.tokens = int(self.manifest.get("tokens", 0))
        self.docs = int(self.manifest.get("docs", 0))
        self.seen_hashes = set()
        self.seen_prefix = set()

    def _load_manifest(self) -> dict:
        if self.manifest_path.is_file():
            payload = json.loads(self.manifest_path.read_text())
            print(
                f"[resume] {payload.get('tokens', 0)} tokens, "
                f"{len(payload.get('shards', []))} shards",
                flush=True,
            )
            return payload
        return {
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tokenizer_sha256": source_fingerprint(str(self.out / "input/tokenizer/tokenizer.json"))
            if (self.out / "input/tokenizer/tokenizer.json").is_file()
            else None,
            "vocab_size": self.tok.vocab_size,
            "shard_tokens": self.shard_tokens,
            "target_tokens": self.target_tokens,
            "shards": [],
            "sources": {},
            "tokens": 0,
            "docs": 0,
        }

    def add(self, text: str) -> bool:
        if self.tokens >= self.target_tokens:
            return False
        added = False
        for piece in chunks(clean(text), 1200):
            if self.tokens >= self.target_tokens:
                break
            if len(self.buffer) >= self.shard_tokens:
                self.flush()
            piece = clean(piece)
            if not quality_ok(piece):
                continue
            key = doc_hash(piece)
            prefix = doc_hash(piece[:256])
            if key in self.seen_hashes or prefix in self.seen_prefix:
                continue
            ids = self.tok.encode_text(piece)
            if not ids:
                continue
            ids = ids[:2048]
            self.seen_hashes.add(key)
            self.seen_prefix.add(prefix)
            self.buffer.extend(int(i) for i in ids)
            self.buffer.append(int(self.tok.sep_id))
            self.doc_ends.append(len(self.buffer))
            self.tokens += len(ids) + 1
            self.docs += 1
            added = True
        return added

    def flush(self) -> None:
        if not self.buffer:
            return
        index = self.shard_index
        bin_path = self.shards_dir / f"tokens_{index:05d}.bin"
        idx_path = self.shards_dir / f"docs_{index:05d}.npy"
        arr = np.asarray(self.buffer, dtype=np.uint16)
        offsets = np.asarray(self.doc_ends, dtype=np.int32)
        tmp_bin = bin_path.with_suffix(".bin.tmp")
        tmp_idx = idx_path.with_suffix(".npy.tmp.npy")
        arr.tofile(tmp_bin)
        with open(tmp_idx, "wb") as handle:
            np.save(handle, offsets)
        os.replace(tmp_bin, bin_path)
        os.replace(tmp_idx, idx_path)
        sha = source_fingerprint(str(bin_path))
        self.manifest.setdefault("shards", []).append(
            {
                "file": bin_path.name,
                "offsets": idx_path.name,
                "tokens": int(arr.size),
                "docs": int(offsets.size),
                "sha256": sha,
            }
        )
        self.manifest["tokens"] = self.tokens
        self.manifest["docs"] = self.docs
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2))
        print(
            f"[shard {index}] {arr.size} tokens, {offsets.size} docs -> {bin_path.name}",
            flush=True,
        )
        self.buffer = []
        self.doc_ends = []
        self.shard_index += 1

    def close(self) -> None:
        self.flush()
        self.manifest["tokens"] = self.tokens
        self.manifest["docs"] = self.docs
        self.manifest["finished"] = self.tokens >= self.target_tokens
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--domain-parquet", default="")
    parser.add_argument("--target-tokens", type=int, default=300_000_000)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--domain-quota", type=int, default=75_000_000)
    parser.add_argument("--fineweb-quota", type=int, default=120_000_000)
    parser.add_argument("--wikipedia-quota", type=int, default=60_000_000)
    parser.add_argument("--openwebtext-quota", type=int, default=90_000_000)
    parser.add_argument("--pg19-quota", type=int, default=0)
    parser.add_argument("--pes2o-quota", type=int, default=0)
    parser.add_argument("--arxiv-quota", type=int, default=0)
    parser.add_argument("--gutenberg-quota", type=int, default=0)
    parser.add_argument("--openwebmath-quota", type=int, default=0)
    parser.add_argument("--s2orc-quota", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = V2Tokenizer.load(args.tokenizer)
    writer = ShardWriter(out, tokenizer, args.shard_tokens, args.target_tokens)

    plan = [
        ("domain", args.domain_quota),
        ("fineweb", args.fineweb_quota),
        ("wikipedia", args.wikipedia_quota),
        ("openwebtext", args.openwebtext_quota),
        ("pg19", args.pg19_quota),
        ("pes2o", args.pes2o_quota),
        ("arxiv", args.arxiv_quota),
        ("gutenberg", args.gutenberg_quota),
        ("openwebmath", args.openwebmath_quota),
        ("s2orc", args.s2orc_quota),
    ]
    plan = [(name, quota) for name, quota in plan if quota > 0]
    for name, quota in plan:
        if writer.tokens >= args.target_tokens:
            break
        state = writer.manifest.setdefault("sources", {}).setdefault(
            name, {"docs": 0, "raw_docs": 0, "tokens": 0, "license": SOURCES[name][1]}
        )
        skip = int(state.get("raw_docs", 0))
        produced = int(state.get("tokens", 0))
        print(f"[source {name}] resume docs={skip} tokens={produced} quota={quota}", flush=True)
        if name == "domain" and not args.domain_parquet:
            print("[source domain] skipped: no --domain-parquet", flush=True)
            continue
        iterator = (
            SOURCES[name][0](args.domain_parquet, skip_docs=skip)
            if name == "domain"
            else SOURCES[name][0](skip_docs=skip)
        )
        for text in iterator:
            if writer.tokens >= args.target_tokens or produced >= quota:
                break
            state["raw_docs"] = int(state.get("raw_docs", 0)) + 1
            before = writer.tokens
            if writer.add(text):
                state["docs"] = int(state.get("docs", 0)) + 1
                state["tokens"] = produced + (writer.tokens - before)
                produced = state["tokens"]
            if state["raw_docs"] % 2000 == 0:
                writer.manifest["sources"][name] = state
                writer.manifest_path.write_text(json.dumps(writer.manifest, indent=2))
                print(
                    f"[source {name}] raw={state['raw_docs']} kept={state['docs']} "
                    f"tokens={state['tokens']}",
                    flush=True,
                )
        writer.manifest["sources"][name] = state
        writer.manifest_path.write_text(json.dumps(writer.manifest, indent=2))
        print(f"[source {name}] done tokens={state['tokens']}", flush=True)

    writer.close()
    print(
        f"[done] tokens={writer.tokens} docs={writer.docs} shards={writer.shard_index}",
        flush=True,
    )


if __name__ == "__main__":
    main()
