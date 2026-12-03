"""Memory-mapped token-shard corpus for from-scratch MLM pretraining.

The pretraining corpus is a flat token stream, not a table of rows: each shard is
a ``uint16`` array of token ids where documents are separated by ``[SEP]``, plus
a ``.npy`` array of cumulative document *end* offsets. Reading it that way is what
makes 1B tokens cheap on a single 24 GB GPU:

* no tokenisation at train time -- the tokenizer already ran once, on CPU;
* no padding between documents -- a training window is a contiguous ``seq``-token
  slice, so every position carries a real token;
* documents inside a window are isolated by ``block_ids``, so packing does not
  let one document attend to another.

Train/dev split
---------------
The split is a function of the **document**, never of the window. Splitting by
window id is wrong when the training length varies: a 2048-token dev window is
four 512-token windows, ~94% of which would also be training windows, so "dev"
loss would be measured on training tokens. Here:

* ``split_of_doc`` is a pure hash of the global document index;
* a training window is used only if **every** document it touches is a train
  document (~1.5% of windows are dropped, so dev documents contribute nothing);
* dev loss is measured on whole held-out documents, padded, sampled once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SPLIT_MULT = 2_654_435_761
_SPLIT_BUCKETS = 1000


@dataclass(frozen=True)
class ShardInfo:
    """One immutable token shard and its document offsets."""

    name: str
    tokens: int
    docs: int
    token_path: Path
    offsets_path: Path


def _head_tail(ids: np.ndarray, budget: int, tail_fraction: float = 0.4) -> np.ndarray:
    """Keep the head and the tail of a document (the conclusion is at the end)."""
    if budget <= 0:
        return ids[:0]
    if ids.size <= budget:
        return ids
    tail = min(int(ids.size), max(1, int(round(budget * tail_fraction))))
    head = max(0, budget - tail)
    return np.concatenate([ids[:head], ids[ids.size - tail :]])


class TokenCorpus:
    """Random access to a sharded ``uint16`` token stream.

    Parameters
    ----------
    directory:
        Corpus root containing ``manifest.json`` and ``shards/``.
    dtype:
        Shard element type. Only ``uint16`` is supported today because the
        16,384-token vocabulary is the reason the corpus fits in 2 GB.
    dev_permille:
        Fraction of **documents** (in thousandths) reserved for dev loss.
    verify:
        Check that every shard's offsets are monotonic and end exactly at the
        shard length. Reads ~7 MB of offsets; cheap and worth it.
    check_sha256:
        Also verify each shard against the manifest digest. Reads the whole
        corpus once (~2 GB, a few seconds) and catches a rebuilt shard that
        happens to keep the same length.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        dtype: str = "uint16",
        dev_permille: int = 15,
        verify: bool = True,
        check_sha256: bool = False,
    ) -> None:
        self.directory = Path(directory)
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"no manifest.json in {self.directory}")
        if dtype != "uint16":
            raise ValueError(f"unsupported shard dtype {dtype!r}; expected 'uint16'")
        self.dtype = np.uint16
        if not 0 <= dev_permille < _SPLIT_BUCKETS:
            raise ValueError("dev_permille must be in [0, 1000)")
        self.dev_permille = int(dev_permille)
        self.manifest = json.loads(manifest_path.read_text())
        self.shards = self._discover_shards()
        if not self.shards:
            raise FileNotFoundError(f"no token shards under {self.directory / 'shards'}")
        self._maps: dict[int, np.memmap] = {}
        self._ends: dict[int, np.ndarray] = {}
        self._window_tables: dict[int, np.ndarray] = {}
        self._doc_cum = np.zeros(len(self.shards) + 1, dtype=np.int64)
        np.cumsum(
            [len(self._doc_ends(index)) for index in range(len(self.shards))],
            out=self._doc_cum[1:],
        )
        if verify:
            self._verify()
        if check_sha256:
            self._verify_digests()
        if not self.manifest.get("finished", False):
            print(f"[corpus] warning: {manifest_path} has finished != true")

    # -- construction --------------------------------------------------------

    def _discover_shards(self) -> list[ShardInfo]:
        shard_dir = self.directory / "shards"
        entries: list[ShardInfo] = []
        for record in self.manifest.get("shards", []):
            name = record.get("file")
            offsets = record.get("offsets")
            if not name or not offsets:
                continue
            token_path = shard_dir / name
            offsets_path = shard_dir / offsets
            if not token_path.is_file() or not offsets_path.is_file():
                raise FileNotFoundError(f"shard missing on disk: {token_path}")
            entries.append(
                ShardInfo(
                    name=name,
                    tokens=int(record.get("tokens", 0)),
                    docs=int(record.get("docs", 0)),
                    token_path=token_path,
                    offsets_path=offsets_path,
                )
            )
        if entries:
            return entries
        for token_path in sorted(shard_dir.glob("tokens_*.bin")):
            offsets_path = token_path.with_name(
                token_path.name.replace("tokens_", "docs_").replace(".bin", ".npy")
            )
            if not offsets_path.is_file():
                raise FileNotFoundError(f"no offsets for {token_path}")
            entries.append(
                ShardInfo(
                    name=token_path.name,
                    tokens=0,
                    docs=0,
                    token_path=token_path,
                    offsets_path=offsets_path,
                )
            )
        return entries

    def _tokens(self, shard: int) -> np.memmap:
        cached = self._maps.get(shard)
        if cached is None:
            cached = np.memmap(self.shards[shard].token_path, dtype=self.dtype, mode="r")
            self._maps[shard] = cached
        return cached

    def _doc_ends(self, shard: int) -> np.ndarray:
        cached = self._ends.get(shard)
        if cached is None:
            cached = np.load(self.shards[shard].offsets_path).astype(np.int64, copy=False)
            self._ends[shard] = cached
        return cached

    def _verify(self) -> None:
        for index, shard in enumerate(self.shards):
            ends = self._doc_ends(index)
            tokens = len(self._tokens(index))
            if ends.size == 0:
                raise ValueError(f"{shard.name}: no document offsets")
            if np.any(np.diff(ends) <= 0):
                raise ValueError(f"{shard.name}: document offsets are not increasing")
            if int(ends[0]) <= 0 or int(ends[-1]) != tokens:
                raise ValueError(
                    f"{shard.name}: offsets end at {int(ends[-1])} but shard has {tokens} tokens"
                )
            if shard.tokens and shard.tokens != tokens:
                raise ValueError(
                    f"{shard.name}: manifest says {shard.tokens} tokens, found {tokens}"
                )

    def _verify_digests(self) -> None:
        import hashlib

        recorded = [(s.get("file"), s.get("sha256")) for s in self.manifest.get("shards", [])]
        recorded = [(name, digest) for name, digest in recorded if name and digest]
        if not recorded:
            print("[corpus] warning: manifest has no per-shard sha256; skipping digest check")
            return
        for name, expected in recorded:
            path = self.directory / "shards" / name
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for block in iter(lambda: handle.read(8 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"{name}: sha256 does not match the manifest")

    # -- introspection -------------------------------------------------------

    @property
    def num_tokens(self) -> int:
        return sum(len(self._tokens(index)) for index in range(len(self.shards)))

    @property
    def num_docs(self) -> int:
        return int(self._doc_cum[-1])

    def window_count(self, seq: int) -> int:
        """Number of non-overlapping ``seq``-token windows over the whole corpus."""
        if seq < 1:
            raise ValueError("seq must be >= 1")
        return int(self._window_table(seq)[-1])

    def _window_table(self, seq: int) -> np.ndarray:
        cached = self._window_tables.get(seq)
        if cached is None:
            per_shard = [
                (len(self._tokens(index)) + seq - 1) // seq for index in range(len(self.shards))
            ]
            table = np.zeros(len(per_shard) + 1, dtype=np.int64)
            np.cumsum(per_shard, out=table[1:])
            self._window_tables[seq] = cached = table
        return cached

    def locate(self, window_id: int, seq: int) -> tuple[int, int]:
        """Map a global window id to ``(shard_index, start_token)``."""
        table = self._window_table(seq)
        if not 0 <= window_id < int(table[-1]):
            raise IndexError(f"window {window_id} outside [0, {int(table[-1])})")
        shard = int(np.searchsorted(table, window_id, side="right") - 1)
        start = int(window_id - table[shard]) * seq
        return shard, start

    def split_of_doc(self, doc_id: int) -> str:
        """Deterministic train/dev assignment for a *document*."""
        bucket = (int(doc_id) * _SPLIT_MULT) % _SPLIT_BUCKETS
        return "dev" if bucket < self.dev_permille else "train"

    def window_docs(self, window_id: int, seq: int) -> tuple[int, int, int]:
        """``(shard, start, last_start)`` for a window; also validates bounds."""
        shard, start = self.locate(window_id, seq)
        return shard, start, min(start + seq, len(self._tokens(shard)))

    def is_train_window(self, window_id: int, seq: int) -> bool:
        """True only if every document touched by the window is a train document."""
        shard, start, stop = self.window_docs(window_id, seq)
        ends = self._doc_ends(shard)
        first = int(np.searchsorted(ends, start, side="right"))
        last = int(np.searchsorted(ends, max(start, stop - 1), side="right"))
        base = int(self._doc_cum[shard])
        for doc in range(first, last + 1):
            if self.split_of_doc(base + doc) != "train":
                return False
        return True

    # -- sampling ------------------------------------------------------------

    def batch(self, window_ids: np.ndarray, seq: int) -> dict[str, np.ndarray]:
        """Materialise training windows into padded ``seq``-long arrays.

        ``block_ids`` are 1-based per-document ids *inside the window*; block 0 is
        never used, so no document sees another through a shared "header" block.
        """
        count = len(window_ids)
        ids = np.zeros((count, seq), dtype=np.int64)
        attention = np.zeros((count, seq), dtype=np.int64)
        blocks = np.zeros((count, seq), dtype=np.int64)
        for row, window_id in enumerate(np.asarray(window_ids, dtype=np.int64).tolist()):
            shard, start, stop = self.window_docs(window_id, seq)
            piece = np.asarray(self._tokens(shard)[start:stop])
            length = piece.size
            ids[row, :length] = piece
            attention[row, :length] = 1
            ends = self._doc_ends(shard)
            positions = np.arange(start, start + length, dtype=np.int64)
            doc = np.searchsorted(ends, positions, side="right")
            blocks[row, :length] = doc - doc[0] + 1
        return {"input_ids": ids, "attention_mask": attention, "block_ids": blocks}

    def document(self, doc_id: int) -> np.ndarray:
        """Token ids of one document (used by the near-duplicate analyser)."""
        if not 0 <= doc_id < self.num_docs:
            raise IndexError(f"doc {doc_id} outside [0, {self.num_docs})")
        shard = int(np.searchsorted(self._doc_cum, doc_id, side="right") - 1)
        doc = doc_id - int(self._doc_cum[shard])
        ends = self._doc_ends(shard)
        start = 0 if doc == 0 else int(ends[doc - 1])
        stop = int(ends[doc])
        return np.asarray(self._tokens(shard)[start:stop])

    def dev_documents(self, limit: int, rng: np.random.Generator) -> np.ndarray:
        """A fixed, sorted list of held-out document ids (sampled once)."""
        total = self.num_docs
        if total < 1:
            raise ValueError("corpus has no documents")
        if self.dev_permille <= 0:
            raise ValueError("dev_permille=0 leaves no held-out documents")
        picked: list[int] = []
        attempts = 0
        cap = max(limit * 200, 10_000)
        while len(picked) < limit and attempts < cap:
            attempts += 1
            draw = int(rng.integers(0, total))
            if self.split_of_doc(draw) == "dev" and draw not in picked:
                picked.append(draw)
        if not picked:
            raise ValueError(
                f"no dev documents found (dev_permille={self.dev_permille}, docs={total}); "
                "increase --dev-permille"
            )
        return np.asarray(sorted(picked), dtype=np.int64)

    def batch_documents(self, doc_ids: np.ndarray, seq: int) -> dict[str, np.ndarray]:
        """Materialise whole documents, padded to ``seq`` (used for dev loss)."""
        count = len(doc_ids)
        ids = np.zeros((count, seq), dtype=np.int64)
        attention = np.zeros((count, seq), dtype=np.int64)
        blocks = np.zeros((count, seq), dtype=np.int64)
        for row, doc_id in enumerate(np.asarray(doc_ids, dtype=np.int64).tolist()):
            shard = int(np.searchsorted(self._doc_cum, doc_id, side="right") - 1)
            doc = doc_id - int(self._doc_cum[shard])
            ends = self._doc_ends(shard)
            start = 0 if doc == 0 else int(ends[doc - 1])
            stop = int(ends[doc])
            piece = np.asarray(self._tokens(shard)[start:stop])
            piece = _head_tail(piece, seq)
            length = piece.size
            ids[row, :length] = piece
            attention[row, :length] = 1
            blocks[row, :length] = 1
        return {"input_ids": ids, "attention_mask": attention, "block_ids": blocks}

    # -- reporting -----------------------------------------------------------

    def stats(self) -> dict[str, object]:
        ids = np.arange(self.num_docs, dtype=np.int64)
        dev = int((((ids * _SPLIT_MULT) % _SPLIT_BUCKETS) < self.dev_permille).sum())
        return {
            "directory": str(self.directory),
            "shards": len(self.shards),
            "tokens": self.num_tokens,
            "docs": self.num_docs,
            "dev_docs": dev,
            "finished": bool(self.manifest.get("finished", False)),
            "dev_permille": self.dev_permille,
        }
