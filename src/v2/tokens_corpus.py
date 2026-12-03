"""Memory-mapped token-shard corpus for from-scratch MLM pretraining.

The pretraining corpus is a flat token stream, not a table of rows: each shard is
a ``uint16`` array of token ids where documents are separated by ``[SEP]``, plus a
``.npy`` array of cumulative document *end* offsets. Reading it that way is what
makes 1B tokens cheap on a single 24 GB GPU:

* no tokenisation at train time -- the tokenizer already ran once, on CPU;
* no padding between documents -- a training sample is a contiguous ``seq``-token
  window, so every position carries a real token;
* documents inside a window are isolated by ``block_ids``, so packing does not
  let one document attend to another.

The class only returns NumPy arrays; the training script owns the torch tensors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Multiplicative hash used to assign windows to the dev split. Keeping the split
# a pure function of the window id means it survives restarts and shard rebuilds
# with identical boundaries.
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
        Fraction of sequence windows (in thousandths) reserved for dev loss.
    verify:
        Check that every shard's offsets are monotonic and end exactly at the
        shard length. Reads ~7 MB of offsets; cheap and worth it.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        dtype: str = "uint16",
        dev_permille: int = 15,
        verify: bool = True,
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
        if verify:
            self._verify()
        if not self.manifest.get("finished", False):
            # A partially built corpus is still usable for a smoke test, but the
            # caller should know the manifest says it is not final.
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
        # Manifest without a shard list: fall back to the on-disk naming scheme.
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
            cached = np.memmap(
                self.shards[shard].token_path, dtype=self.dtype, mode="r"
            )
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

    # -- introspection -------------------------------------------------------

    @property
    def num_tokens(self) -> int:
        return sum(len(self._tokens(index)) for index in range(len(self.shards)))

    @property
    def num_docs(self) -> int:
        return sum(len(self._doc_ends(index)) for index in range(len(self.shards)))

    def window_count(self, seq: int) -> int:
        """Number of non-overlapping ``seq``-token windows over the whole corpus."""
        if seq < 1:
            raise ValueError("seq must be >= 1")
        return int(self._window_table(seq)[-1])

    def _window_table(self, seq: int) -> np.ndarray:
        cached = self._window_tables.get(seq)
        if cached is None:
            per_shard = [
                (len(self._tokens(index)) + seq - 1) // seq
                for index in range(len(self.shards))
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

    def split_of(self, window_id: int) -> str:
        """Deterministic train/dev assignment for a window id."""
        bucket = (int(window_id) * _SPLIT_MULT) % _SPLIT_BUCKETS
        return "dev" if bucket < self.dev_permille else "train"

    # -- sampling ------------------------------------------------------------

    def sample_window_ids(
        self,
        seq: int,
        count: int,
        generator: "np.random.Generator",
        split: str = "train",
    ) -> np.ndarray:
        """Sample ``count`` window ids assigned to ``split`` (with replacement)."""
        if split not in {"train", "dev"}:
            raise ValueError(f"unknown split {split!r}")
        if count < 1:
            raise ValueError("count must be >= 1")
        total = self.window_count(seq)
        drawn = generator.integers(0, total, size=count * 2)
        keep = np.asarray([w for w in drawn.tolist() if self.split_of(w) == split], dtype=np.int64)
        while keep.size < count:
            extra = generator.integers(0, total, size=count)
            keep = np.concatenate(
                [keep, [w for w in extra.tolist() if self.split_of(w) == split]]
            )
        return keep[:count]

    def batch(self, window_ids: np.ndarray, seq: int) -> dict[str, np.ndarray]:
        """Materialise windows into padded ``seq``-long arrays.

        Returns ``input_ids``, ``attention_mask`` and ``block_ids``. ``block_ids``
        are 1-based per-document ids *inside the window*; block 0 is never used,
        so no document sees another through a shared "header" block.
        """
        count = len(window_ids)
        ids = np.zeros((count, seq), dtype=np.int64)
        attention = np.zeros((count, seq), dtype=np.int64)
        blocks = np.zeros((count, seq), dtype=np.int64)
        for row, window_id in enumerate(np.asarray(window_ids, dtype=np.int64).tolist()):
            shard, start = self.locate(window_id, seq)
            stream = self._tokens(shard)
            piece = np.asarray(stream[start : start + seq])
            length = piece.size
            ids[row, :length] = piece
            attention[row, :length] = 1
            ends = self._doc_ends(shard)
            positions = np.arange(start, start + length, dtype=np.int64)
            doc = np.searchsorted(ends, positions, side="right")
            blocks[row, :length] = doc - doc[0] + 1
        return {"input_ids": ids, "attention_mask": attention, "block_ids": blocks}

    # -- reporting -----------------------------------------------------------

    def stats(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "shards": len(self.shards),
            "tokens": self.num_tokens,
            "docs": self.num_docs,
            "finished": bool(self.manifest.get("finished", False)),
            "dev_permille": self.dev_permille,
        }
