"""Self-supervised masked-language-model pretraining for RAPPORT v2.

This is *our* pretraining: random initialisation, our tokenizer, our corpus,
and the **same sequence layout** the supervised stage uses. That matters: the
`[DEC]` slot is the only input to every prediction head, so pretraining must
put it in distribution. v1-style raw-text pretraining leaves it cold.

Two data paths:

* ``--tokens-dir`` -- the sharded 1B/300M token stream built by
  ``scripts/v2/build_pretrain_corpus.py``. Windows are packed, so there is no
  padding waste, and ``block_ids`` isolate documents inside a window.
* ``--data`` -- the legacy parquet path that encodes the SFT corpus rows.

Objective: masked language modelling over content tokens (20% mask, 80/10/10),
with markers, task tokens and `[DEC]` never masked.

Usage::

    # 1B-token run on one 4090: mixed 512..2048 context, then 2048-only tail
    python -m scripts.v2.pretrain_mlm --tokens-dir /data/rapport_corpus_1b \
        --tokenizer /data/rapport_corpus_1b/input/tokenizer \
        --out runs/v2b/pretrain.pt --tokens-target 1000000000 \
        --batch 24 --accum 3 --dtype bfloat16 --compile

    # legacy row path
    python -m scripts.v2.pretrain_mlm --data data/v2/train.parquet \
        --tokenizer artifacts/v2/tokenizer --out runs/v2/pretrain.pt \
        --steps 6000 --batch 16 --accum 4 --seq 512
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.v2.config import V2Config  # noqa: E402
from src.v2.data import encode_row  # noqa: E402
from src.v2.model import RapportV2, RMSNorm  # noqa: E402
from src.v2.tokenizer import SPECIAL_TOKENS, V2Tokenizer  # noqa: E402

NUM_SPECIALS = len(SPECIAL_TOKENS)


# ---------------------------------------------------------------------------
# Legacy row path: encode SFT rows and flatten into arrays
# ---------------------------------------------------------------------------


def build_token_stream(
    rows: list[dict[str, Any]],
    tokenizer: V2Tokenizer,
    seq: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode rows in the SFT layout and flatten into arrays."""
    ids_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    block_parts: list[np.ndarray] = []
    lengths: list[int] = []
    for row in rows:
        try:
            encoded = encode_row(row, tokenizer, max_len=seq)
        except Exception:
            continue
        ids_parts.append(np.asarray(encoded.input_ids, dtype=np.int32))
        pos_parts.append(np.asarray(encoded.position_ids, dtype=np.int32))
        block_parts.append(np.asarray(encoded.block_ids, dtype=np.int32))
        lengths.append(encoded.length)
    if not ids_parts:
        raise SystemExit("no sequences produced; check the corpus and tokenizer")
    return (
        np.concatenate(ids_parts),
        np.concatenate(pos_parts),
        np.concatenate(block_parts),
        np.asarray(lengths, dtype=np.int32),
    )


def _batch(
    index: torch.Tensor,
    flat_ids: np.ndarray,
    flat_pos: np.ndarray,
    flat_block: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    seq: int,
) -> dict[str, torch.Tensor]:
    batch = len(index)
    ids = torch.zeros((batch, seq), dtype=torch.long)
    attention = torch.zeros((batch, seq), dtype=torch.long)
    positions = torch.zeros((batch, seq), dtype=torch.long)
    blocks = torch.zeros((batch, seq), dtype=torch.long)
    for row, sample in enumerate(index.tolist()):
        start = int(offsets[sample])
        length = min(int(lengths[sample]), seq)
        ids[row, :length] = torch.from_numpy(flat_ids[start : start + length].astype(np.int64))
        positions[row, :length] = torch.from_numpy(
            flat_pos[start : start + length].astype(np.int64)
        )
        blocks[row, :length] = torch.from_numpy(flat_block[start : start + length].astype(np.int64))
        attention[row, :length] = 1
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "position_ids": positions,
        "block_ids": blocks,
    }


# ---------------------------------------------------------------------------
# Batch sources
# ---------------------------------------------------------------------------


class RowBatchSource:
    """Samples encoded SFT rows (single fixed sequence length)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: V2Tokenizer,
        seq: int,
        seed: int,
        dev_fraction: float = 0.02,
    ) -> None:
        flat_ids, flat_pos, flat_block, lengths = build_token_stream(rows, tokenizer, seq)
        offsets = np.zeros(len(lengths), dtype=np.int64)
        np.cumsum(lengths[:-1], out=offsets[1:])
        order = np.random.default_rng(seed).permutation(len(lengths))
        dev_count = min(max(64, int(dev_fraction * len(lengths))), max(1, len(lengths) - 1))
        self._dev = torch.from_numpy(order[:dev_count].astype(np.int64))
        self._train = torch.from_numpy(order[dev_count:].astype(np.int64))
        self._flat = (flat_ids, flat_pos, flat_block, offsets, lengths)
        self._seq = seq
        self.dev_seq = seq
        self.stats = {
            "source": "rows",
            "sequences": int(len(lengths)),
            "tokens": int(lengths.sum()),
            "seq": seq,
            "dev_sequences": int(dev_count),
        }

    def sample(
        self,
        batch: int,
        seq: int,
        generator: torch.Generator,
        split: str = "train",
    ) -> dict[str, torch.Tensor]:
        if seq != self._seq:
            raise ValueError(f"row source is fixed at seq={self._seq}, got {seq}")
        pool = self._dev if split == "dev" else self._train
        index = pool[torch.randint(0, len(pool), (batch,), generator=generator)]
        flat_ids, flat_pos, flat_block, offsets, lengths = self._flat
        return _batch(index, flat_ids, flat_pos, flat_block, offsets, lengths, seq)

    def dev_batch(self, index: int, batch: int, seq: int) -> dict[str, torch.Tensor]:
        """Deterministic dev batch: the same documents every evaluation."""
        offset = torch.arange(index * batch, index * batch + batch) % len(self._dev)
        flat_ids, flat_pos, flat_block, offsets, lengths = self._flat
        return _batch(self._dev[offset], flat_ids, flat_pos, flat_block, offsets, lengths, seq)


class LazyRowSource:
    """Encodes SFT-layout rows on the fly for a small share of micro-batches.

    The raw token stream contains no `[CLS]`, `[GOAL]`, `[STATE]`, `[OPT]`,
    `[DEC]` or `<task:*>` tokens and never exercises the model's block-0 header,
    so without this mix the decision slots would start SFT from a random
    embedding and the header attention pattern would be unseen. Encoding is done
    per batch (a few milliseconds) instead of materialising the whole corpus.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: V2Tokenizer,
        seed: int,
        dev_fraction: float = 0.02,
    ) -> None:
        by_family: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_family.setdefault(row["family"], []).append(row)
        self._families = sorted(by_family)
        self._by_family = by_family
        self._tokenizer = tokenizer
        self._dev: dict[str, list[dict[str, Any]]] = {}
        self._train: dict[str, list[dict[str, Any]]] = {}
        rng = np.random.default_rng(seed)
        for family, members in by_family.items():
            order = rng.permutation(len(members))
            dev_count = max(1, int(dev_fraction * len(members)))
            self._dev[family] = [members[i] for i in order[:dev_count]]
            self._train[family] = [members[i] for i in order[dev_count:]] or self._dev[family]
        self.dev_seq = 0
        self.stats = {"source": "layout-rows", "rows": len(rows), "families": self._families}

    def sample(
        self,
        batch: int,
        seq: int,
        generator: torch.Generator,
        split: str = "train",
    ) -> dict[str, torch.Tensor]:
        from src.v2.data import collate

        pool = self._dev if split == "dev" else self._train
        family = self._families[
            int(torch.randint(0, len(self._families), (1,), generator=generator))
        ]
        rows = pool[family]
        index = torch.randint(0, len(rows), (batch,), generator=generator).tolist()
        collated = collate([rows[i] for i in index], self._tokenizer, max_len=seq)
        return {
            key: collated[key]
            for key in ("input_ids", "attention_mask", "position_ids", "block_ids")
        }

    def dev_batch(self, index: int, batch: int, seq: int) -> dict[str, torch.Tensor]:
        raise NotImplementedError("layout source does not provide dev batches")


class SelfSupLayoutSource:
    """SFT-layout rows built from the token stream, with no external data.

    The raw stream has no decision structure. For a small share of micro-batches
    this builds a real choice row: take a window, cut it, and ask which of four
    continuations actually follows the context (one true, three from other
    windows). It is passed through ``collate`` so the layout, block ids and
    ``[DEC]`` slots are exactly the ones SFT uses. Self-supervised, no labels
    invented, no safety data.
    """

    def __init__(self, corpus, tokenizer: V2Tokenizer, seed: int = 13) -> None:
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.dev_seq = 0
        self.stats = {"source": "layout-selfsup", "window": "context + 4 continuations"}

    def _window(self, seq: int, generator: torch.Generator) -> np.ndarray:
        total = self.corpus.window_count(seq)
        window_id = int(torch.randint(0, total, (1,), generator=generator))
        arrays = self.corpus.batch([window_id], seq)
        ids = arrays["input_ids"][0]
        mask = arrays["attention_mask"][0] == 1
        return np.asarray(ids[mask])

    def _row(self, seq: int, generator: torch.Generator) -> dict[str, Any]:
        # Bounded loops: decoded random segments can strip to empty or repeat,
        # and an unbounded "find four unique options" loop can spin forever.
        for _ in range(6):
            base = self._window(seq, generator)
            cut = max(16, base.size // 2)
            option_length = max(8, (base.size - cut) // 4)
            context = base[:cut]
            options: list[str] = []
            for _attempt in range(12):
                if not options:
                    candidate = base[cut : cut + option_length]
                else:
                    other = self._window(seq, generator)
                    candidate = other[cut : cut + option_length]
                if candidate.size == 0:
                    continue
                text = self.tokenizer.decode(np.asarray(candidate).tolist()).strip()
                if text and text not in options:
                    options.append(text)
                if len(options) == 4:
                    break
            if len(options) >= 2:
                break
        else:
            raise RuntimeError("could not build a layout row with two distinct options")

        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
        order = rng.permutation(len(options))
        shuffled = [options[i] for i in order]
        gold = int(np.where(order == 0)[0][0])
        state = self.tokenizer.decode(np.asarray(context).tolist())
        return {
            "id": f"selfsup-{int(torch.randint(0, 2**31 - 1, (1,), generator=generator))}",
            "family": "choice",
            "goal": "Select the continuation that follows the passage.",
            "state": state,
            "options": shuffled,
            "labels": {"gold": gold},
            "source": "rapport-selfsup-layout",
            "license": "project-generated",
            "group": "selfsup",
            "split": "train",
        }

    def sample(
        self,
        batch: int,
        seq: int,
        generator: torch.Generator,
        split: str = "train",
    ) -> dict[str, torch.Tensor]:
        from src.v2.data import collate

        rows = [self._row(seq, generator) for _ in range(batch)]
        collated = collate(rows, self.tokenizer, max_len=seq)
        return {
            key: collated[key]
            for key in ("input_ids", "attention_mask", "position_ids", "block_ids")
        }

    def dev_batch(self, index: int, batch: int, seq: int) -> dict[str, torch.Tensor]:
        raise NotImplementedError("layout source does not provide dev batches")


class ShardBatchSource:
    """Packed training windows and whole-document dev batches."""

    def __init__(
        self,
        tokens_dir: str,
        *,
        dev_permille: int = 15,
        seed: int = 13,
        dev_seq: int = 2048,
        dev_docs: int = 768,
        check_sha256: bool = False,
    ) -> None:
        from src.v2.tokens_corpus import TokenCorpus

        self.corpus = TokenCorpus(tokens_dir, dev_permille=dev_permille, check_sha256=check_sha256)
        self.dev_seq = int(dev_seq)
        # One fixed dev list: a re-sampled dev set every eval makes the curve
        # non-comparable and consumes the training generator.
        self._dev_ids = self.corpus.dev_documents(dev_docs, np.random.default_rng(seed))
        self.stats = {
            "source": "shards",
            **self.corpus.stats(),
            "dev_docs_sampled": int(len(self._dev_ids)),
        }

    def _train_ids(self, seq: int, count: int, generator: torch.Generator) -> np.ndarray:
        total = self.corpus.window_count(seq)
        if total < 1:
            raise RuntimeError("corpus has no windows")
        picked: list[int] = []
        drawn = 0
        cap = count * 500 + 2000
        while len(picked) < count and drawn < cap:
            take = max(64, (count - len(picked)) * 2)
            ids = torch.randint(0, total, (take,), generator=generator).tolist()
            drawn += take
            picked.extend(w for w in ids if self.corpus.is_train_window(w, seq))
        if len(picked) < count:
            raise RuntimeError(
                f"could not draw {count} train windows from {total} (dev_permille="
                f"{self.corpus.dev_permille}); lower --dev-permille"
            )
        return np.asarray(picked[:count], dtype=np.int64)

    def sample(
        self,
        batch: int,
        seq: int,
        generator: torch.Generator,
        split: str = "train",
    ) -> dict[str, torch.Tensor]:
        if split != "train":
            raise ValueError("use dev_batch for dev loss")
        arrays = self.corpus.batch(self._train_ids(seq, batch, generator), seq)
        out = {key: torch.from_numpy(value) for key, value in arrays.items()}
        out["position_ids"] = (
            torch.arange(seq, dtype=torch.long).unsqueeze(0).expand(batch, seq).contiguous()
        )
        return out

    def dev_batch(self, index: int, batch: int, seq: int) -> dict[str, torch.Tensor]:
        start = (index * batch) % len(self._dev_ids)
        rolled = np.roll(self._dev_ids, -start)
        ids = np.resize(rolled, batch)
        arrays = self.corpus.batch_documents(ids, seq)
        out = {key: torch.from_numpy(value) for key, value in arrays.items()}
        out["position_ids"] = (
            torch.arange(seq, dtype=torch.long).unsqueeze(0).expand(batch, seq).contiguous()
        )
        return out


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


def mlm_mask(
    ids: torch.Tensor,
    pad_id: int,
    mask_id: int,
    vocab_size: int,
    generator: torch.Generator,
    rate: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask content tokens only; markers and `[DEC]` stay visible."""
    masked = ids.clone()
    labels = ids.clone()
    # The generator is CPU-owned; draw on CPU and move the mask to the token
    # device. (On CUDA, mixing a CPU generator with a CUDA tensor raises.)
    content = ids >= NUM_SPECIALS
    selected = (
        torch.bernoulli(torch.full(ids.shape, rate), generator=generator).bool().to(ids.device)
    )
    selected &= content
    labels[~selected] = -100
    if not selected.any():
        return masked, labels
    draw = torch.rand(ids.shape, generator=generator).to(ids.device)
    replace = selected & (draw < 0.8)
    random_slot = selected & (draw >= 0.8) & (draw < 0.9)
    masked[replace] = mask_id
    if random_slot.any():
        random_ids = torch.randint(
            NUM_SPECIALS, vocab_size, (int(random_slot.sum()),), generator=generator
        ).to(ids.device)
        masked[random_slot] = random_ids
    return masked, labels


class MLMTrainModule(nn.Module):
    """Trunk + MLM head as one module, so DDP has a single forward to hook.

    The loss is computed on masked positions only; materialising [B, T, vocab]
    logits would be ~3 GB at seq 2048.
    """

    def __init__(self, model: "RapportV2", head: "MLMHead") -> None:
        super().__init__()
        # Only the submodules MLM actually trains. Passing the whole RapportV2
        # would register family_embedding, fusion and the three decision heads,
        # none of which receive a gradient in MLM, and DDP refuses to continue
        # once it finds parameters that never contributed to the loss.
        self.token_embedding = model.token_embedding
        self.blocks = model.blocks
        self.norm = model.norm
        self.dropout = model.dropout
        self.head = head
        self.d_model = model.config.d_model
        self.head.decoder.weight = self.token_embedding.weight

    def encode(
        self,
        input_ids: torch.Tensor,
        attention: torch.Tensor,
        position_ids: torch.Tensor,
        block_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.dropout(self.token_embedding(input_ids))
        for block in self.blocks:
            hidden = block(hidden, attention, position_ids, block_ids)
        return self.norm(hidden)

    def forward(
        self,
        masked: torch.Tensor,
        attention: torch.Tensor,
        position_ids: torch.Tensor,
        block_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encode(masked, attention, position_ids, block_ids)
        flat = labels.reshape(-1)
        keep = flat != -100
        if not bool(keep.any()):
            return hidden.sum() * 0.0
        logits = self.head(hidden.reshape(-1, self.d_model)[keep])
        return F.cross_entropy(logits.float(), flat[keep])


class MLMHead(nn.Module):
    def __init__(self, config: V2Config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.norm = RMSNorm(config.d_model)
        self.decoder = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.norm(F.gelu(self.dense(hidden))))


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _atomic_save(payload: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Schedule helpers
# ---------------------------------------------------------------------------


def parse_seq_plan(spec: str, default_seq: int) -> list[tuple[int, float]]:
    """Parse ``"512:0.35,2048:0.65"`` into ``[(seq, weight), ...]``."""
    spec = (spec or "").strip()
    if not spec:
        return [(default_seq, 1.0)]
    plan: list[tuple[int, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            raw_seq, raw_weight = part.split(":", 1)
            seq, weight = int(raw_seq), float(raw_weight)
        else:
            seq, weight = int(part), 1.0
        if seq < 32:
            raise SystemExit(f"--seq-plan: {seq} is too short")
        if weight <= 0:
            raise SystemExit(f"--seq-plan: weight for {seq} must be > 0")
        plan.append((seq, weight))
    if not plan:
        raise SystemExit("--seq-plan is empty")
    total = sum(weight for _, weight in plan)
    return [(seq, weight / total) for seq, weight in plan]


def load_config(tokenizer: V2Tokenizer, max_seq: int) -> V2Config:
    """Pick the model width for the tokenizer, ignoring a narrower checkpoint cap."""
    return V2Config(vocab_size=tokenizer.vocab_size, max_len=max(768, max_seq))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/v2/train.parquet")
    parser.add_argument(
        "--tokens-dir",
        default="",
        help="sharded token stream (manifest.json + shards/); takes precedence over --data",
    )
    parser.add_argument("--tokenizer", default="artifacts/v2/tokenizer")
    parser.add_argument("--out", default="runs/v2/pretrain.pt")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument(
        "--tokens-target",
        type=int,
        default=0,
        help="derive --steps from a token budget; overrides --steps",
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument(
        "--seq-plan",
        default="",
        help='mixed context lengths, e.g. "512:0.35,1024:0.25,2048:0.40"',
    )
    parser.add_argument(
        "--long-context-frac",
        type=float,
        default=0.2,
        help="final fraction of steps pinned to the longest sequence in the plan",
    )
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--mask-rate", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="")
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="distributed data parallel (launch with torchrun --nproc_per_node=N)",
    )
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "fp32"])
    parser.add_argument("--compile", action="store_true", help="torch.compile the model")
    parser.add_argument("--no-fused", action="store_true", help="disable fused AdamW")
    parser.add_argument("--dev-permille", type=int, default=15)
    parser.add_argument(
        "--dev-docs", type=int, default=768, help="held-out documents used for dev loss"
    )
    parser.add_argument(
        "--layout-data",
        default="",
        help="SFT corpus (train.parquet) mixed in at --layout-frac to keep [DEC] "
        "and the block-0 header in distribution",
    )
    parser.add_argument("--layout-frac", type=float, default=0.0)
    parser.add_argument(
        "--layout-selfsup",
        action="store_true",
        help="build layout rows from the corpus itself (no SFT parquet needed)",
    )
    parser.add_argument(
        "--layout-rows",
        type=int,
        default=20000,
        help="cap on SFT rows held in memory for the layout mix",
    )
    parser.add_argument(
        "--verify-checksums",
        action="store_true",
        help="verify every shard against the manifest sha256 at startup",
    )
    parser.add_argument(
        "--gate-tokens",
        type=int,
        default=0,
        help="also save <out>-gate.pt the first time this token count is reached",
    )
    parser.add_argument(
        "--allow-schedule-change",
        action="store_true",
        help="permit resuming with a different --steps/--tokens-target (LR curve shifts)",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    from scripts.v2.common import choose_device, make_adamw, read_rows, resolve_amp, save_json

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device or None)
    rank, world, local_rank = 0, 1, 0
    if args.ddp and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist

        backend = "nccl" if device.type == "cuda" else "gloo"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29611")
        dist.init_process_group(backend=backend)
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if device.type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
    is_main = rank == 0
    tokenizer = V2Tokenizer.load(args.tokenizer)
    seq_plan = parse_seq_plan(args.seq_plan, args.seq)
    max_seq = max(seq for seq, _ in seq_plan)
    plan_mean = sum(seq * weight for seq, weight in seq_plan)
    # The tail is pinned to max_seq, so the tokens actually seen per micro-batch
    # are higher than the plan's weighted mean. Using the plan mean alone would
    # overshoot a --tokens-target by ~16% at 512/1024/2048 with a 25% tail.
    avg_seq = plan_mean
    if len(seq_plan) > 1 and args.long_context_frac > 0:
        avg_seq = (1.0 - args.long_context_frac) * plan_mean + (args.long_context_frac * max_seq)

    if not 0.0 <= args.long_context_frac <= 1.0:
        raise SystemExit("--long-context-frac must be in [0, 1]")
    if not 0.0 <= args.layout_frac < 1.0:
        raise SystemExit("--layout-frac must be in [0, 1)")

    if args.tokens_dir:
        source: RowBatchSource | ShardBatchSource | LazyRowSource = ShardBatchSource(
            args.tokens_dir,
            dev_permille=args.dev_permille,
            seed=args.seed,
            dev_seq=max_seq,
            dev_docs=args.dev_docs,
            check_sha256=args.verify_checksums,
        )
    else:
        rows = read_rows(args.data)
        if not rows:
            raise SystemExit(f"no rows at {args.data}")
        source = RowBatchSource(rows, tokenizer, args.seq, args.seed)
        seq_plan = [(args.seq, 1.0)]
        max_seq = avg_seq = args.seq
    layout_source: LazyRowSource | SelfSupLayoutSource | None = None
    if args.layout_frac > 0 and not args.layout_data and args.layout_selfsup:
        if not isinstance(source, ShardBatchSource):
            raise SystemExit("--layout-selfsup needs --tokens-dir")
        layout_source = SelfSupLayoutSource(source.corpus, tokenizer)
        if is_main:
            print(
                f"[pretrain] layout mix={args.layout_frac:.1%} (self-supervised, "
                f"{layout_source.stats})"
            )
    elif args.layout_data and args.layout_frac > 0:
        layout_rows = read_rows(args.layout_data)
        if not layout_rows:
            raise SystemExit(f"no rows at {args.layout_data}")
        if len(layout_rows) > args.layout_rows > 0:
            pick = np.random.default_rng(args.seed).choice(
                len(layout_rows), size=args.layout_rows, replace=False
            )
            layout_rows = [layout_rows[int(index)] for index in sorted(pick)]
        layout_source = LazyRowSource(layout_rows, tokenizer, args.seed)
        print(f"[pretrain] layout mix={args.layout_frac:.1%} {layout_source.stats}")
    if is_main:
        print(
            f"[pretrain] device={device} seq_plan={[(s, round(w, 3)) for s, w in seq_plan]} "
            f"mean_seq={avg_seq:.0f} world={world}"
        )
        print(f"[pretrain] source={source.stats}")

    # Tokens per optimizer step *per rank*; DDP multiplies this by world_size.
    tokens_per_step = args.batch * args.accum * avg_seq
    global_tokens_per_step = tokens_per_step * world
    steps = args.steps
    if args.tokens_target > 0:
        # Divide by the global tokens/step, otherwise a DDP run silently trains
        # world_size times the requested budget and overruns the session.
        steps = max(1, math.ceil(args.tokens_target / global_tokens_per_step))
        if is_main:
            print(
                f"[pretrain] tokens_target={args.tokens_target:,} -> {steps} steps "
                f"({global_tokens_per_step:,} tokens/step global, world={world}, "
                f"~{args.tokens_target / 1e6:.0f}M tokens)"
            )

    config = load_config(tokenizer, max_seq)
    model = RapportV2(config).to(device)
    head = MLMHead(config).to(device)
    module = MLMTrainModule(model, head).to(device)
    trainer = module
    if args.ddp and world > 1:
        trainer = torch.nn.parallel.DistributedDataParallel(
            module,
            device_ids=[local_rank] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )
        if is_main:
            print(f"[pretrain] DDP world_size={world} local_rank={local_rank}")
    elif args.compile:
        trainer = torch.compile(module, dynamic=True)
        if is_main:
            print("[pretrain] torch.compile enabled (dynamic shapes)")
    if is_main:
        print(f"[pretrain] params={model.parameter_count() / 1e6:.2f}M max_len={config.max_len}")
    # Dropout draws from the global RNG; give each rank a different stream.
    torch.manual_seed(args.seed + rank)

    unique = {id(parameter): parameter for parameter in module.parameters()}
    parameters = list(unique.values())
    use_cuda = device.type == "cuda"
    amp_dtype, use_amp = resolve_amp(args.dtype, device)
    optimizer = make_adamw(
        parameters,
        lr=args.lr,
        weight_decay=0.01,
        device=device,
        disabled=args.no_fused,
    )
    # bf16 needs no loss scaling; fp16 does.
    scaler = (
        torch.amp.GradScaler("cuda")
        if use_cuda and use_amp and amp_dtype == torch.float16
        else None
    )
    if is_main:
        print(
            f"[pretrain] amp={'none' if not use_amp else str(amp_dtype).replace('torch.', '')} "
            f"scaler={'on' if scaler else 'off'}"
        )
    generator = torch.Generator().manual_seed(args.seed + 100_003 * rank)
    mask_id = tokenizer.id_of("[MASK]")

    start_step = 0
    start_micro = 0
    best_dev = float("inf")
    if args.resume and os.path.isfile(args.resume):
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        stored_world = int(payload.get("world_size", 1))
        if stored_world != world and is_main:
            print(
                f"[pretrain] warning: checkpoint was written with world_size={stored_world}, "
                f"this run uses {world}; effective batch and LR per token differ"
            )
        model.load_state_dict(payload["model"])
        head.load_state_dict(payload["head"])
        optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and payload.get("scaler"):
            scaler.load_state_dict(payload["scaler"])
        generator.set_state(payload["generator"])
        if payload.get("torch_rng") is not None:
            torch.set_rng_state(payload["torch_rng"])
        if payload.get("cuda_rng") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        if (
            payload.get("mps_rng") is not None
            and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            torch.mps.set_rng_state(payload["mps_rng"])
        stored_steps = payload.get("total_steps")
        if stored_steps and int(stored_steps) != steps and not args.allow_schedule_change:
            raise SystemExit(
                f"checkpoint was written for {stored_steps} steps, this run has {steps}. "
                "The LR curve is a function of the total, so the replay would not match. "
                "Pass the same --steps/--tokens-target, or --allow-schedule-change."
            )
        start_step = int(payload.get("step", 0))
        # New checkpoints store both ``step`` (optimizer steps) and ``micro``.
        # v2.0/v2.1 checkpoints predate ``micro`` and stored the micro-batch
        # counter in ``step``; treating that as optimizer steps would skip the
        # entire resumed run.
        start_micro = int(payload.get("micro", start_step))
        best_dev = float(payload.get("best_dev", float("inf")))
        print(f"[pretrain] resumed at step {start_step} (best dev {best_dev:.4f})")

    def autocast():
        return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp)

    def dev_loss(batches: int) -> float:
        if args.ddp and world > 1:
            import torch.distributed as dist

            if not is_main:
                dist.barrier()
                return 0.0
        module.eval()
        module.head.eval()
        losses: list[float] = []
        with torch.no_grad():
            for index in range(batches):
                batch = {
                    key: value.to(device)
                    for key, value in source.dev_batch(index, args.batch, source.dev_seq).items()
                }
                masked, labels = mlm_mask(
                    batch["input_ids"],
                    tokenizer.pad_id,
                    mask_id,
                    config.vocab_size,
                    generator,
                    args.mask_rate,
                )
                with autocast():
                    hidden = module.encode(
                        masked, batch["attention_mask"], batch["position_ids"], batch["block_ids"]
                    )
                    flat_labels = labels.reshape(-1)
                    keep = flat_labels != -100
                    logits = module.head(hidden.reshape(-1, config.d_model)[keep])
                    loss = F.cross_entropy(logits.float(), flat_labels[keep])
                losses.append(float(loss))
        module.train()
        module.head.train()
        if args.ddp and world > 1:
            import torch.distributed as dist

            dist.barrier()
        return sum(losses) / max(1, len(losses))

    module.train()
    running = 0.0
    micro_window = 0
    tokens_seen = 0
    start_time = time.time()
    total_micro = steps * args.accum
    micro = start_micro
    # A resumed run is already past the gate threshold, so it must not overwrite
    # the original <out>-gate.pt with a late copy.
    gate_saved = bool(
        args.gate_tokens > 0
        and start_step * tokens_per_step * world >= args.gate_tokens
    )
    seq_weights = torch.tensor([weight for _, weight in seq_plan], dtype=torch.float)

    def save(path: str, opt_step: int, dev: float | None = None) -> None:
        if not is_main:
            return
        _atomic_save(
            {
                "model": model.state_dict(),
                "head": head.state_dict(),
                "world_size": world,
                "batch_per_rank": args.batch,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "generator": generator.get_state(),
                # Dropout draws from the global RNG, not the sampler generator.
                # Without these two states a resumed run is not bit-identical.
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                "mps_rng": (
                    torch.mps.get_rng_state()
                    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                    else None
                ),
                "config": config.to_dict(),
                "tokenizer": args.tokenizer,
                "step": opt_step,
                "total_steps": steps,
                "tokens_target": args.tokens_target,
                # ``micro`` is the loop cursor that has *already* been consumed;
                # the next unconsumed micro-batch is ``micro + 1``. Storing the
                # consumed index would replay one batch on resume.
                "micro": micro + 1,
                "best_dev": best_dev,
                "dev_loss": dev,
            },
            path,
        )

    for micro in range(start_micro, total_micro):
        opt_step = micro // args.accum
        lr = cosine_lr(opt_step, steps, args.lr, args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if micro % args.accum == 0:
            optimizer.zero_grad(set_to_none=True)
        # Length schedule: the tail is pinned to the longest context so the
        # long-context buckets are not only trained on a sparse mixture.
        if len(seq_plan) == 1:
            seq = seq_plan[0][0]
        elif micro >= total_micro * (1.0 - args.long_context_frac):
            seq = max_seq
        else:
            pick = int(torch.multinomial(seq_weights, 1, generator=generator))
            seq = seq_plan[pick][0]
        use_layout = layout_source is not None and bool(
            torch.rand(1, generator=generator).item() < args.layout_frac
        )
        batch_source = layout_source if use_layout else source
        batch = {
            key: value.to(device)
            for key, value in batch_source.sample(args.batch, seq, generator, split="train").items()
        }
        masked, labels = mlm_mask(
            batch["input_ids"],
            tokenizer.pad_id,
            mask_id,
            config.vocab_size,
            generator,
            args.mask_rate,
        )
        with autocast():
            ce = trainer(
                masked, batch["attention_mask"], batch["position_ids"], batch["block_ids"], labels
            )
            # Token-weighted accumulation: a 512-token micro-batch must not carry
            # the same weight as a 2048-token one. seq/avg_seq restores the
            # per-token mean across the accumulation window.
            loss = ce * (seq / (avg_seq * args.accum))
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        running += float(loss.detach()) * args.accum
        micro_window += 1
        tokens_seen += int(batch["attention_mask"].sum())

        if (micro + 1) % args.accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
            global_step = opt_step + 1
            total_tokens = tokens_seen
            if args.ddp and world > 1:
                import torch.distributed as dist

                token_tensor = torch.tensor([tokens_seen], device=device, dtype=torch.long)
                dist.all_reduce(token_tensor)
                total_tokens = int(token_tensor.item())
            if is_main and global_step % args.log_every == 0:
                elapsed = max(1e-6, time.time() - start_time)
                print(
                    f"[pretrain] step {global_step}/{steps} lr {lr:.2e} seq {seq} "
                    f"loss {running / max(1, micro_window):.4f} "
                    f"gn {float(grad_norm):.2f} tok/s {total_tokens / elapsed:.0f}",
                    flush=True,
                )
                running = 0.0
                micro_window = 0
                tokens_seen = 0
                start_time = time.time()
            if global_step % args.save_every == 0:
                save(args.out, global_step)
                if args.ddp and world > 1:
                    torch.distributed.barrier()
                if is_main:
                    print(f"[pretrain] checkpoint @ {global_step} -> {args.out}", flush=True)
                if args.gate_tokens > 0 and not gate_saved:
                    if global_step * tokens_per_step * world >= args.gate_tokens:
                        gate_saved = True
                        save(args.out.replace(".pt", "-gate.pt"), global_step)
                        if is_main:
                            print(
                                f"[pretrain] gate checkpoint at ~"
                                f"{global_step * tokens_per_step * world / 1e6:.0f}M tokens",
                                flush=True,
                            )
            if global_step and global_step % args.eval_every == 0:
                dev = dev_loss(args.eval_batches)
                if is_main:
                    print(f"[pretrain] dev loss {dev:.4f} @ {global_step}", flush=True)
                save(args.out, global_step, dev)
                if is_main:
                    save_json(
                        os.path.join(os.path.dirname(args.out), "pretrain_metrics.json"),
                        {
                            "step": global_step,
                            "dev_loss": dev,
                            "seq_plan": seq_plan,
                            "world_size": world,
                        },
                    )
                    if dev < best_dev:
                        best_dev = dev
                        save(args.out.replace(".pt", "-best.pt"), global_step, dev)

    if start_micro < total_micro:
        save(args.out, steps)
        if is_main:
            print(f"[pretrain] done -> {args.out}")
    elif is_main:
        print("[pretrain] nothing to run; checkpoint left untouched")
    if is_main and torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1e9
        reserved = torch.cuda.max_memory_reserved() / 1e9
        print(f"[pretrain] peak_vram_gb={peak:.2f} reserved_gb={reserved:.2f}", flush=True)
    if args.ddp and world > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
