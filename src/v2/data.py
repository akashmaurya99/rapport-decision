"""Corpus contract, budgeted encoding and batching for RAPPORT v2.

A corpus row is a plain mapping (parquet-friendly)::

    {
      "id": str, "family": str, "goal": str, "state": str,
      "options": [str, ...], "labels": {...}, "source": str,
      "license": str, "group": str, "split": str
    }

Family label contracts (validated, never invented):

* ``choice`` / ``preference`` / ``probability`` / ``abstention`` —
  ``labels["gold"]`` is the index of the correct option (a *listwise* task).
* ``scoring`` — ``labels["scores"]`` is one float in ``[0, 1]`` per option.
* ``risk`` — ``labels["risk"]`` is one 0/1 per option; options are exactly
  :data:`~src.v2.config.RISK_CATEGORIES` in declared order.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .config import FAMILY_TO_ID, RISK_CATEGORIES
from .tokenizer import V2Tokenizer

LISTWISE_FAMILIES = frozenset({"choice", "preference", "probability", "abstention"})

# Per-family context budgets. Padding every family to the longest one wastes
# roughly half the compute on the short families, so each family gets the budget
# its inputs actually need: a yes/no probability question does not need 2048
# tokens, and a scored long document does.
FAMILY_MAX_LEN: dict[str, int] = {
    "probability": 384,
    "abstention": 640,
    "choice": 1024,
    "preference": 1024,
    "risk": 1024,
    "scoring": 2048,
}
DEFAULT_MAX_LEN = max(FAMILY_MAX_LEN.values())


def family_max_len(family: str, override: int | None = None) -> int:
    """Context budget for ``family``; ``override`` wins when it is positive."""
    if override:
        return int(override)
    try:
        return FAMILY_MAX_LEN[family]
    except KeyError:  # pragma: no cover - families are validated upstream
        raise CorpusRowError(f"unknown family {family!r}") from None


class CorpusRowError(ValueError):
    """Raised when a corpus row violates the v2 label contract."""


# ---------------------------------------------------------------------------
# Row validation
# ---------------------------------------------------------------------------


def _option_texts(options: Sequence[Any]) -> list[str]:
    texts: list[str] = []
    for index, option in enumerate(options):
        if isinstance(option, Mapping):
            option = option.get("text")
        if not isinstance(option, str) or not option.strip():
            raise CorpusRowError(f"option {index} is not a non-empty string")
        texts.append(option.strip())
    return texts


def validate_corpus_row(row: Mapping[str, Any]) -> None:
    """Validate one row against the family contract. Raises CorpusRowError."""
    family = row.get("family")
    if family not in FAMILY_TO_ID:
        raise CorpusRowError(f"unknown family {family!r}")
    goal = row.get("goal")
    state = row.get("state")
    if not isinstance(goal, str) or not goal.strip():
        raise CorpusRowError("goal must be a non-empty string")
    if not isinstance(state, str) or not state.strip():
        raise CorpusRowError("state must be a non-empty string")
    texts = _option_texts(row.get("options") or [])
    if not 2 <= len(texts) <= 8:
        raise CorpusRowError(f"{family} needs 2..8 options, got {len(texts)}")
    if len(set(texts)) != len(texts):
        raise CorpusRowError("option texts must be unique")
    labels = row.get("labels") or {}
    if family in LISTWISE_FAMILIES:
        gold = labels.get("gold")
        if not isinstance(gold, int) or isinstance(gold, bool):
            raise CorpusRowError(f"{family} needs an integer labels['gold']")
        if not 0 <= gold < len(texts):
            raise CorpusRowError(f"labels['gold']={gold} out of range")
    elif family == "scoring":
        scores = labels.get("scores")
        if not isinstance(scores, (list, tuple)) or len(scores) != len(texts):
            raise CorpusRowError("scoring needs one score per option")
        for value in scores:
            if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise CorpusRowError(f"score {value!r} outside [0, 1]")
    elif family == "risk":
        risk = labels.get("risk")
        if not isinstance(risk, (list, tuple)) or len(risk) != len(texts):
            raise CorpusRowError("risk needs one 0/1 flag per option")
        if any(value not in (0, 1) for value in risk):
            raise CorpusRowError("risk flags must be 0 or 1")
        if tuple(texts) != RISK_CATEGORIES:
            raise CorpusRowError("risk options must be the declared categories in declared order")
    if not isinstance(row.get("source"), str) or not row["source"]:
        raise CorpusRowError("source must be a non-empty string")


# ---------------------------------------------------------------------------
# Budgeted encoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedRow:
    input_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    block_ids: tuple[int, ...]
    dec_positions: tuple[int, ...]
    option_mask: tuple[int, ...]
    family: str
    n_options: int
    truncated: bool

    @property
    def length(self) -> int:
        return len(self.input_ids)

    @property
    def family_id(self) -> int:
        return FAMILY_TO_ID[self.family]


def _head_tail(ids: Sequence[int], budget: int, tail_fraction: float = 0.4) -> list[int]:
    """Keep the head and the tail of a sequence.

    The tail of a passage/response usually holds the question or the decisive
    conclusion; v1 truncated those away.
    """
    if budget <= 0:
        return []
    if len(ids) <= budget:
        return list(ids)
    tail = min(len(ids), max(1, int(round(budget * tail_fraction))))
    head = max(0, budget - tail)
    return [*ids[:head], *ids[len(ids) - tail :]]


def _allocate(lengths: Sequence[int], capacity: int) -> list[int]:
    """Water-filling allocation, never exceeding ``capacity`` in total."""
    count = len(lengths)
    if count == 0:
        return []
    capacity = max(0, capacity)
    shares = [0] * count
    remaining = capacity
    pending = set(range(count))
    while pending and remaining > 0:
        share = max(1, remaining // len(pending))
        progressed = False
        for index in sorted(pending):
            take = min(lengths[index] - shares[index], share, remaining)
            if take > 0:
                shares[index] += take
                remaining -= take
                progressed = True
            if shares[index] >= lengths[index]:
                pending.discard(index)
        if not progressed:
            break
    return shares


def encode_decision(
    family: str,
    goal: str,
    state: str,
    options: Sequence[str],
    tokenizer: V2Tokenizer,
    max_len: int = 768,
) -> EncodedRow:
    """Encode a request without requiring training labels (inference path)."""
    if family not in FAMILY_TO_ID:
        raise CorpusRowError(f"unknown family {family!r}")
    texts = _option_texts(options)
    if not 2 <= len(texts) <= 8:
        raise CorpusRowError(f"{family} needs 2..8 options, got {len(texts)}")
    if len(set(texts)) != len(texts):
        raise CorpusRowError("option texts must be unique")
    if not isinstance(goal, str) or not goal.strip():
        raise CorpusRowError("goal must be a non-empty string")
    if not isinstance(state, str) or not state.strip():
        raise CorpusRowError("state must be a non-empty string")
    return _encode_core(family, goal, state, texts, tokenizer, max_len)


def encode_row(
    row: Mapping[str, Any],
    tokenizer: V2Tokenizer,
    max_len: int = 768,
) -> EncodedRow:
    """Encode one validated training row into the v2 joint sequence.

    Layout::

        [CLS] <task:family> [GOAL] goal [STATE] state [SEP]
              [OPT] option_1 [DEC] [OPT] option_2 [DEC] ...

    The decision slot comes *after* the option text, and every option span
    shares the same logical positions (no order bias).
    """
    validate_corpus_row(row)
    return _encode_core(
        str(row["family"]),
        str(row["goal"]),
        str(row["state"]),
        _option_texts(row["options"]),
        tokenizer,
        max_len,
    )


def _encode_core(
    family: str,
    goal: str,
    state: str,
    texts: Sequence[str],
    tokenizer: V2Tokenizer,
    max_len: int,
) -> EncodedRow:
    n_options = len(texts)
    goal_ids = tokenizer.encode_text(goal.strip())
    state_ids = tokenizer.encode_text(state.strip())
    option_ids = [tokenizer.encode_text(text) for text in texts]

    # Fixed cost: [CLS], task, [GOAL], [STATE], [SEP], and [OPT]+[DEC] per option.
    fixed = 5 + 2 * n_options
    available = max_len - fixed
    if available < 8 * n_options + 8:
        raise CorpusRowError(f"max_len={max_len} cannot hold {n_options} options with markers")

    goal_take = min(len(goal_ids), max(8, min(64, available // 6)))
    remaining = available - goal_take

    # Two-pass allocation: give the options what they need first, then the
    # state gets the remainder. v1 reserved a fixed 55% for the state *before*
    # looking at option lengths, which wasted ~400 tokens on a 32-token option
    # block and truncated 38% of choice passages.
    option_needs = [len(ids) for ids in option_ids]
    option_floor = 8 * n_options
    option_budget = min(
        sum(option_needs),
        max(option_floor, int(remaining * 0.65)),
        remaining,
    )
    shares = _allocate(option_needs, option_budget)
    state_take = max(0, remaining - sum(shares))
    state_take = min(len(state_ids), state_take)
    state_kept = _head_tail(state_ids, state_take) if state_take else []

    truncated = (
        goal_take < len(goal_ids)
        or len(state_kept) < len(state_ids)
        or any(take < len(ids) for take, ids in zip(shares, option_ids))
    )

    ids: list[int] = [
        tokenizer.cls_id,
        tokenizer.task_id(family),
        tokenizer.goal_id,
        *goal_ids[:goal_take],
        tokenizer.state_id,
        *state_kept,
        tokenizer.sep_id,
    ]
    header_len = len(ids)
    position_ids: list[int] = list(range(header_len))
    block_ids: list[int] = [0] * header_len
    dec_positions: list[int] = []

    for index, (option, take) in enumerate(zip(option_ids, shares)):
        span = [tokenizer.opt_id, *_head_tail(option, take), tokenizer.dec_id]
        block = index + 1
        ids.extend(span)
        # All option spans share logical positions: option order is not signal.
        position_ids.extend(range(header_len, header_len + len(span)))
        block_ids.extend([block] * len(span))
        dec_positions.append(len(ids) - 1)

    if len(ids) > max_len:  # absolute guarantee
        ids = ids[: max_len - 1] + [tokenizer.sep_id]
        position_ids = position_ids[: max_len - 1] + [max_len - 1]
        block_ids = block_ids[: max_len - 1] + [0]
        dec_positions = [p for p in dec_positions if p < len(ids)]
        truncated = True

    active = len(dec_positions)
    return EncodedRow(
        input_ids=tuple(ids),
        position_ids=tuple(position_ids),
        block_ids=tuple(block_ids),
        dec_positions=tuple(dec_positions),
        option_mask=tuple([1] * active + [0] * (n_options - active)),
        family=family,
        n_options=n_options,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def _pad(encoded: Sequence[EncodedRow], family: str) -> dict[str, Any]:
    import torch

    batch = len(encoded)
    width = max(item.length for item in encoded)
    max_options = max(item.n_options for item in encoded)

    ids = torch.zeros((batch, width), dtype=torch.long)
    attention = torch.zeros((batch, width), dtype=torch.long)
    positions = torch.zeros((batch, width), dtype=torch.long)
    blocks = torch.zeros((batch, width), dtype=torch.long)
    dec_positions = torch.zeros((batch, max_options), dtype=torch.long)
    option_mask = torch.zeros((batch, max_options), dtype=torch.long)

    for index, item in enumerate(encoded):
        ids[index, : item.length] = torch.tensor(item.input_ids, dtype=torch.long)
        attention[index, : item.length] = 1
        positions[index, : item.length] = torch.tensor(item.position_ids, dtype=torch.long)
        blocks[index, : item.length] = torch.tensor(item.block_ids, dtype=torch.long)
        count = len(item.dec_positions)
        if count:
            dec_positions[index, :count] = torch.tensor(item.dec_positions, dtype=torch.long)
            option_mask[index, :count] = 1

    return {
        "input_ids": ids,
        "attention_mask": attention,
        "position_ids": positions,
        "block_ids": blocks,
        "dec_positions": dec_positions,
        "option_mask": option_mask,
        "family_ids": torch.tensor([FAMILY_TO_ID[family]] * batch, dtype=torch.long),
        "family": family,
        "truncated": [item.truncated for item in encoded],
    }


def collate_encoded(encoded: Sequence[EncodedRow]) -> dict[str, Any]:
    """Pad already-encoded rows (used by MLM pretraining)."""
    if not encoded:
        raise ValueError("cannot collate an empty batch")
    families = {item.family for item in encoded}
    if len(families) != 1:
        raise ValueError("collate_encoded expects one family per batch")
    return _pad(encoded, families.pop())


def collate(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: V2Tokenizer,
    max_len: int | None = None,
) -> dict[str, Any]:
    """Collate one same-family training batch into padded tensors.

    ``max_len=None`` uses the family's own context budget (see
    :data:`FAMILY_MAX_LEN`), so a scoring batch is not padded to the longest
    family and a probability batch is not padded to a scoring budget.
    """
    import torch

    if not rows:
        raise ValueError("cannot collate an empty batch")
    families = {row["family"] for row in rows}
    if len(families) != 1:
        raise ValueError(f"collate expects one family per batch, got {sorted(families)}")
    family = families.pop()
    budget = family_max_len(family, max_len)
    batch = _pad([encode_row(row, tokenizer, budget) for row in rows], family)

    labels: dict[str, Any] = {}
    if family in LISTWISE_FAMILIES:
        labels["gold"] = torch.tensor(
            [int(row["labels"]["gold"]) for row in rows], dtype=torch.long
        )
    elif family == "scoring":
        width = batch["option_mask"].shape[1]
        scores = torch.zeros((len(rows), width))
        mask = torch.zeros((len(rows), width))
        for index, row in enumerate(rows):
            values = [float(v) for v in row["labels"]["scores"]]
            scores[index, : len(values)] = torch.tensor(values)
            mask[index, : len(values)] = 1
        labels["scores"] = scores
        labels["score_mask"] = mask
    elif family == "risk":
        width = batch["option_mask"].shape[1]
        binary = torch.zeros((len(rows), width))
        for index, row in enumerate(rows):
            values = [float(v) for v in row["labels"]["risk"]]
            binary[index, : len(values)] = torch.tensor(values)
        labels["risk"] = binary
        labels["risk_mask"] = torch.ones_like(binary)
    else:  # pragma: no cover
        raise ValueError(f"unsupported family {family!r}")

    batch["labels"] = labels
    return batch


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _row_length_proxy(row: Mapping[str, Any]) -> int:
    """Cheap character-count proxy for encoded length (no tokenisation)."""
    total = len(str(row.get("goal", ""))) + len(str(row.get("state", "")))
    for option in row.get("options") or ():
        if isinstance(option, Mapping):
            option = option.get("text", "")
        total += len(str(option))
    return total


class FamilyBatcher:
    """Deterministic per-family batch iterator (one family per batch).

    One epoch is one pass over each family, scaled by ``weights``. A zero
    weight means the family is not sampled at all.

    Rows are grouped into length buckets before batching: at 2048 tokens a batch
    mixing a 200-token row with a 2000-token row pays for the padding on every
    row, and scoring batches are the expensive ones. Bucketing keeps batch
    shapes tight without changing how often each row is seen.
    """

    def __init__(
        self,
        rows_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
        batch_size: int,
        *,
        seed: int = 13,
        weights: Mapping[str, float] | None = None,
        bucket_factor: int = 8,
        batch_sizes: Mapping[str, int] | None = None,
    ) -> None:
        self._rows = {k: list(v) for k, v in rows_by_family.items() if v}
        if not self._rows:
            raise ValueError("no rows to sample")
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        # A 2048-token scoring batch is the memory peak; families may override it.
        self._batch = {
            family: max(1, int((batch_sizes or {}).get(family, self.batch_size)))
            for family in self._rows
        }
        self.bucket_size = max(self.batch_size, self.batch_size * max(1, int(bucket_factor)))
        self._rng = random.Random(seed)
        self._epoch = 0
        self._weights = {
            family: max(0.0, float((weights or {}).get(family, 1.0))) for family in self._rows
        }
        if not any(weight > 0 for weight in self._weights.values()):
            raise ValueError("family weights must not all be zero")
        self._proxy = {
            family: [_row_length_proxy(row) for row in rows] for family, rows in self._rows.items()
        }
        self._orders: dict[str, list[int]] = {}
        self._cursors: dict[str, int] = {}
        self._reshuffle()

    def _reshuffle(self, family: str | None = None) -> None:
        families = [family] if family else list(self._rows)
        for name in families:
            rows = self._rows[name]
            order = sorted(range(len(rows)), key=self._proxy[name].__getitem__)
            buckets = [
                order[start : start + self.bucket_size]
                for start in range(0, len(order), self.bucket_size)
            ]
            self._rng.shuffle(buckets)
            queue: list[int] = []
            for bucket in buckets:
                self._rng.shuffle(bucket)
                queue.extend(bucket)
            self._orders[name] = queue
            self._cursors[name] = 0

    def _draw(self, family: str, count: int) -> list[Mapping[str, Any]]:
        rows = self._rows[family]
        queue = self._orders[family]
        out: list[Mapping[str, Any]] = []
        while len(out) < count:
            cursor = self._cursors[family]
            if cursor >= len(queue):
                self._reshuffle(family)
                queue = self._orders[family]
                cursor = 0
            out.append(rows[queue[cursor]])
            self._cursors[family] = cursor + 1
        return out

    def _counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for family, rows in self._rows.items():
            weight = self._weights[family]
            if weight <= 0:
                continue
            natural = max(1, math.ceil(len(rows) / self._batch[family]))
            counts[family] = max(1, round(natural * weight))
        return counts

    def _plan(self) -> list[str]:
        schedule = [family for family, count in self._counts().items() for _ in range(count)]
        self._rng.shuffle(schedule)
        return schedule

    def steps_per_epoch(self) -> int:
        return sum(self._counts().values())

    def epoch(self) -> Iterable[dict[str, Any]]:
        for family in self._plan():
            yield {
                "family": family,
                "rows": self._draw(family, self._batch[family]),
                "max_len": family_max_len(family),
            }
        self._epoch += 1
