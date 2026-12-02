"""Corpus contract, budgeted encoding and batching for RAPPORT v2.

A corpus row is a plain mapping (parquet-friendly)::

    {
      "id": str, "family": str, "goal": str, "state": str,
      "options": [str, ...], "labels": {...}, "source": str,
      "license": str, "group": str, "split": "train"|"dev"|"test"|"ood"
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
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .config import FAMILIES, FAMILY_TO_ID, RISK_CATEGORIES
from .tokenizer import V2Tokenizer

LISTWISE_FAMILIES = frozenset({"choice", "preference", "probability", "abstention"})


# ---------------------------------------------------------------------------
# Row validation
# ---------------------------------------------------------------------------


class CorpusRowError(ValueError):
    """Raised when a corpus row violates the v2 label contract."""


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
            raise CorpusRowError(
                "risk options must be the declared categories in declared order"
            )
    if not isinstance(row.get("source"), str) or not row["source"]:
        raise CorpusRowError("source must be a non-empty string")


# ---------------------------------------------------------------------------
# Budgeted encoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedRow:
    input_ids: tuple[int, ...]
    dec_positions: tuple[int, ...]
    option_mask: tuple[int, ...]
    family_id: int
    n_options: int
    truncated: bool

    @property
    def length(self) -> int:
        return len(self.input_ids)


def _head_tail(ids: Sequence[int], budget: int, tail_fraction: float = 0.4) -> list[int]:
    """Keep the head and the tail of a sequence.

    The tail of a passage usually holds the question, which is exactly what the
    v1 pipeline destroyed by clipping from the end. Head+tail is the documented
    fix (Sun et al. 2019).
    """
    if budget <= 0:
        return []
    if len(ids) <= budget:
        return list(ids)
    tail = min(len(ids), max(1, int(round(budget * tail_fraction))))
    head = max(0, budget - tail)
    return [*ids[:head], *ids[len(ids) - tail :]]


def _allocate(lengths: Sequence[int], capacity: int) -> list[int]:
    """Water-filling allocation: every item gets its length, capped by an even
    share, with leftover redistributed to items that still need more."""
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
    """Encode a request without requiring training labels.

    Used by inference. Validates only what the encoder itself needs; the
    training path goes through :func:`encode_row` and its label contract.
    """
    if family not in FAMILY_TO_ID:
        raise CorpusRowError(f"unknown family {family!r}")
    texts = _option_texts(options)
    if not 2 <= len(texts) <= 8:
        raise CorpusRowError(f"{family} needs 2..8 options, got {len(texts)}")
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
    """Encode one validated row into the v2 joint sequence.

    Layout::

        [CLS] <task:family> [GOAL] goal [STATE] state [SEP]
              [OPT] option_1 [DEC] [OPT] option_2 [DEC] ...

    The decision slot comes *after* the option text, so its hidden state has
    actually read the option. The whole pass is bidirectional, so each slot
    also sees the other options (listwise context).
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
    goal_ids = tokenizer.encode(goal.strip())
    state_ids = tokenizer.encode(state.strip())
    option_ids = [tokenizer.encode(text) for text in texts]

    # Fixed cost: [CLS], task, [GOAL], [STATE], [SEP], and [OPT]+[DEC] per option.
    fixed = 5 + 2 * n_options
    available = max_len - fixed
    if available < 8 * n_options + 8:
        raise CorpusRowError(
            f"max_len={max_len} cannot hold {n_options} options with markers"
        )

    goal_take = min(len(goal_ids), max(8, min(64, available // 6)))
    remaining = available - goal_take

    # Reserve a floor for every option before giving the rest to the state.
    option_floor = 8 * n_options
    state_cap = max(0, remaining - option_floor)
    state_take = min(len(state_ids), int(remaining * 0.55), state_cap)
    state_kept = _head_tail(state_ids, state_take) if state_take else []

    option_pool = remaining - len(state_kept)
    shares = _allocate([len(ids) for ids in option_ids], option_pool)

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
    dec_positions: list[int] = []
    for option, take in zip(option_ids, shares):
        ids.append(tokenizer.opt_id)
        ids.extend(option[:take])
        dec_positions.append(len(ids))
        ids.append(tokenizer.dec_id)

    if len(ids) > max_len:  # absolute guarantee
        overflow = len(ids) - max_len
        ids = ids[: max_len - 1] + [tokenizer.sep_id]
        dec_positions = [p for p in dec_positions if p < len(ids)]
        truncated = True

    active = len(dec_positions)
    return EncodedRow(
        input_ids=tuple(ids),
        dec_positions=tuple(dec_positions),
        option_mask=tuple([1] * active + [0] * (n_options - active)),
        family_id=FAMILY_TO_ID[family],
        n_options=n_options,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def collate(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: V2Tokenizer,
    max_len: int = 768,
) -> dict[str, Any]:
    """Collate one same-family batch into padded tensors.

    Returns ``input_ids``, ``attention_mask``, ``dec_positions``,
    ``option_mask``, ``family_ids``, ``family`` and a ``labels`` dict whose
    keys depend on the family.
    """
    import torch

    if not rows:
        raise ValueError("cannot collate an empty batch")
    families = {row["family"] for row in rows}
    if len(families) != 1:
        raise ValueError(f"collate expects one family per batch, got {sorted(families)}")
    family = families.pop()

    encoded = [encode_row(row, tokenizer, max_len) for row in rows]
    batch = len(encoded)
    width = max(item.length for item in encoded)
    max_options = max(item.n_options for item in encoded)

    ids = torch.zeros((batch, width), dtype=torch.long)
    attention = torch.zeros((batch, width), dtype=torch.long)
    dec_positions = torch.zeros((batch, max_options), dtype=torch.long)
    option_mask = torch.zeros((batch, max_options), dtype=torch.long)

    for index, item in enumerate(encoded):
        ids[index, : item.length] = torch.tensor(item.input_ids, dtype=torch.long)
        attention[index, : item.length] = 1
        count = len(item.dec_positions)
        if count:
            dec_positions[index, :count] = torch.tensor(item.dec_positions, dtype=torch.long)
            option_mask[index, :count] = 1

    labels: dict[str, Any] = {}
    if family in LISTWISE_FAMILIES:
        labels["gold"] = torch.tensor(
            [int(row["labels"]["gold"]) for row in rows], dtype=torch.long
        )
    elif family == "scoring":
        scores = torch.zeros((batch, max_options))
        mask = torch.zeros((batch, max_options))
        for index, row in enumerate(rows):
            values = [float(v) for v in row["labels"]["scores"]]
            scores[index, : len(values)] = torch.tensor(values)
            mask[index, : len(values)] = 1
        labels["scores"] = scores
        labels["score_mask"] = mask
    elif family == "risk":
        binary = torch.zeros((batch, max_options))
        for index, row in enumerate(rows):
            values = [float(v) for v in row["labels"]["risk"]]
            binary[index, : len(values)] = torch.tensor(values)
        labels["risk"] = binary
    else:  # pragma: no cover - validate_corpus_row already rejected this
        raise ValueError(f"unsupported family {family!r}")

    return {
        "input_ids": ids,
        "attention_mask": attention,
        "dec_positions": dec_positions,
        "option_mask": option_mask,
        "family_ids": torch.tensor(
            [FAMILY_TO_ID[family]] * batch, dtype=torch.long
        ),
        "family": family,
        "labels": labels,
    }


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class FamilyBatcher:
    """Deterministic per-family batch iterator (one family per batch).

    One epoch is one pass over each family, multiplied by ``weights``. The
    family order is shuffled per epoch with a seeded RNG, so the optimizer does
    not see a fixed short→long curriculum (a documented v1 defect).
    """

    def __init__(
        self,
        rows_by_family: Mapping[str, Sequence[Mapping[str, Any]]],
        batch_size: int,
        *,
        seed: int = 13,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self._rows = {k: list(v) for k, v in rows_by_family.items() if v}
        if not self._rows:
            raise ValueError("no rows to sample")
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._rng = __import__("random").Random(seed)
        self._epoch = 0
        self._weights = {
            family: max(0.0, float((weights or {}).get(family, 1.0)))
            for family in self._rows
        }
        if sum(self._weights.values()) <= 0:
            raise ValueError("family weights must not all be zero")
        self._orders: dict[str, list[int]] = {}
        self._cursors: dict[str, int] = {}
        self._reshuffle()

    def _reshuffle(self) -> None:
        for family, rows in self._rows.items():
            order = list(range(len(rows)))
            self._rng.shuffle(order)
            self._orders[family] = order
        self._cursors = {family: 0 for family in self._rows}

    def _draw(self, family: str, count: int) -> list[Mapping[str, Any]]:
        rows = self._rows[family]
        out: list[Mapping[str, Any]] = []
        while len(out) < count:
            cursor = self._cursors[family]
            if cursor >= len(rows):
                order = list(range(len(rows)))
                self._rng.shuffle(order)
                self._orders[family] = order
                self._cursors[family] = cursor = 0
            out.append(rows[self._orders[family][cursor]])
            self._cursors[family] = cursor + 1
        return out

    def _plan(self) -> list[str]:
        schedule: list[str] = []
        for family, rows in self._rows.items():
            natural = max(1, math.ceil(len(rows) / self.batch_size))
            scaled = max(1, round(natural * self._weights[family]))
            schedule.extend([family] * scaled)
        self._rng.shuffle(schedule)
        return schedule

    def steps_per_epoch(self) -> int:
        return len(self._plan())

    def epoch(self) -> Iterable[dict[str, Any]]:
        for family in self._plan():
            yield {"family": family, "rows": self._draw(family, self.batch_size)}
        self._epoch += 1
