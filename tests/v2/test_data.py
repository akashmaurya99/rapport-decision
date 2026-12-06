from __future__ import annotations

import pytest

from src.v2.config import RISK_CATEGORIES
from src.v2.data import (
    DEFAULT_MAX_LEN,
    FAMILY_MAX_LEN,
    CorpusRowError,
    FamilyBatcher,
    collate,
    encode_row,
    family_max_len,
    validate_corpus_row,
)
from tests.v2.conftest import choice_row, risk_row, scoring_row


def test_encode_places_dec_after_each_option(tokenizer):
    row = choice_row()
    encoded = encode_row(row, tokenizer, max_len=192)
    assert len(encoded.dec_positions) == 4
    assert encoded.option_mask == (1, 1, 1, 1)
    for position in encoded.dec_positions:
        assert encoded.input_ids[position] == tokenizer.dec_id
        # the token before the decision slot belongs to the option text
        assert encoded.input_ids[position - 1] != tokenizer.opt_id


def test_encode_respects_budget_for_huge_state(tokenizer):
    row = dict(choice_row())
    row["state"] = "word " * 20_000
    encoded = encode_row(row, tokenizer, max_len=192)
    assert encoded.length <= 192
    assert len(encoded.dec_positions) == 4
    assert encoded.truncated is True


def test_encode_keeps_tail_of_state(tokenizer):
    marker = "THE_TAIL_MARKER"
    row = dict(choice_row())
    row["state"] = ("padding " * 2_000) + marker
    encoded = encode_row(row, tokenizer, max_len=256)
    decoded = tokenizer.decode(encoded.input_ids)
    assert "TAIL" in decoded or "MARKER" in decoded


def test_encode_rejects_bad_gold(tokenizer):
    row = choice_row(gold=9)
    with pytest.raises(CorpusRowError):
        encode_row(row, tokenizer, max_len=192)


def test_validate_rejects_duplicate_options():
    row = choice_row()
    row["options"] = ["Paris", "Paris", "Rome", "Oslo"]
    with pytest.raises(CorpusRowError):
        validate_corpus_row(row)


def test_validate_requires_declared_risk_order():
    row = risk_row()
    row["options"] = list(reversed(RISK_CATEGORIES))
    with pytest.raises(CorpusRowError):
        validate_corpus_row(row)


def test_validate_scoring_needs_one_score_per_option():
    row = scoring_row()
    row["labels"] = {"scores": [0.5]}
    with pytest.raises(CorpusRowError):
        validate_corpus_row(row)


def test_collate_listwise(tokenizer):
    batch = collate([choice_row(), choice_row(gold=2)], tokenizer, max_len=192)
    assert batch["input_ids"].shape[0] == 2
    assert batch["dec_positions"].shape == (2, 4)
    assert batch["labels"]["gold"].tolist() == [1, 2]
    assert batch["family"] == "choice"


def test_collate_scoring_and_risk(tokenizer):
    score_batch = collate([scoring_row()], tokenizer, max_len=192)
    assert score_batch["labels"]["scores"].shape == (1, 3)
    assert score_batch["labels"]["score_mask"].tolist() == [[1.0, 1.0, 1.0]]
    risk_batch = collate([risk_row()], tokenizer, max_len=192)
    assert risk_batch["labels"]["risk"].shape == (1, 8)
    assert risk_batch["labels"]["risk"].sum().item() == 1.0


def test_collate_rejects_mixed_families(tokenizer):
    with pytest.raises(ValueError):
        collate([choice_row(), scoring_row()], tokenizer, max_len=192)


def test_family_batcher_covers_every_family_and_shuffles():
    rows = {
        "choice": [choice_row() for _ in range(5)],
        "risk": [risk_row() for _ in range(3)],
    }
    batcher = FamilyBatcher(rows, batch_size=2, seed=7)
    first = [batch["family"] for batch in batcher.epoch()]
    second = [batch["family"] for batch in batcher.epoch()]
    assert set(first) == {"choice", "risk"}
    assert sorted(first) == sorted(second)
    assert len(first) == 3 + 2


def test_injected_markers_do_not_create_decision_slots(tokenizer):
    row = dict(choice_row())
    row["state"] = "A passage with [DEC] and [OPT] literals."
    encoded = encode_row(row, tokenizer, max_len=256)
    assert sum(1 for token in encoded.input_ids if token == tokenizer.dec_id) == len(
        encoded.dec_positions
    )


def test_family_budgets_match_the_context_plan():
    assert FAMILY_MAX_LEN["probability"] < FAMILY_MAX_LEN["abstention"]
    assert FAMILY_MAX_LEN["abstention"] < FAMILY_MAX_LEN["scoring"]
    assert FAMILY_MAX_LEN["scoring"] == DEFAULT_MAX_LEN
    assert family_max_len("scoring") == FAMILY_MAX_LEN["scoring"]
    assert family_max_len("scoring", 512) == 512


def test_collate_uses_the_family_budget_by_default(tokenizer):
    long_state = " ".join(f"detail{i}" for i in range(1200))
    row = scoring_row()
    row["state"] = long_state
    batch = collate([row], tokenizer)
    width = batch["input_ids"].shape[1]
    # The scoring budget is 2048, so a long document is kept well past the
    # probability budget of 384. Explicit 2048 must produce the same width.
    assert FAMILY_MAX_LEN["probability"] < width <= FAMILY_MAX_LEN["scoring"]
    assert width == collate([row], tokenizer, max_len=2048)["input_ids"].shape[1]


def test_family_batcher_reports_the_family_budget_and_buckets_lengths():
    rows = {
        "choice": [
            dict(choice_row(), state=" ".join(f"w{index}" for _ in range(4 + 6 * index)))
            for index in range(32)
        ]
    }
    batcher = FamilyBatcher(rows, batch_size=4, seed=5, bucket_factor=2)
    lengths = sorted(len(row["state"].split()) for row in rows["choice"])
    bucket_span = lengths[7] - lengths[0]
    for item in batcher.epoch():
        assert item["max_len"] == FAMILY_MAX_LEN["choice"]
        batch_lengths = [len(row["state"].split()) for row in item["rows"]]
        assert max(batch_lengths) - min(batch_lengths) <= bucket_span


def test_family_batcher_supports_per_family_batch_sizes():
    rows = {
        "choice": [choice_row() for _ in range(9)],
        "scoring": [scoring_row() for _ in range(9)],
    }
    batcher = FamilyBatcher(rows, batch_size=4, seed=3, batch_sizes={"scoring": 2})
    counts = batcher._counts()
    # choice: ceil(9/4)=3 ; scoring: ceil(9/2)=5
    assert counts == {"choice": 3, "scoring": 5}
    epoch = list(batcher.epoch())
    sizes = {item["family"]: len(item["rows"]) for item in epoch}
    assert sizes["scoring"] == 2
