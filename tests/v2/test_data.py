from __future__ import annotations

import pytest

from src.v2.config import RISK_CATEGORIES
from src.v2.data import (
    CorpusRowError,
    FamilyBatcher,
    collate,
    encode_row,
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
