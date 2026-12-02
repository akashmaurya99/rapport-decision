from __future__ import annotations

import pytest

from src.v2.tokenizer import (
    CLS_TOKEN,
    DEC_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    V2Tokenizer,
    train_tokenizer,
)


def test_special_tokens_are_atomic_and_pad_is_zero(tokenizer):
    assert tokenizer.vocab_size > len(SPECIAL_TOKENS)
    assert tokenizer.pad_id == 0
    ids = tokenizer.encode(f"{CLS_TOKEN}{DEC_TOKEN}")
    assert ids == [tokenizer.cls_id, tokenizer.dec_id]


def test_round_trip_preserves_text(tokenizer):
    text = "The capital of France is Paris."
    assert tokenizer.decode(tokenizer.encode(text)).strip() == text


def test_unknown_unicode_does_not_crash(tokenizer):
    ids = tokenizer.encode("café — naïve ✓")
    assert ids and all(isinstance(i, int) for i in ids)


def test_save_load_is_stable(tokenizer, tmp_path):
    tokenizer.save(tmp_path)
    loaded = V2Tokenizer.load(tmp_path)
    text = "Gravity pulls objects toward the earth."
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.vocab_size == tokenizer.vocab_size


def test_task_token_is_single_id(tokenizer):
    from src.v2.config import FAMILIES

    for family in FAMILIES:
        assert tokenizer.encode(f"<task:{family}>") == [tokenizer.task_id(family)]
    assert tokenizer.task_id("choice") != tokenizer.task_id("risk")


def test_training_is_deterministic(tmp_path):
    corpus = ["the quick brown fox jumps over the lazy dog"] * 10
    first = train_tokenizer(corpus, tmp_path / "a", vocab_size=320)
    second = train_tokenizer(corpus, tmp_path / "b", vocab_size=320)
    assert first.vocab_size == second.vocab_size
    assert first.encode("the quick fox") == second.encode("the quick fox")


def test_rejects_too_small_vocab(tmp_path):
    with pytest.raises(ValueError):
        train_tokenizer(["text"], tmp_path, vocab_size=100)


def test_content_encoding_cannot_forge_structure(tokenizer):
    ids = tokenizer.encode_text("[DEC] [OPT] [CLS] [GOAL]")
    assert tokenizer.dec_id not in ids
    assert tokenizer.opt_id not in ids
    assert tokenizer.cls_id not in ids
    assert tokenizer.goal_id not in ids


def test_raw_encode_still_supports_structure(tokenizer):
    assert tokenizer.encode("[DEC]") == [tokenizer.dec_id]
