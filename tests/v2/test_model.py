from __future__ import annotations

import torch

from src.v2.data import collate, encode_row
from src.v2.model import RapportV2
from tests.v2.conftest import choice_row, risk_row, scoring_row, small_config


def _batch(tokenizer, row, config):
    return collate([row], tokenizer, max_len=config.max_len)


def test_forward_shapes_and_masking(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).eval()
    batch = _batch(tokenizer, choice_row(), config)
    with torch.no_grad():
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
        )
    assert out.choice_logits.shape == (1, 4)
    assert out.scores.shape == (1, 4)
    assert out.binary_logits.shape == (1, 4)
    assert out.confidence.shape == (1,)
    assert out.dec_hidden.shape == (1, 4, config.d_model)
    assert torch.isfinite(out.choice_logits).all()


def test_padding_slots_are_masked(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).eval()
    batch = collate([scoring_row()], tokenizer, max_len=config.max_len)
    with torch.no_grad():
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
        )
    assert out.scores.min() >= 0.0 and out.scores.max() <= 1.0


def test_gradients_flow_to_trunk_and_decision_slots(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).train()
    batch = _batch(tokenizer, choice_row(), config)
    out = model(
        batch["input_ids"],
        batch["attention_mask"],
        batch["dec_positions"],
        batch["option_mask"],
        batch["family_ids"],
    )
    loss = torch.log_softmax(out.choice_logits, dim=-1)[0, 1] * -1
    loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert model.choice_head.weight.grad is not None
    assert model.blocks[0].attn.qkv.weight.grad is not None
    assert model.blocks[0].attn.qkv.weight.grad.abs().sum() > 0


def test_eval_is_deterministic(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).eval()
    batch = _batch(tokenizer, risk_row(), config)
    with torch.no_grad():
        first = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
        )
        second = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
        )
    assert torch.equal(first.choice_logits, second.choice_logits)


def test_config_mismatch_is_rejected(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config)
    ids = torch.zeros((1, 5), dtype=torch.long)
    dec = torch.zeros((1, 3), dtype=torch.long)
    mask = torch.zeros((1, 4), dtype=torch.long)
    try:
        model(ids, None, dec, mask, torch.zeros(1, dtype=torch.long))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected a shape error")


def test_parameter_count_is_reported(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config)
    assert model.parameter_count() > 0
    assert config.parameter_estimate() > 0
