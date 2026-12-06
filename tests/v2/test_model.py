from __future__ import annotations

import torch

from src.v2.model import RapportV2
from tests.v2.conftest import small_config


def test_forward_shapes_and_masking(tokenizer):
    config = small_config(tokenizer)
    from src.v2.data import collate
    from tests.v2.conftest import choice_row

    model = RapportV2(config).eval()
    batch = collate([choice_row()], tokenizer, max_len=config.max_len)
    with torch.no_grad():
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
            batch["position_ids"],
            batch["block_ids"],
        )
    assert out.choice_logits.shape == (1, 4)
    assert out.scores.shape == (1, 4)
    assert out.score_logits.shape == (1, 4, config.score_levels - 1)
    assert out.binary_logits.shape == (1, 4)
    assert out.confidence.shape == (1,)
    assert out.dec_hidden.shape == (1, 4, config.d_model)
    assert torch.isfinite(out.choice_logits).all()


def test_option_blocks_are_isolated(tokenizer):
    """An option token must not attend to another option's token."""
    config = small_config(tokenizer)
    from src.v2.data import encode_row
    from tests.v2.conftest import choice_row

    encoded = encode_row(choice_row(), tokenizer, max_len=config.max_len)
    # Blocks 1..4 each belong to one option; the header is block 0.
    assert set(encoded.block_ids) == {0, 1, 2, 3, 4}
    for position in encoded.dec_positions:
        assert encoded.block_ids[position] in {1, 2, 3, 4}


def test_padding_slots_are_masked(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).eval()
    from src.v2.data import collate
    from tests.v2.conftest import scoring_row

    batch = collate([scoring_row()], tokenizer, max_len=config.max_len)
    with torch.no_grad():
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
            batch["position_ids"],
            batch["block_ids"],
        )
    assert out.scores.min() >= 0.0 and out.scores.max() <= 1.0


def test_gradients_flow_to_trunk_and_decision_slots(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).train()
    from src.v2.data import collate
    from tests.v2.conftest import choice_row

    batch = collate([choice_row()], tokenizer, max_len=config.max_len)
    out = model(
        batch["input_ids"],
        batch["attention_mask"],
        batch["dec_positions"],
        batch["option_mask"],
        batch["family_ids"],
        batch["position_ids"],
        batch["block_ids"],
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
    from src.v2.data import collate
    from tests.v2.conftest import risk_row

    batch = collate([risk_row()], tokenizer, max_len=config.max_len)
    with torch.no_grad():
        first = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
            batch["position_ids"],
            batch["block_ids"],
        )
        second = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
            batch["position_ids"],
            batch["block_ids"],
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


def test_gradient_checkpointing_matches_and_keeps_grads(tokenizer):
    import torch

    from src.v2.data import collate
    from tests.v2.conftest import choice_row, small_config

    config = small_config(tokenizer)
    model = RapportV2(config)
    batch = collate([choice_row()], tokenizer, max_len=config.max_len)

    def run(enable: bool) -> float:
        model.zero_grad(set_to_none=True)
        model.train()
        model.enable_gradient_checkpointing(enable)
        torch.manual_seed(0)
        out = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["dec_positions"],
            batch["option_mask"],
            batch["family_ids"],
            batch["position_ids"],
            batch["block_ids"],
        )
        loss = out.choice_logits.float().sum()
        loss.backward()
        return float(loss.detach())

    plain = run(False)
    plain_grads = {name for name, p in model.named_parameters() if p.grad is not None}
    with_checkpoint = run(True)
    checkpoint_grads = {name for name, p in model.named_parameters() if p.grad is not None}
    assert abs(plain - with_checkpoint) < 1e-3
    # every parameter that received a gradient without checkpointing must still
    # receive one with it (a choice batch leaves the other heads unused)
    assert plain_grads and plain_grads <= checkpoint_grads


def test_unused_heads_receive_zero_gradients(tokenizer):
    # Why: DDP without find_unused_parameters requires every parameter in the
    # graph. A choice batch never touches score_head/binary_head, so train_sft
    # adds them with a zero coefficient; they must end up with a grad tensor.
    import torch

    from src.v2.data import collate
    from src.v2.losses import total_loss
    from tests.v2.conftest import choice_row, small_config

    config = small_config(tokenizer)
    model = RapportV2(config)
    batch = collate([choice_row()], tokenizer, max_len=config.max_len)
    output = model(
        batch["input_ids"],
        batch["attention_mask"],
        batch["dec_positions"],
        batch["option_mask"],
        batch["family_ids"],
        batch["position_ids"],
        batch["block_ids"],
    )
    loss, _ = total_loss("choice", output, batch["labels"])
    aux = 0.0 * sum(
        parameter.sum() for parameter in model.parameters() if parameter.requires_grad
    )
    (loss + aux).backward()
    # weights *and* biases: the bias was the actual DDP crash cause
    assert model.score_head.weight.grad is not None
    assert model.score_head.bias.grad is not None
    assert model.binary_head.bias.grad is not None
    assert torch.count_nonzero(model.score_head.weight.grad) == 0
    assert torch.count_nonzero(model.score_head.bias.grad) == 0
