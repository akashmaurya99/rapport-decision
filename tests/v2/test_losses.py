from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from src.v2.losses import (
    asymmetric_loss,
    bradley_terry,
    coral_loss,
    listwise_ce,
    pairwise_ranking,
    risk_bce,
    total_loss,
)


def test_listwise_matches_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(3, 4)
    gold = torch.tensor([0, 2, 1])
    assert torch.allclose(listwise_ce(logits, gold), F.cross_entropy(logits, gold), atol=1e-6)


def test_listwise_ignores_padding_without_nan():
    logits = torch.tensor([[1.0, 0.0, float("-inf"), float("-inf")]])
    gold = torch.tensor([1])
    value = listwise_ce(logits, gold)
    assert torch.isfinite(value)


def test_soft_targets_ignore_padding_and_normalize():
    logits = torch.tensor([[1.0, 0.0, float("-inf"), float("-inf")]])
    soft = torch.tensor([[0.4, 0.4, 0.2, 0.0]])
    value = listwise_ce(logits, torch.tensor([0]), soft=soft)
    assert torch.isfinite(value)


def test_bradley_terry_ignores_padded_slots():
    logits = torch.tensor([[5.0, 0.0, float("-inf"), float("-inf")]])
    gold = torch.tensor([0])
    value = bradley_terry(logits, gold)
    assert torch.isfinite(value)
    assert value < 0.1


def test_coral_loss_is_zero_for_confident_correct_levels():
    logits = torch.tensor([[[8.0, 8.0, 8.0, 8.0]]])
    targets = torch.tensor([[1.0]])
    mask = torch.ones(1, 1)
    assert float(coral_loss(logits, targets, mask)) < 1e-3
    wrong = torch.tensor([[[-8.0, -8.0, -8.0, -8.0]]])
    assert float(coral_loss(wrong, targets, mask)) > 1.0


def test_pairwise_ranking_scores_correct_order_better():
    targets = torch.tensor([[0.9, 0.1, 0.5]])
    mask = torch.ones_like(targets)
    good = pairwise_ranking(targets.clone(), targets, mask)
    bad = pairwise_ranking(1.0 - targets, targets, mask)
    assert float(good) < float(bad)


def test_asymmetric_loss_prefers_correct_predictions():
    logits = torch.tensor([[4.0, -4.0]])
    targets = torch.tensor([[1.0, 0.0]])
    good = asymmetric_loss(logits, targets)
    bad = asymmetric_loss(-logits, targets)
    assert float(good) < float(bad)


def test_risk_bce_matches_manual_bce():
    logits = torch.zeros(2, 3)
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    expected = F.binary_cross_entropy_with_logits(logits, targets)
    assert torch.allclose(risk_bce(logits, targets), expected)


def test_total_loss_dispatch():
    output = types.SimpleNamespace(
        choice_logits=torch.zeros(1, 3),
        scores=torch.tensor([[0.5, 0.5, 0.5]]),
        score_logits=torch.zeros(1, 3, 4),
        binary_logits=torch.zeros(1, 3),
    )
    loss, parts = total_loss("choice", output, {"gold": torch.tensor([1])})
    assert float(loss) > 0 and "listwise" in parts
    loss, parts = total_loss(
        "scoring",
        output,
        {"scores": torch.tensor([[1.0, 0.0, 1.0]]), "score_mask": torch.ones(1, 3)},
    )
    assert float(loss) >= 0 and "coral" in parts and "ranking" in parts
    loss, parts = total_loss("risk", output, {"risk": torch.tensor([[1.0, 0.0, 0.0]])})
    assert float(loss) > 0 and "risk" in parts


def test_total_loss_rejects_unknown_family():
    output = types.SimpleNamespace(choice_logits=torch.zeros(1, 2))
    try:
        total_loss("nope", output, {})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
