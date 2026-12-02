from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from src.v2.losses import (
    bradley_terry,
    listwise_ce,
    risk_bce,
    score_regression,
    total_loss,
)


def test_listwise_matches_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(3, 4)
    gold = torch.tensor([0, 2, 1])
    expected = F.cross_entropy(logits, gold)
    assert torch.allclose(listwise_ce(logits, gold), expected, atol=1e-6)


def test_soft_targets_are_a_distribution():
    logits = torch.zeros(1, 2)
    soft = torch.tensor([[0.5, 0.5]])
    value = float(listwise_ce(logits, torch.tensor([0]), soft=soft))
    assert abs(value - 0.693147) < 1e-4


def test_bradley_terry_prefers_the_gold_option():
    good = torch.tensor([[5.0, 0.0]])
    bad = torch.tensor([[0.0, 5.0]])
    gold = torch.tensor([0])
    assert float(bradley_terry(good, gold)) < float(bradley_terry(bad, gold))


def test_score_regression_is_zero_at_the_target_and_positive_otherwise():
    targets = torch.tensor([[0.9, 0.1, 0.5]])
    mask = torch.ones_like(targets)
    perfect, regression = score_regression(targets.clone(), targets, mask)
    # SmoothL1 is exactly zero at the target; the pairwise logistic term is
    # positive at any finite margin (RankNet semantics) but small.
    assert float(regression) < 1e-5
    assert float(perfect) < 0.7
    wrong, _ = score_regression(torch.tensor([[0.1, 0.9, 0.5]]), targets, mask)
    assert float(wrong) > float(perfect)


def test_risk_bce_matches_manual_bce():
    logits = torch.zeros(2, 3)
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    expected = F.binary_cross_entropy_with_logits(logits, targets)
    assert torch.allclose(risk_bce(logits, targets), expected)


def test_risk_pos_weight_changes_the_loss():
    logits = torch.zeros(1, 2)
    targets = torch.tensor([[1.0, 0.0]])
    plain = float(risk_bce(logits, targets))
    weighted = float(risk_bce(logits, targets, pos_weight=torch.tensor([10.0, 1.0])))
    assert weighted > plain


def test_total_loss_dispatch():
    output = types.SimpleNamespace(
        choice_logits=torch.zeros(1, 3),
        scores=torch.tensor([[0.5, 0.5, 0.5]]),
        binary_logits=torch.zeros(1, 3),
    )
    loss, parts = total_loss(
        "choice", output, {"gold": torch.tensor([1])}
    )
    assert float(loss) > 0 and "listwise" in parts
    loss, parts = total_loss(
        "scoring",
        output,
        {"scores": torch.tensor([[1.0, 0.0, 1.0]]), "score_mask": torch.ones(1, 3)},
    )
    assert float(loss) >= 0 and "regression" in parts
    loss, parts = total_loss(
        "risk", output, {"risk": torch.tensor([[1.0, 0.0, 0.0]])}
    )
    assert float(loss) > 0 and "risk" in parts


def test_total_loss_rejects_unknown_family():
    output = types.SimpleNamespace(choice_logits=torch.zeros(1, 2))
    try:
        total_loss("nope", output, {})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
