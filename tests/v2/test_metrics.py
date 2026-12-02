from __future__ import annotations

import torch

from src.v2.metrics import (
    accuracy,
    auroc,
    average_precision,
    chance_corrected,
    expected_calibration_error,
    macro_f1,
    selective_accuracy,
    spearman,
)


def test_accuracy_and_chance_correction():
    logits = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    gold = torch.tensor([0, 0])
    assert accuracy(logits, gold) == 0.5
    assert chance_corrected(0.25, 4) == 0.0
    assert chance_corrected(1.0, 4) == 1.0


def test_ece_is_zero_when_group_confidence_matches_accuracy():
    # 20% confident and 20% correct, then 100% confident and 100% correct.
    confidence = [0.2] * 5 + [1.0] * 5
    correct = [1.0, 0.0, 0.0, 0.0, 0.0] + [1.0] * 5
    assert expected_calibration_error(confidence, correct, n_bins=5) < 1e-9


def test_ece_is_positive_when_overconfident():
    confidence = [0.9, 0.9, 0.9, 0.9]
    correct = [0.0, 0.0, 0.0, 0.0]
    assert expected_calibration_error(confidence, correct, n_bins=5) > 0.8


def test_auroc_perfect_and_inverted():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0


def test_average_precision_perfect():
    assert average_precision([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0


def test_spearman_monotonic():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-6
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-6


def test_macro_f1():
    pred = torch.tensor([[1, 0], [0, 1], [0, 0]])
    gold = torch.tensor([[1, 0], [0, 1], [1, 0]])
    value = macro_f1(pred, gold)
    assert 0.0 < value < 1.0


def test_selective_accuracy_improves_with_confidence():
    confidence = [0.9, 0.8, 0.2, 0.1]
    correct = [1, 1, 0, 0]
    assert selective_accuracy(confidence, correct, 0.5) == 1.0
    assert selective_accuracy(confidence, correct, 1.0) == 0.5
