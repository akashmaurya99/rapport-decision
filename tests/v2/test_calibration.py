from __future__ import annotations

import torch

from src.v2.calibration import (
    apply_temperature,
    coverage_curve,
    fit_abstention_threshold,
    fit_binary_temperature,
    fit_risk_thresholds,
    fit_temperature,
)
from src.v2.config import RISK_CATEGORIES


def test_temperature_is_positive_and_softens_overconfidence():
    logits = torch.tensor([[8.0, 0.0]] * 60)
    # Half the labels disagree with the very confident prediction, so NLL is
    # minimized by softening (T > 1).
    gold = torch.tensor([0, 1] * 30)
    temperature = fit_temperature(logits, gold)
    assert temperature > 1.0
    softened = apply_temperature(logits, temperature)
    assert float(softened[0, 0]) < float(logits[0, 0])


def test_binary_temperature_is_positive():
    logits = torch.tensor([5.0] * 20 + [-5.0] * 20)
    targets = torch.tensor([1.0] * 20 + [0.0] * 20)
    assert fit_binary_temperature(logits, targets) > 0


def test_risk_thresholds_fail_closed_without_dev_evidence():
    probabilities = torch.full((50, len(RISK_CATEGORIES)), 0.9)
    targets = torch.zeros((50, len(RISK_CATEGORIES)))
    thresholds = fit_risk_thresholds(probabilities, targets, max_fpr=0.05)
    assert all(value > 1.0 for value in thresholds.values())


def test_risk_thresholds_respect_the_fpr_budget():
    probabilities = torch.tensor(
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.7],
            [0.1, 0.3],
            [0.05, 0.2],
            [0.1, 0.1],
        ]
    )
    targets = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )
    padded = torch.zeros(probabilities.shape[0], len(RISK_CATEGORIES))
    padded[:, 0] = probabilities[:, 0]
    padded[:, 1] = probabilities[:, 1]
    padded_targets = torch.zeros_like(padded)
    padded_targets[:, 0] = targets[:, 0]
    padded_targets[:, 1] = targets[:, 1]
    thresholds = fit_risk_thresholds(
        padded, padded_targets, max_fpr=0.0, min_positives=1, min_negatives=1
    )
    assert set(thresholds) == set(RISK_CATEGORIES)
    fired = padded[:, 0] >= thresholds[RISK_CATEGORIES[0]]
    assert int((fired & (padded_targets[:, 0] == 0)).sum()) == 0


def test_abstention_threshold_honors_the_error_budget():
    confidence = torch.tensor([0.95, 0.9, 0.85, 0.4, 0.3, 0.2])
    correct = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    threshold = fit_abstention_threshold(confidence, correct, max_error=0.1)
    kept = confidence >= threshold
    assert float(correct[kept].mean()) >= 0.9


def test_coverage_curve_is_monotone_in_coverage():
    curve = coverage_curve([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], steps=4)
    coverages = [point[0] for point in curve]
    assert coverages == sorted(coverages)


def test_risk_temperatures_are_per_category():
    from src.v2.calibration import fit_risk_temperatures

    torch.manual_seed(1)
    logits = torch.randn(400, len(RISK_CATEGORIES)) * 3
    targets = (torch.rand(400, len(RISK_CATEGORIES)) < 0.2).float()
    temperatures = fit_risk_temperatures(logits, targets)
    assert set(temperatures) == set(RISK_CATEGORIES)
    assert all(value > 0 for value in temperatures.values())
