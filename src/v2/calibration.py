"""Post-hoc calibration for RAPPORT v2.

Fitted on a calibration split that is disjoint from both checkpoint selection
and test. Every fit has an explicit fallback instead of a silent clamp:

* temperature: ``1.0`` when the split is too small or single-class;
* risk threshold: ``1.01`` (never fires) when dev lacks positives/negatives;
* abstention: ``1.01`` (abstain everywhere) when the error budget is infeasible.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import RISK_CATEGORIES

MIN_TEMPERATURE_ITEMS = 50
MIN_RISK_POSITIVES = 20
MIN_RISK_NEGATIVES = 200
TEMPERATURE_BOUNDS = (0.5, 5.0)


def fit_temperature(logits: Tensor, gold: Tensor, *, max_iter: int = 100) -> float:
    """Fit one temperature by minimizing listwise NLL (LBFGS on log T)."""
    logits = logits.float().detach()
    gold = gold.long().detach()
    if logits.numel() == 0 or gold.numel() < MIN_TEMPERATURE_ITEMS:
        return 1.0
    valid = torch.isfinite(logits)
    rows = torch.arange(logits.shape[0], device=logits.device)
    if not valid[rows, gold].all():
        return 1.0
    predictions = logits.masked_fill(~valid, -1e4).argmax(dim=-1)
    correct = int((predictions == gold).sum())
    if correct == 0 or correct == gold.numel():
        return 1.0

    safe = logits.masked_fill(~valid, -1e4)
    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    low, high = TEMPERATURE_BOUNDS

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_t).clamp(low, high)
        loss = F.cross_entropy(safe / temperature, gold)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).clamp(low, high).item())


def apply_temperature(logits: Tensor, temperature: float) -> Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits.float() / float(temperature)


def fit_binary_temperature(
    logits: Tensor,
    targets: Tensor,
    bounds: tuple[float, float] = TEMPERATURE_BOUNDS,
) -> float:
    """Temperature for a binary head (risk / answerability)."""
    logits = logits.float().detach().flatten()
    targets = targets.float().detach().flatten()
    if logits.numel() < MIN_TEMPERATURE_ITEMS:
        return 1.0
    if targets.sum() == 0 or targets.sum() == targets.numel():
        return 1.0
    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    low, high = bounds

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_t).clamp(low, high)
        loss = F.binary_cross_entropy_with_logits(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).clamp(low, high).item())


def fit_risk_temperatures(
    logits: Tensor,
    targets: Tensor,
    bounds: tuple[float, float] = (0.25, 10.0),
) -> dict[str, float]:
    """One temperature per risk category.

    A single scalar for eight independent heads is the wrong model: categories
    have very different prevalence and confidence. Each category is fitted on
    its own calibration column, with the same degeneracy guards.
    """
    if logits.dim() != 2 or logits.shape != targets.shape:
        raise ValueError("risk logits and targets must be [N, C] with equal shape")
    if logits.shape[1] != len(RISK_CATEGORIES):
        raise ValueError(
            f"expected {len(RISK_CATEGORIES)} risk columns, got {logits.shape[1]}"
        )
    return {
        name: fit_binary_temperature(logits[:, index], targets[:, index], bounds)
        for index, name in enumerate(RISK_CATEGORIES)
    }


def fit_risk_thresholds(
    probabilities: Tensor,
    targets: Tensor,
    max_fpr: float = 0.05,
    *,
    min_positives: int = MIN_RISK_POSITIVES,
    min_negatives: int = MIN_RISK_NEGATIVES,
) -> dict[str, float]:
    """Per-category thresholds maximizing recall subject to FPR <= max_fpr.

    A category without enough dev evidence gets ``1.01`` (never fires). This is
    fail-closed: v1's ``0.5`` default fired on ~half of all inputs.
    """
    probs = torch.as_tensor(probabilities, dtype=torch.float64)
    gold = torch.as_tensor(targets, dtype=torch.float64)
    if probs.shape != gold.shape:
        raise ValueError("probabilities and targets must have the same shape")
    if probs.shape[1] != len(RISK_CATEGORIES):
        raise ValueError(
            f"expected {len(RISK_CATEGORIES)} risk columns, got {probs.shape[1]}"
        )
    thresholds: dict[str, float] = {}
    for index, name in enumerate(RISK_CATEGORIES):
        column = probs[:, index]
        positive = gold[:, index] > 0.5
        negative = ~positive
        n_pos = int(positive.sum())
        n_neg = int(negative.sum())
        if n_pos < min_positives or n_neg < min_negatives:
            thresholds[name] = 1.01
            continue
        best_threshold = 1.01
        best_recall = -1.0
        for threshold in torch.unique(column).tolist():
            fired = column >= threshold
            fpr = float((fired & negative).sum()) / max(1, n_neg)
            if fpr > max_fpr:
                continue
            recall = float((fired & positive).sum()) / max(1, n_pos)
            if recall > best_recall:
                best_recall = recall
                best_threshold = float(threshold)
        thresholds[name] = best_threshold
    return thresholds


def fit_abstention_threshold(
    confidences: Sequence[float] | Tensor,
    correct: Sequence[float] | Tensor,
    *,
    max_error: float = 0.05,
) -> float:
    """Smallest threshold whose selective error <= max_error.

    Scans the whole sorted prefix (v1 stopped at the first violation and
    understated coverage) and returns ``1.01`` if nothing is feasible.
    """
    conf = torch.as_tensor(confidences, dtype=torch.float64).flatten()
    hit = torch.as_tensor(correct, dtype=torch.float64).flatten()
    if conf.numel() == 0:
        return 1.01
    order = torch.argsort(conf, descending=True)
    conf = conf[order]
    hit = hit[order]
    best_threshold = 1.01
    best_count = 0
    cumulative = torch.cumsum(hit, dim=0)
    for count in range(1, conf.numel() + 1):
        error = 1.0 - float(cumulative[count - 1]) / count
        if error <= max_error and count > best_count:
            best_count = count
            best_threshold = float(conf[count - 1])
    return best_threshold


def coverage_curve(
    confidences: Sequence[float] | Tensor,
    correct: Sequence[float] | Tensor,
    steps: int = 20,
) -> list[tuple[float, float, float]]:
    """Return ``[(coverage, selective_accuracy, threshold), ...]``."""
    conf = torch.as_tensor(confidences, dtype=torch.float64).flatten()
    hit = torch.as_tensor(correct, dtype=torch.float64).flatten()
    if conf.numel() == 0:
        return []
    order = torch.argsort(conf, descending=True)
    conf = conf[order]
    hit = hit[order]
    curve: list[tuple[float, float, float]] = []
    for step in range(1, steps + 1):
        count = max(1, int(round(conf.numel() * step / steps)))
        curve.append(
            (
                count / conf.numel(),
                float(hit[:count].mean()),
                float(conf[count - 1]),
            )
        )
    return curve
