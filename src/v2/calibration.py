"""Post-hoc calibration for RAPPORT v2.

Fitted on dev only, never on the split used for checkpoint selection or test.
Temperature scaling is the standard 1-parameter fix (Guo et al., ICML 2017);
risk thresholds and the abstention threshold are fitted to explicit operating
constraints rather than defaults.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import RISK_CATEGORIES


def fit_temperature(
    logits: Tensor,
    gold: Tensor,
    *,
    max_iter: int = 100,
) -> float:
    """Fit a single temperature by minimizing listwise NLL (LBFGS on log T)."""
    logits = logits.float().detach()
    gold = gold.long().detach()
    if logits.numel() == 0:
        return 1.0
    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_t).clamp(0.05, 20.0)
        loss = F.cross_entropy(logits / temperature, gold)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).clamp(0.05, 20.0).item())


def apply_temperature(logits: Tensor, temperature: float) -> Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return logits.float() / float(temperature)


def fit_binary_temperature(logits: Tensor, targets: Tensor) -> float:
    """Temperature for a binary head (noul / answerability)."""
    logits = logits.float().detach().flatten()
    targets = targets.float().detach().flatten()
    if logits.numel() == 0:
        return 1.0
    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_t).clamp(0.05, 20.0)
        loss = F.binary_cross_entropy_with_logits(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).clamp(0.05, 20.0).item())


def fit_risk_thresholds(
    probabilities: Tensor,
    targets: Tensor,
    max_fpr: float = 0.05,
) -> dict[str, float]:
    """Per-category thresholds maximizing recall subject to FPR <= max_fpr.

    Returns a mapping ``category name -> threshold``. A category that cannot
    meet the budget gets ``1.01`` (never fires), which is fail-closed.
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
        positive = gold[:, index].bool()
        negative = ~positive
        if positive.sum() == 0 or negative.sum() == 0:
            thresholds[name] = 0.5
            continue
        candidates = torch.unique(column)
        best_threshold = 1.01
        best_recall = -1.0
        for threshold in candidates.tolist():
            fired = column >= threshold
            fpr = float((fired & negative).sum()) / max(1, int(negative.sum()))
            if fpr > max_fpr:
                continue
            recall = float((fired & positive).sum()) / max(1, int(positive.sum()))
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
    """Smallest confidence threshold whose selective error <= max_error.

    If no threshold achieves the budget, returns ``1.0`` (abstain everywhere),
    which is the honest fail-closed answer.
    """
    conf = torch.as_tensor(confidences, dtype=torch.float64).flatten()
    hit = torch.as_tensor(correct, dtype=torch.float64).flatten()
    if conf.numel() == 0:
        return 1.0
    order = torch.argsort(conf, descending=True)
    conf = conf[order]
    hit = hit[order]
    best = 1.0
    for count in range(1, conf.numel() + 1):
        error = 1.0 - float(hit[:count].mean())
        if error <= max_error:
            best = float(conf[count - 1])
        else:
            break
    return best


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
