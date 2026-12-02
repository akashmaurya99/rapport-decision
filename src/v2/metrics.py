"""Evaluation metrics for RAPPORT v2.

Only per-family metrics are reported. Pooling a 4-option choice task with a
2-option abstention task produces a meaningless headline number, which is what
v1 did. Chance-corrected accuracy is included so each family is comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
from torch import Tensor


def accuracy(logits: Tensor, gold: Tensor) -> float:
    if logits.numel() == 0:
        return 0.0
    return float((logits.argmax(dim=-1) == gold.long()).float().mean())


def chance_corrected(acc: float, n_options: float) -> float:
    """``(acc - 1/k) / (1 - 1/k)``; 0 = chance, 1 = perfect."""
    if n_options <= 1:
        return 0.0
    chance = 1.0 / n_options
    return float((acc - chance) / (1.0 - chance))


def expected_calibration_error(
    confidences: Sequence[float] | Tensor,
    correct: Sequence[float] | Tensor,
    n_bins: int = 15,
) -> float:
    """Mass-weighted ECE (the v1 unweighted bin mean was noise-dominated)."""
    conf = torch.as_tensor(confidences, dtype=torch.float64).flatten()
    hit = torch.as_tensor(correct, dtype=torch.float64).flatten()
    if conf.numel() == 0:
        return 0.0
    if conf.numel() != hit.numel():
        raise ValueError("confidences and correct must have the same length")
    bins = torch.linspace(0.0, 1.0, n_bins + 1)
    total = conf.numel()
    ece = 0.0
    for index in range(n_bins):
        low, high = bins[index], bins[index + 1]
        if index == n_bins - 1:
            member = (conf >= low) & (conf <= high)
        else:
            member = (conf >= low) & (conf < high)
        count = int(member.sum())
        if count == 0:
            continue
        ece += (count / total) * abs(float(hit[member].mean()) - float(conf[member].mean()))
    return float(ece)


def brier(probabilities: Sequence[float] | Tensor, targets: Sequence[float] | Tensor) -> float:
    p = torch.as_tensor(probabilities, dtype=torch.float64).flatten()
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    return float(((p - y) ** 2).mean()) if p.numel() else 0.0


def nll(probabilities: Sequence[float] | Tensor, targets: Sequence[float] | Tensor) -> float:
    p = torch.as_tensor(probabilities, dtype=torch.float64).flatten().clamp(1e-9, 1 - 1e-9)
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    return float((-(y * p.log() + (1 - y) * (1 - p).log())).mean()) if p.numel() else 0.0


def auroc(scores: Sequence[float] | Tensor, labels: Sequence[float] | Tensor) -> float:
    """Rank-based AUROC (ties handled with average ranks)."""
    s = torch.as_tensor(scores, dtype=torch.float64).flatten()
    y = torch.as_tensor(labels, dtype=torch.float64).flatten().bool()
    if s.numel() == 0 or y.all() or (~y).all():
        return 0.0
    order = torch.argsort(s)
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, s.numel() + 1, dtype=torch.float64)
    # average |ranks| at equal scores
    sorted_s = s[order]
    start = 0
    while start < s.numel():
        end = start + 1
        while end < s.numel() and sorted_s[end] == sorted_s[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positives = int(y.sum())
    negatives = int((~y).sum())
    rank_sum = float(ranks[y].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(scores: Sequence[float] | Tensor, labels: Sequence[float] | Tensor) -> float:
    s = torch.as_tensor(scores, dtype=torch.float64).flatten()
    y = torch.as_tensor(labels, dtype=torch.float64).flatten().bool()
    if s.numel() == 0 or y.sum() == 0:
        return 0.0
    order = torch.argsort(s, descending=True)
    hits = y[order]
    cumulative = torch.cumsum(hits.to(torch.float64), dim=0)
    precision = cumulative / torch.arange(1, s.numel() + 1, dtype=torch.float64)
    return float((precision * hits).sum() / hits.sum())


def spearman(x: Sequence[float] | Tensor, y: Sequence[float] | Tensor) -> float:
    a = torch.as_tensor(x, dtype=torch.float64).flatten()
    b = torch.as_tensor(y, dtype=torch.float64).flatten()
    if a.numel() < 2:
        return 0.0
    ra = _rank(a)
    rb = _rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(ra.norm() * rb.norm())
    return float((ra * rb).sum() / denom) if denom else 0.0


def _rank(values: Tensor) -> Tensor:
    order = torch.argsort(values)
    ranks = torch.empty_like(values)
    ranks[order] = torch.arange(1, values.numel() + 1, dtype=values.dtype)
    return ranks


def macro_f1(predictions: Tensor, targets: Tensor) -> float:
    pred = predictions.bool()
    gold = targets.bool()
    scores: list[float] = []
    for index in range(gold.shape[1]):
        tp = int((pred[:, index] & gold[:, index]).sum())
        fp = int((pred[:, index] & ~gold[:, index]).sum())
        fn = int((~pred[:, index] & gold[:, index]).sum())
        if tp + fp + fn == 0:
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(sum(scores) / len(scores)) if scores else 0.0


def selective_accuracy(
    confidences: Sequence[float] | Tensor,
    correct: Sequence[float] | Tensor,
    coverage: float,
) -> float:
    conf = torch.as_tensor(confidences, dtype=torch.float64).flatten()
    hit = torch.as_tensor(correct, dtype=torch.float64).flatten()
    if conf.numel() == 0:
        return 0.0
    keep = max(1, int(round(conf.numel() * coverage)))
    order = torch.argsort(conf, descending=True)[:keep]
    return float(hit[order].mean())


@dataclass
class MetricSummary:
    """Container so a report can be serialized without inventing fields."""

    family: str
    n: int
    values: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float | int | str]:
        return {"family": self.family, "n": self.n, **self.values}
