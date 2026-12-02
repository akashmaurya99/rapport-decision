"""Evaluation metrics for RAPPORT v2.

Per-family only. Pooling a 4-option choice task with a 2-option abstention task
produces a meaningless headline number (the v1 disease). Every probabilistic
metric states what it measures: multiclass NLL/Brier for listwise families,
per-label BCE/Brier for risk, and top-label ECE for confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


def accuracy(logits: Tensor, gold: Tensor) -> float:
    if logits.numel() == 0:
        return 0.0
    safe = logits.masked_fill(~torch.isfinite(logits), -1e4)
    return float((safe.argmax(dim=-1) == gold.long()).float().mean())


def chance_corrected(acc: float, n_options: float) -> float:
    """``(acc - 1/k) / (1 - 1/k)``; 0 = chance, 1 = perfect."""
    if n_options <= 1:
        return 0.0
    chance = 1.0 / n_options
    return float((acc - chance) / (1.0 - chance))


def multiclass_nll(logits: Tensor, gold: Tensor) -> float:
    """True multiclass negative log-likelihood of the gold option."""
    safe = logits.float().masked_fill(~torch.isfinite(logits), -1e4)
    log_probs = torch.log_softmax(safe, dim=-1)
    rows = torch.arange(safe.shape[0], device=safe.device)
    return float(-log_probs[rows, gold.long()].mean())


def multiclass_brier(probabilities: Tensor, gold: Tensor) -> float:
    """Multiclass Brier: sum_k (p_k - y_k)^2, averaged over rows."""
    probs = torch.softmax(
        probabilities.float().masked_fill(~torch.isfinite(probabilities), -1e4), dim=-1
    )
    one_hot = F.one_hot(gold.long(), num_classes=probs.shape[-1]).float()
    return float(((probs - one_hot) ** 2).sum(dim=-1).mean())


def expected_calibration_error(
    confidences: Sequence[float] | Tensor,
    correct: Sequence[float] | Tensor,
    n_bins: int = 15,
) -> float:
    """Mass-weighted top-label ECE (v1 used an unweighted bin mean)."""
    conf = torch.as_tensor(confidences, dtype=torch.float64).flatten()
    hit = torch.as_tensor(correct, dtype=torch.float64).flatten()
    if conf.numel() == 0:
        return 0.0
    if conf.numel() != hit.numel():
        raise ValueError("confidences and correct must have the same length")
    finite = torch.isfinite(conf) & torch.isfinite(hit)
    conf, hit = conf[finite], hit[finite]
    if conf.numel() == 0:
        return 0.0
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
    """Binary Brier score (risk / answerability)."""
    p = torch.as_tensor(probabilities, dtype=torch.float64).flatten()
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    return float(((p - y) ** 2).mean()) if p.numel() else 0.0


def nll(probabilities: Sequence[float] | Tensor, targets: Sequence[float] | Tensor) -> float:
    """Binary log-loss (risk / answerability)."""
    p = torch.as_tensor(probabilities, dtype=torch.float64).flatten().clamp(1e-9, 1 - 1e-9)
    y = torch.as_tensor(targets, dtype=torch.float64).flatten()
    return float((-(y * p.log() + (1 - y) * (1 - p).log())).mean()) if p.numel() else 0.0


# ---------------------------------------------------------------------------
# Ranking / detection
# ---------------------------------------------------------------------------


def _average_ranks(values: Tensor) -> Tensor:
    """Ranks with ties assigned their average rank."""
    order = torch.argsort(values)
    ranks = torch.empty_like(values)
    ranks[order] = torch.arange(1, values.numel() + 1, dtype=values.dtype)
    sorted_values = values[order]
    start = 0
    while start < values.numel():
        end = start + 1
        while end < values.numel() and sorted_values[end] == sorted_values[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def auroc(scores: Sequence[float] | Tensor, labels: Sequence[float] | Tensor) -> float:
    s = torch.as_tensor(scores, dtype=torch.float64).flatten()
    y = torch.as_tensor(labels, dtype=torch.float64).flatten().bool()
    if s.numel() == 0 or y.all() or (~y).all():
        return float("nan")
    ranks = _average_ranks(s)
    positives = int(y.sum())
    negatives = int((~y).sum())
    rank_sum = float(ranks[y].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(scores: Sequence[float] | Tensor, labels: Sequence[float] | Tensor) -> float:
    s = torch.as_tensor(scores, dtype=torch.float64).flatten()
    y = torch.as_tensor(labels, dtype=torch.float64).flatten().bool()
    if s.numel() == 0 or y.sum() == 0:
        return float("nan")
    order = torch.argsort(s, descending=True)
    hits = y[order]
    cumulative = torch.cumsum(hits.to(torch.float64), dim=0)
    precision = cumulative / torch.arange(1, s.numel() + 1, dtype=torch.float64)
    return float((precision * hits).sum() / hits.sum())


def spearman(x: Sequence[float] | Tensor, y: Sequence[float] | Tensor) -> float:
    a = torch.as_tensor(x, dtype=torch.float64).flatten()
    b = torch.as_tensor(y, dtype=torch.float64).flatten()
    if a.numel() < 2 or a.numel() != b.numel():
        return 0.0
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(ra.norm() * rb.norm())
    return float((ra * rb).sum() / denom) if denom else 0.0


def macro_f1(predictions: Tensor, targets: Tensor) -> float:
    """Macro-F1 over **all** declared columns (zero_division=0)."""
    pred = predictions.bool()
    gold = targets.bool()
    if gold.shape[1] == 0:
        return 0.0
    scores: list[float] = []
    for index in range(gold.shape[1]):
        tp = int((pred[:, index] & gold[:, index]).sum())
        fp = int((pred[:, index] & ~gold[:, index]).sum())
        fn = int((~pred[:, index] & gold[:, index]).sum())
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(sum(scores) / len(scores))


def balanced_accuracy(predictions: Tensor, targets: Tensor) -> float:
    """Mean of (recall + specificity) / 2 over evaluable categories.

    A predictor that fires on everything gets recall 1 but specificity 0, so
    the score is 0.5, not 1.0 (v1's recall-only metric was gameable).
    """
    pred = predictions.bool()
    gold = targets.bool()
    scores: list[float] = []
    for index in range(gold.shape[1]):
        positive = gold[:, index]
        negative = ~positive
        if positive.sum() == 0 or negative.sum() == 0:
            continue
        recall = int((pred[:, index] & positive).sum()) / int(positive.sum())
        specificity = int((~pred[:, index] & negative).sum()) / int(negative.sum())
        scores.append(0.5 * (recall + specificity))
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
    family: str
    n: int
    values: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float | int | str]:
        return {"family": self.family, "n": self.n, **self.values}
