"""Losses for RAPPORT v2.

Every objective is explicit and unit-tested:

* **Listwise** (choice, preference, probability, abstention): softmax
  cross-entropy over decision slots (ListNet top-1; Bradley–Terry at k=2).
* **Scoring**: CORAL ordinal loss over the five-level target, plus a pairwise
  ranking term on the expected level.
* **Risk**: asymmetric loss (ASL) for the multi-label head.

Padding is handled with a finite-logit mask everywhere; a padded slot can never
contribute a NaN or dilute a per-row normalizer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _finite(logits: Tensor) -> Tensor:
    return torch.isfinite(logits)


def listwise_ce(logits: Tensor, gold: Tensor, soft: Tensor | None = None) -> Tensor:
    """Listwise softmax cross-entropy with explicit padding handling."""
    if logits.dim() != 2:
        raise ValueError(f"logits must be [B, N], got {tuple(logits.shape)}")
    valid = _finite(logits)
    safe = logits.masked_fill(~valid, -1e4)
    log_probs = torch.log_softmax(safe.float(), dim=-1)
    log_probs = log_probs.masked_fill(~valid, 0.0)

    if soft is not None:
        if soft.shape != logits.shape:
            raise ValueError("soft targets must match logits shape")
        target = soft.float().masked_fill(~valid, 0.0)
        mass = target.sum(dim=-1)
        keep = mass > 0
        if not keep.any():
            return logits.sum() * 0.0
        target = target / mass.clamp_min(1e-9).unsqueeze(-1)
        return -(target * log_probs).sum(dim=-1)[keep].mean()

    gold = gold.long()
    rows = torch.arange(logits.shape[0], device=logits.device)
    if not valid[rows, gold].all():
        raise ValueError("gold points at a padded / non-finite slot")
    return -log_probs[rows, gold].mean()


def bradley_terry(logits: Tensor, gold: Tensor) -> Tensor:
    """Pairwise logistic loss against every real non-gold option."""
    valid = _finite(logits)
    gold_score = logits.gather(1, gold.long().unsqueeze(-1))
    diff = gold_score - logits
    compare = valid.clone()
    compare.scatter_(1, gold.long().unsqueeze(-1), False)
    diff = diff.masked_fill(~compare, 0.0)
    per_row = (-F.logsigmoid(diff) * compare).sum(dim=-1)
    counts = compare.sum(dim=-1)
    keep = counts > 0
    if not keep.any():
        return logits.sum() * 0.0
    return (per_row[keep] / counts[keep]).mean()


def pairwise_ranking(scores: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    """Pairwise logistic ranking on predicted scores (ties excluded)."""
    mask = mask.bool()
    batch, width = scores.shape
    si = scores.unsqueeze(2).expand(batch, width, width)
    sj = scores.unsqueeze(1).expand(batch, width, width)
    ti = targets.unsqueeze(2).expand(batch, width, width)
    tj = targets.unsqueeze(1).expand(batch, width, width)
    pair = mask.unsqueeze(2) & mask.unsqueeze(1) & ((ti - tj).abs() > 1e-6)
    if not pair.any():
        return scores.sum() * 0.0
    sign = torch.sign(ti - tj)
    return (-F.logsigmoid((si - sj) * sign)[pair]).mean()


def coral_loss(score_logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    """CORAL ordinal loss. ``score_logits`` is ``[B, N, L-1]``."""
    if score_logits.dim() != 3:
        raise ValueError("score_logits must be [B, N, L-1]")
    levels = score_logits.shape[-1]
    mask = mask.bool()
    if not mask.any():
        return score_logits.sum() * 0.0
    level = (targets.float() * levels).round().clamp(0, levels)
    thresholds = torch.arange(levels, device=score_logits.device)
    binary = (level.unsqueeze(-1) > thresholds).float()
    loss = F.binary_cross_entropy_with_logits(score_logits.float(), binary, reduction="none").mean(
        dim=-1
    )
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def asymmetric_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
    pos_weight: Tensor | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Asymmetric loss for multi-label classification (Ridnik et al., ICCV 2021)."""
    targets = targets.float()
    probabilities = torch.sigmoid(logits.float())
    p_pos = probabilities
    p_neg = (1.0 - probabilities + clip).clamp(max=1.0)
    with torch.no_grad():
        weight = targets * (1.0 - p_pos).pow(gamma_pos) + (1.0 - targets) * p_pos.pow(gamma_neg)
        if pos_weight is not None:
            weight = weight * torch.where(
                targets > 0.5, pos_weight.to(weight.dtype), torch.ones_like(weight)
            )
    loss = (
        -(
            targets * torch.log(p_pos.clamp_min(1e-9))
            + (1.0 - targets) * torch.log(p_neg.clamp_min(1e-9))
        )
        * weight
    )
    if mask is not None:
        mask = mask.to(loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def risk_bce(
    logits: Tensor,
    targets: Tensor,
    pos_weight: Tensor | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Plain weighted BCE (kept as a baseline / ablation)."""
    loss = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), pos_weight=pos_weight, reduction="none"
    )
    if mask is not None:
        mask = mask.to(loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def binary_ce(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    if mask is not None:
        mask = mask.to(loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def total_loss(
    family: str,
    output,
    labels: dict,
    *,
    pos_weight: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Dispatch the family objective and return ``(loss, components)``."""
    if family in {"choice", "preference", "probability", "abstention"}:
        loss = listwise_ce(output.choice_logits, labels["gold"], soft=labels.get("soft"))
        return loss, {"listwise": float(loss.detach())}
    if family == "scoring":
        coral = coral_loss(output.score_logits, labels["scores"], labels["score_mask"])
        ranking = pairwise_ranking(output.scores, labels["scores"], labels["score_mask"])
        loss = coral + 0.5 * ranking
        return loss, {
            "score": float(loss.detach()),
            "coral": float(coral.detach()),
            "ranking": float(ranking.detach()),
        }
    if family == "risk":
        loss = asymmetric_loss(
            output.binary_logits,
            labels["risk"],
            pos_weight=pos_weight,
            mask=labels.get("risk_mask"),
        )
        return loss, {"risk": float(loss.detach())}
    raise ValueError(f"unsupported family {family!r}")
