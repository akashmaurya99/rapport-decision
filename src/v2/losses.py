"""Losses for RAPPORT v2.

Every objective is explicit and unit-tested. The listwise families (choice,
preference, probability, abstention) share one objective: softmax cross-entropy
over the decision slots, which is ListNet top-1 and, at k=2, Bradley–Terry.
Scoring adds a pairwise ranking term; risk uses per-category weighted BCE.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def listwise_ce(logits: Tensor, gold: Tensor, soft: Tensor | None = None) -> Tensor:
    """Listwise softmax cross-entropy over option slots.

    ``logits`` is ``[B, N]`` (padding slots must already be ``-inf``);
    ``gold`` is ``[B]``; ``soft`` optionally carries a full target distribution
    (e.g. FEVER's NEI as 0.5/0.5) and overrides ``gold``.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be [B, N], got {tuple(logits.shape)}")
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    if soft is not None:
        if soft.shape != logits.shape:
            raise ValueError("soft targets must match logits shape")
        target = soft / soft.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return -(target * log_probs).sum(dim=-1).mean()
    if gold.dim() != 1 or gold.shape[0] != logits.shape[0]:
        raise ValueError("gold must be [B]")
    return F.nll_loss(log_probs, gold.long())


def bradley_terry(logits: Tensor, gold: Tensor) -> Tensor:
    """Pairwise logistic loss against every non-gold option."""
    gold_score = logits.gather(1, gold.long().unsqueeze(-1))
    diff = gold_score - logits
    mask = torch.ones_like(diff, dtype=torch.bool)
    mask.scatter_(1, gold.long().unsqueeze(-1), False)
    diff = diff.masked_fill(~mask, 0.0)
    per_row = -F.logsigmoid(diff).sum(dim=-1)
    counts = mask.sum(dim=-1).clamp_min(1)
    return (per_row / counts).mean()


def score_regression(
    scores: Tensor,
    targets: Tensor,
    mask: Tensor,
    ranking_weight: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """SmoothL1 on absolute scores plus a pairwise ranking term.

    Returns ``(total, regression)`` so the trainer can log the two parts.
    """
    mask = mask.to(scores.dtype)
    diff = (scores - targets) * mask
    regression = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="sum")
    regression = regression / mask.sum().clamp_min(1.0)

    # Pairwise ranking: for every pair whose targets differ, the score order
    # should follow the target order. This is what stops the head from
    # regressing to the dataset mean (the v1 failure mode).
    batch, width = scores.shape
    si = scores.unsqueeze(2).expand(batch, width, width)
    sj = scores.unsqueeze(1).expand(batch, width, width)
    ti = targets.unsqueeze(2).expand(batch, width, width)
    tj = targets.unsqueeze(1).expand(batch, width, width)
    pair_mask = (mask.unsqueeze(2) * mask.unsqueeze(1)).bool()
    order = (ti - tj).abs() > 1e-6
    pair_mask = pair_mask & order
    sign = torch.sign(ti - tj)
    ranking = -F.logsigmoid((si - sj) * sign)
    ranking = (ranking * pair_mask).sum() / pair_mask.sum().clamp_min(1)
    return regression + ranking_weight * ranking, regression


def risk_bce(
    logits: Tensor,
    targets: Tensor,
    pos_weight: Tensor | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """Per-category BCE for the multi-label risk head."""
    loss = F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), pos_weight=pos_weight, reduction="none"
    )
    if mask is not None:
        mask = mask.to(loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def binary_ce(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
    """Binary cross-entropy for a single decision slot (noul)."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    if mask is not None:
        mask = mask.to(loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def total_loss(
    family: str,
    output,  # V2Output (kept untyped to avoid a circular import)
    labels: dict,
    *,
    pos_weight: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Dispatch the family objective and return ``(loss, components)``."""
    if family in {"choice", "preference", "probability", "abstention"}:
        soft = labels.get("soft")
        loss = listwise_ce(output.choice_logits, labels["gold"], soft=soft)
        return loss, {"listwise": float(loss.detach())}
    if family == "scoring":
        loss, regression = score_regression(
            output.scores, labels["scores"], labels["score_mask"]
        )
        return loss, {
            "score": float(loss.detach()),
            "regression": float(regression.detach()),
        }
    if family == "risk":
        loss = risk_bce(
            output.binary_logits,
            labels["risk"],
            pos_weight=pos_weight,
            mask=labels.get("risk_mask"),
        )
        return loss, {"risk": float(loss.detach())}
    raise ValueError(f"unsupported family {family!r}")
