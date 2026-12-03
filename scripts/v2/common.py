"""Shared helpers for the v2 training and evaluation scripts."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Iterable

import torch

from src.v2.config import RISK_CATEGORIES
from src.v2.metrics import (
    accuracy,
    auroc,
    average_precision,
    balanced_accuracy,
    macro_f1,
    multiclass_brier,
    multiclass_nll,
    spearman,
)


def read_rows(path: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    if not os.path.isfile(path):
        return []
    return pq.read_table(path).to_pylist()


def group_by_family(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)
    return dict(grouped)


def _nanmean(values: list[float]) -> float:
    finite = [value for value in values if value == value]  # NaN check
    return float(sum(finite) / len(finite)) if finite else float("nan")


def pairwise_accuracy(scores: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> float:
    mask = mask.bool()
    batch, width = scores.shape
    si = scores.unsqueeze(2).expand(batch, width, width)
    sj = scores.unsqueeze(1).expand(batch, width, width)
    ti = targets.unsqueeze(2).expand(batch, width, width)
    tj = targets.unsqueeze(1).expand(batch, width, width)
    pair = mask.unsqueeze(2) & mask.unsqueeze(1) & ((ti - tj).abs() > 1e-6)
    if not pair.any():
        return 0.0
    correct = ((si - sj) * torch.sign(ti - tj)) > 0
    return float(correct[pair].float().mean())


@torch.no_grad()
def family_metrics(
    family: str,
    logits: torch.Tensor,
    scores: torch.Tensor,
    binary_logits: torch.Tensor,
    confidence: torch.Tensor,
    labels: dict[str, Any],
) -> dict[str, float]:
    """Per-family metrics. Never pools different families together."""
    out: dict[str, float] = {}
    if family in {"choice", "preference", "probability", "abstention"}:
        gold = labels["gold"]
        safe = logits.float().masked_fill(~torch.isfinite(logits), -1e4)
        out["accuracy"] = accuracy(logits, gold)
        valid = torch.isfinite(logits).sum(dim=-1).float()
        chance = (1.0 / valid).mean()
        correct = (safe.argmax(dim=-1) == gold).float().mean()
        out["normalized_accuracy"] = float((correct - chance) / (1.0 - chance))
        out["nll"] = multiclass_nll(logits, gold)
        out["brier"] = multiclass_brier(logits, gold)
        out["confidence_mean"] = float(confidence.float().mean())
        out["n"] = float(gold.numel())
    elif family == "scoring":
        mask = labels["score_mask"].bool()
        predicted = scores[mask]
        target = labels["scores"][mask]
        out["mae"] = float((predicted - target).abs().mean())
        out["spearman"] = spearman(predicted, target)
        out["pairwise"] = pairwise_accuracy(scores, labels["scores"], labels["score_mask"])
        # Chance-correct against the best constant predictor (the row mean).
        baseline = (target - target.mean()).abs().mean()
        out["normalized_mae"] = float(1.0 - out["mae"] / baseline) if float(baseline) > 0 else 0.0
        out["n"] = float(mask.sum())
    elif family == "risk":
        target = labels["risk"]
        probabilities = torch.sigmoid(binary_logits.float())
        predictions = (probabilities >= 0.5).float()
        out["macro_f1"] = macro_f1(predictions, target)
        out["balanced_accuracy"] = balanced_accuracy(predictions, target)
        out["auroc_macro"] = _nanmean(
            [auroc(probabilities[:, i], target[:, i]) for i in range(target.shape[1])]
        )
        out["ap_macro"] = _nanmean(
            [average_precision(probabilities[:, i], target[:, i]) for i in range(target.shape[1])]
        )
        out["n"] = float(target.numel())
        out["n_pos"] = float(target.sum())
    out["confidence_mean"] = out.get("confidence_mean", float(confidence.float().mean()))
    return out


def macro_score(metrics: dict[str, dict[str, float]]) -> float:
    """Dev-selection score, chance-corrected per family.

    * listwise: ``normalized_accuracy`` (0 = chance);
    * scoring: ``normalized_mae`` (0 = constant predictor);
    * risk: ``balanced_accuracy`` (0 = never fires).
    """
    values: list[float] = []
    for family, values_for_family in metrics.items():
        if family in {"choice", "preference", "probability", "abstention"}:
            values.append(values_for_family.get("normalized_accuracy", 0.0))
        elif family == "scoring":
            values.append(values_for_family.get("normalized_mae", 0.0))
        elif family == "risk":
            values.append(values_for_family.get("balanced_accuracy", 0.0))
    return float(sum(values) / len(values)) if values else 0.0


def risk_pos_weight(rows: list[dict[str, Any]]) -> torch.Tensor:
    """Corpus-level positive weights (never per-batch)."""
    counts = torch.zeros(len(RISK_CATEGORIES), dtype=torch.float32)
    positives = torch.zeros(len(RISK_CATEGORIES), dtype=torch.float32)
    for row in rows:
        counts += 1
        positives += torch.tensor(row["labels"]["risk"], dtype=torch.float32)
    negatives = counts - positives
    weights = negatives / positives.clamp_min(1.0)
    return weights.clamp(0.1, 50.0)


def save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def resolve_amp(requested: str, device: torch.device) -> tuple[torch.dtype, bool]:
    """Return ``(autocast_dtype, use_autocast)`` for a training run.

    ``auto`` picks bf16 on Ampere/Ada (RTX 30/40, A100) and fp16 elsewhere on
    CUDA. bf16 needs no loss scaling, which removes GradScaler from the 4090
    recipe entirely.
    """
    if requested == "fp32" or device.type != "cuda":
        return torch.float32, False
    if requested == "auto":
        requested = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    if requested == "bfloat16":
        return torch.bfloat16, True
    if requested == "float16":
        return torch.float16, True
    raise SystemExit(f"unknown --dtype {requested!r}")


def make_adamw(
    parameter_groups,
    *,
    lr: float,
    betas=(0.9, 0.95),
    weight_decay: float,
    device: torch.device,
    disabled: bool = False,
):
    """AdamW with the fused CUDA kernel when available, plain otherwise."""
    fused = device.type == "cuda" and not disabled
    try:
        return torch.optim.AdamW(
            parameter_groups,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            fused=fused,
        )
    except (RuntimeError, TypeError) as error:
        print(f"[optim] fused AdamW unavailable ({error}); using the default kernel")
        return torch.optim.AdamW(
            parameter_groups, lr=lr, betas=betas, weight_decay=weight_decay
        )


def choose_device(explicit: str | None = None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
