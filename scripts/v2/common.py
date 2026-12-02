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
    macro_f1,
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


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = {
                inner_key: inner_value.to(device) if torch.is_tensor(inner_value) else inner_value
                for inner_key, inner_value in value.items()
            }
        else:
            moved[key] = value
    return moved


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
        out["accuracy"] = accuracy(logits, gold)
        probs = torch.softmax(logits.float(), dim=-1)
        out["confidence_mean"] = float(probs.max(dim=-1).values.mean())
        # Chance-corrected accuracy, so a 4-option family is comparable to a
        # 2-option family during dev selection.
        valid = torch.isfinite(logits).sum(dim=-1).float()
        chance = (1.0 / valid).mean()
        correct = (logits.argmax(dim=-1) == gold).float().mean()
        out["normalized_accuracy"] = float(
            (correct - chance) / (1.0 - chance)
        )
        out["n"] = float(gold.numel())
    elif family == "scoring":
        mask = labels["score_mask"].bool()
        predicted = scores[mask]
        target = labels["scores"][mask]
        out["mae"] = float((predicted - target).abs().mean())
        out["spearman"] = spearman(predicted, target)
        out["n"] = float(mask.sum())
    elif family == "risk":
        target = labels["risk"]
        probs = torch.sigmoid(binary_logits.float())
        predictions = (probs >= 0.5).float()
        out["macro_f1"] = macro_f1(predictions, target)
        aurocs = [
            auroc(probs[:, i], target[:, i]) for i in range(target.shape[1])
        ]
        out["auroc_macro"] = float(sum(aurocs) / len(aurocs))
        out["n"] = float(target.numel())
    out["confidence_mean"] = out.get(
        "confidence_mean", float(confidence.float().mean())
    )
    return out


def macro_score(metrics: dict[str, dict[str, float]]) -> float:
    """A single dev-selection score, chance-corrected per family.

    choice/preference/probability/abstention: accuracy (2-way or 4-way, kept
    as raw accuracy for selection only); scoring: 1 - MAE; risk: macro F1.
    """
    values: list[float] = []
    for family, values_for_family in metrics.items():
        if family in {"choice", "preference", "probability", "abstention"}:
            values.append(values_for_family.get("normalized_accuracy", 0.0))
        elif family == "scoring":
            values.append(max(0.0, 1.0 - values_for_family["mae"]))
        elif family == "risk":
            values.append(values_for_family.get("macro_f1", 0.0))
    return float(sum(values) / len(values)) if values else 0.0


def risk_pos_weight(rows: list[dict[str, Any]]) -> torch.Tensor:
    """Corpus-level positive weights (never per-batch, which v1 did)."""
    counts = torch.zeros(len(RISK_CATEGORIES), dtype=torch.float32)
    positives = torch.zeros(len(RISK_CATEGORIES), dtype=torch.float32)
    for row in rows:
        flags = row["labels"]["risk"]
        counts += 1
        positives += torch.tensor(flags, dtype=torch.float32)
    negatives = counts - positives
    weights = negatives / positives.clamp_min(1.0)
    return weights.clamp(0.1, 50.0)


def save_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def choose_device(explicit: str | None = None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
