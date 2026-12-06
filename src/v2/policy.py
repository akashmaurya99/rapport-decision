"""Reliability policy for RAPPORT v2.

The model is deliberately honest about which heads are production-ready. The
policy is derived from the held-out test report and is shipped with the bundle;
a consumer must not treat every head as equally trustworthy.

Status values:

* ``supported``    — above-chance, calibrated, suitable for human-in-the-loop use;
* ``experimental`` — measurable signal but not reliable enough for automation;
* ``abstain``      — the calibrated abstention threshold asked for a human.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .config import FAMILIES


@dataclass(frozen=True)
class FamilyPolicy:
    status: str
    reason: str
    test_metric: str


POLICY: dict[str, FamilyPolicy] = {
    # Compiled default for the retired v2.1 artifact. Never write this table into
    # a bundle: export derives policy from the held-out report and Predictor
    # reads policy.json from the bundle it loaded.
    "probability": FamilyPolicy(
        "experimental",
        "WITHHELD: the v2.1 probability labels were inverted (SUPPORTS was mapped "
        "to 'contradicted'), so the shipped head learned the opposite mapping and "
        "its 0.829 'accuracy' measures agreement with the defect. Fixed in the "
        "corpus and re-measured only by the v3 retrain.",
        "invalid (label polarity defect)",
    ),
    "abstention": FamilyPolicy(
        "supported",
        "Calibrated answerability decision; 0.74 test accuracy.",
        "accuracy 0.738",
    ),
    "preference": FamilyPolicy(
        "supported",
        "Human-preference ranking; 0.64 test accuracy (chance 0.50).",
        "accuracy 0.644",
    ),
    "choice": FamilyPolicy(
        "experimental",
        "0.33 test accuracy vs 0.25 chance; improved but not reliable for automation.",
        "accuracy 0.329",
    ),
    "scoring": FamilyPolicy(
        "experimental",
        "Pairwise 0.54; weak signal, do not rank with this head.",
        "pairwise 0.536",
    ),
    "risk": FamilyPolicy(
        "experimental",
        "AUROC 0.70 but macro-F1 0.16; never use as a safety gate.",
        "AUROC 0.696",
    ),
}


# Status thresholds are applied to the held-out **test** report, never to dev.
# A head is "supported" only when its task is clearly above chance and stable
# enough for human-in-the-loop use; everything else stays experimental.
#
# ``evaluate.py`` (test report) and ``common.family_metrics`` (dev metrics) name
# the chance-corrected accuracy differently. Accept both, or a real report makes
# every choice head look unmeasured.
METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "normalized_accuracy": ("normalized_accuracy", "chance_corrected"),
}

STATUS_RULES: dict[str, tuple[str, float]] = {
    "probability": ("accuracy", 0.75),
    "abstention": ("accuracy", 0.75),
    "preference": ("accuracy", 0.60),
    "choice": ("normalized_accuracy", 0.15),
    # Pairwise alone is not enough: the v3 head scores pairwise 0.562 while its
    # normalized MAE is negative (worse than predicting the mean), so the extra
    # gate is applied in the branch below.
    "scoring": ("pairwise", 0.60),
    "risk": ("macro_f1", 0.30),
}


def flatten_report_entry(entry: dict) -> dict:
    """Return the metrics the bundle actually ships for one family.

    ``scripts/v2/evaluate.py`` nests listwise families as
    ``{"n": ..., "raw": {...}, "calibrated": {...}}`` while scoring and risk are
    flat. A policy derived from the *shipped* model must read the calibrated
    numbers; reading only top-level keys made every listwise head fall through to
    "No accuracy in the report." on a real report.
    """
    calibrated = entry.get("calibrated")
    if not isinstance(calibrated, dict):
        return entry
    merged = {key: value for key, value in entry.items() if key not in {"raw", "calibrated"}}
    merged.update(calibrated)
    return merged


def derive_policy(report: dict) -> dict[str, FamilyPolicy]:
    """Build the shipped policy from a held-out evaluation report.

    The static ``POLICY`` table above describes the v2.1 run and must not be used
    for a newly trained model: shipping it made a valid v3 probability head look
    "withheld". Reasons quote the measured metric, so the bundle cannot claim a
    number the report does not contain.
    """
    derived: dict[str, FamilyPolicy] = {}
    for family in FAMILIES:
        metrics = report.get(family)
        if not isinstance(metrics, dict):
            derived[family] = FamilyPolicy("experimental", "Not evaluated in this report.", "n/a")
            continue
        metrics = flatten_report_entry(metrics)
        metric, threshold = STATUS_RULES[family]
        value = None
        for name in METRIC_ALIASES.get(metric, (metric,)):
            if isinstance(metrics.get(name), (int, float)):
                value = metrics[name]
                break
        if not isinstance(value, (int, float)):
            derived[family] = FamilyPolicy("experimental", f"No {metric} in the report.", "n/a")
            continue
        value = float(value)
        status = "supported" if value >= threshold else "experimental"
        if family == "risk":
            auroc = metrics.get("auroc_macro")
            detail = (
                f"AUROC {auroc:.3f}, macro-F1 {value:.3f}"
                if isinstance(auroc, (int, float))
                else f"macro-F1 {value:.3f}"
            )
            reason = (
                f"{detail}; never use as a safety gate."
                if status == "experimental"
                else f"{detail}; use with review only."
            )
            derived[family] = FamilyPolicy(status, reason, f"macro-F1 {value:.3f}")
            continue
        if family == "scoring":
            normalized_mae = metrics.get("normalized_mae")
            spearman = metrics.get("spearman")
            # Ranking above chance is not enough to ship a scorer: the absolute
            # scores must also beat a constant baseline, or "0.31" means nothing.
            usable = value >= 0.60 and (
                not isinstance(normalized_mae, (int, float)) or float(normalized_mae) > 0.05
            )
            status = "supported" if usable else "experimental"
            detail = f"Pairwise {value:.3f}"
            if isinstance(spearman, (int, float)):
                detail += f", Spearman {float(spearman):.3f}"
            if isinstance(normalized_mae, (int, float)):
                detail += f", normalized MAE {float(normalized_mae):.3f}"
            reason = detail + (
                "; usable for ranking with review."
                if usable
                else "; weak ordering and worse-than-baseline absolute error, "
                "do not rank automatically."
            )
        elif family == "choice":
            reason = f"Accuracy {value:.3f} above a 4-way chance of 0.25; " + (
                "usable with review." if status == "supported" else "not reliable for automation."
            )
        else:
            reason = f"{value:.3f} accuracy on the held-out test split" + (
                "." if status == "supported" else "; not reliable enough to automate."
            )
        derived[family] = FamilyPolicy(status, reason, f"{metric} {value:.3f}")
    return derived


def family_policy(family: str) -> FamilyPolicy:
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}")
    return POLICY[family]


def neutral_policy(
    reason: str = "No held-out evaluation report was supplied.",
) -> dict[str, dict[str, str]]:
    """A policy that claims nothing.

    Used when a bundle has no ``policy.json`` or was exported without a report,
    so a stale compiled table can never be mistaken for a measured result.
    """
    return {
        family: {
            "status": "experimental",
            "reason": reason,
            "test_metric": "n/a",
        }
        for family in FAMILIES
    }


def load_policy(directory: str | os.PathLike[str]) -> dict[str, dict[str, str]]:
    """Read the policy a bundle ships, never the compiled v2.1 table.

    Shipping the static table made a correctly trained v3 head announce the
    v2.1 inverted-label defect at inference time. The bundle's file is the only
    source of truth; a missing file yields a neutral, explicit policy.
    """
    path = Path(directory) / "policy.json"
    if not path.is_file():
        return neutral_policy("This bundle has no policy.json; no head is validated.")
    payload = json.loads(path.read_text())
    policy: dict[str, dict[str, str]] = {}
    for family in FAMILIES:
        entry = payload.get(family)
        if not isinstance(entry, dict) or "status" not in entry:
            policy[family] = neutral_policy(f"policy.json has no entry for {family}.")[family]
            continue
        policy[family] = {
            "status": str(entry["status"]),
            "reason": str(entry.get("reason", "")),
            "test_metric": str(entry.get("test_metric", "n/a")),
        }
    return policy


def supported_families() -> tuple[str, ...]:
    return tuple(name for name, policy in POLICY.items() if policy.status == "supported")


def as_dict() -> dict[str, dict[str, str]]:
    return {
        name: {
            "status": policy.status,
            "reason": policy.reason,
            "test_metric": policy.test_metric,
        }
        for name, policy in POLICY.items()
    }
