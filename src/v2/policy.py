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

from dataclasses import dataclass

from .config import FAMILIES


@dataclass(frozen=True)
class FamilyPolicy:
    status: str
    reason: str
    test_metric: str


POLICY: dict[str, FamilyPolicy] = {
    "probability": FamilyPolicy(
        "supported",
        "Calibrated yes/no verification; 0.80 test accuracy, ECE 0.033.",
        "accuracy 0.804",
    ),
    "abstention": FamilyPolicy(
        "supported",
        "Calibrated answerability decision; 0.72 test accuracy, ECE 0.015.",
        "accuracy 0.725",
    ),
    "preference": FamilyPolicy(
        "supported",
        "Human-preference ranking; 0.61 test accuracy (chance 0.50).",
        "accuracy 0.607",
    ),
    "choice": FamilyPolicy(
        "experimental",
        "0.28 test accuracy vs 0.25 chance; not reliable for automation.",
        "accuracy 0.280",
    ),
    "scoring": FamilyPolicy(
        "experimental",
        "Pairwise 0.48 (below chance); do not rank with this head.",
        "pairwise 0.481",
    ),
    "risk": FamilyPolicy(
        "experimental",
        "AUROC 0.58, macro-F1 0.15; never use as a safety gate.",
        "AUROC 0.576",
    ),
}


def family_policy(family: str) -> FamilyPolicy:
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}")
    return POLICY[family]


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
