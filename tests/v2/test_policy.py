from __future__ import annotations

import pytest

from src.v2.config import FAMILIES
from src.v2.policy import family_policy, supported_families


def test_supported_families_are_explicit():
    # probability is withheld: the v2.1 head learned an inverted label mapping.
    assert set(supported_families()) == {"abstention", "preference"}


def test_probability_is_withheld_not_advertised():
    policy = family_policy("probability")
    assert policy.status == "experimental"
    assert "inverted" in policy.reason.lower()
    assert "0.829" not in policy.test_metric


def test_experimental_families_are_not_presented_as_supported():
    for family in ("choice", "scoring", "risk"):
        policy = family_policy(family)
        assert policy.status == "experimental"
        assert policy.reason


def test_unknown_family_is_rejected():
    with pytest.raises(KeyError):
        family_policy("nope")


def test_derive_policy_reads_the_real_nested_report_schema():
    """The shipped report nests listwise families under ``calibrated``.

    Reading only top-level keys silently produced "No accuracy in the report."
    for every listwise head, which made the bundle look more cautious than the
    measurements justify. This test uses the exact shape evaluate.py writes.
    """
    from src.v2.policy import derive_policy

    def listwise(accuracy: float, normalized: float) -> dict:
        block = {"accuracy": accuracy, "normalized_accuracy": normalized, "nll": 0.4}
        return {"n": 100.0, "raw": dict(block), "calibrated": dict(block)}

    report = {
        "probability": listwise(0.84, 0.68),
        "abstention": listwise(0.61, 0.22),
        "preference": listwise(0.64, 0.28),
        "choice": listwise(0.32, 0.10),
        # scoring and risk are flat in evaluate.py
        "scoring": {"pairwise": 0.52, "mae": 0.26},
        "risk": {"macro_f1": 0.17, "auroc_macro": 0.84},
    }
    policy = derive_policy(report)
    assert policy["probability"].status == "supported"
    assert policy["abstention"].status == "experimental"
    assert policy["preference"].status == "supported"
    assert policy["choice"].status == "experimental"
    assert policy["scoring"].status == "experimental"
    assert policy["risk"].status == "experimental"
    # the reason must quote the measured number, not a hard-coded one
    assert "0.840" in policy["probability"].test_metric
    assert "AUROC 0.840" in policy["risk"].reason


def test_derive_policy_flags_missing_families_instead_of_guessing():
    from src.v2.policy import derive_policy

    policy = derive_policy({"probability": {"n": 1.0}})
    assert all(item.status == "experimental" for item in policy.values())
    assert "No accuracy" in policy["probability"].reason


def test_load_policy_never_falls_back_to_the_compiled_table(tmp_path):
    """A bundle without policy.json must claim nothing, not inherit v2.1."""
    from src.v2.policy import load_policy

    policy = load_policy(tmp_path)
    assert set(policy) == set(FAMILIES)
    assert all(entry["status"] == "experimental" for entry in policy.values())
    assert all("no policy.json" in entry["reason"].lower() for entry in policy.values())


def test_load_policy_validates_each_family(tmp_path):
    import json

    from src.v2.policy import load_policy

    (tmp_path / "policy.json").write_text(
        json.dumps({"probability": {"status": "supported", "reason": "ok", "test_metric": "x"}})
    )
    policy = load_policy(tmp_path)
    assert policy["probability"]["status"] == "supported"
    assert policy["abstention"]["status"] == "experimental"
    assert "no entry" in policy["abstention"]["reason"]


def test_choice_policy_accepts_the_test_report_metric_name():
    """The test report stores normalized accuracy as ``chance_corrected``."""
    from src.v2.policy import derive_policy

    report = {
        "choice": {
            "n": 3028.0,
            "raw": {"accuracy": 0.32, "chance_corrected": 0.093},
            "calibrated": {"accuracy": 0.32, "chance_corrected": 0.093},
        }
    }
    policy = derive_policy(report)
    assert policy["choice"].status == "experimental"
    assert "No normalized_accuracy" not in policy["choice"].reason
    assert "0.093" in policy["choice"].test_metric


def test_scoring_needs_absolute_accuracy_not_only_pairwise():
    """v3: pairwise 0.562 but normalized MAE -0.012 must stay experimental."""
    from src.v2.policy import derive_policy

    report = {
        "scoring": {
            "pairwise": 0.562,
            "spearman": 0.146,
            "normalized_mae": -0.012,
            "mae": 0.242,
        }
    }
    policy = derive_policy(report)
    assert policy["scoring"].status == "experimental"
    assert "do not rank" in policy["scoring"].reason
    assert "normalized MAE -0.012" in policy["scoring"].reason


def test_scoring_is_supported_only_when_it_beats_a_constant_baseline():
    from src.v2.policy import derive_policy

    report = {
        "scoring": {
            "pairwise": 0.63,
            "spearman": 0.31,
            "normalized_mae": 0.18,
            "mae": 0.190,
        }
    }
    assert derive_policy(report)["scoring"].status == "supported"
