from __future__ import annotations

import pytest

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


def test_derive_policy_uses_the_test_report():
    from src.v2.policy import derive_policy

    report = {
        "probability": {"accuracy": 0.84},
        "abstention": {"accuracy": 0.61},
        "preference": {"accuracy": 0.64},
        "choice": {"normalized_accuracy": 0.10},
        "scoring": {"pairwise": 0.52},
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
