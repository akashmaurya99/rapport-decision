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
