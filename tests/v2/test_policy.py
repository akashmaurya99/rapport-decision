from __future__ import annotations

import pytest

from src.v2.policy import family_policy, supported_families


def test_supported_families_are_explicit():
    assert set(supported_families()) == {"probability", "abstention", "preference"}


def test_experimental_families_are_not_presented_as_supported():
    for family in ("choice", "scoring", "risk"):
        policy = family_policy(family)
        assert policy.status == "experimental"
        assert policy.reason


def test_unknown_family_is_rejected():
    with pytest.raises(KeyError):
        family_policy("nope")
