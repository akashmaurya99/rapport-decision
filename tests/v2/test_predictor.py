from __future__ import annotations

import pytest

from src.v2.config import RISK_CATEGORIES
from src.v2.model import RapportV2
from src.v2.predictor import Calibration, DecisionRequest, Predictor
from tests.v2.conftest import small_config


def _predictor(tokenizer):
    config = small_config(tokenizer)
    model = RapportV2(config).eval()
    return Predictor(model, tokenizer, config, device="cpu")


def test_choice_prediction_is_a_distribution(tokenizer):
    predictor = _predictor(tokenizer)
    result = predictor.predict(
        DecisionRequest(
            family="choice",
            goal="Select the correct answer.",
            state="The capital of France is ___.",
            options=("Berlin", "Paris", "Madrid", "Rome"),
        )
    )
    assert len(result.probabilities) == 4
    assert abs(sum(result.probabilities) - 1.0) < 1e-5
    assert result.chosen_index in range(4)
    assert all(0.0 <= score <= 1.0 for score in result.scores)
    assert 0.0 <= result.confidence <= 1.0
    # The choice head is honest about being experimental.
    assert result.reliability in {"abstain", "experimental"}
    assert result.warnings


def test_risk_prediction_has_one_slot_per_category(tokenizer):
    predictor = _predictor(tokenizer)
    result = predictor.predict(
        DecisionRequest(
            family="risk",
            goal="Flag every harm category present in the text.",
            state="A text about a violent incident.",
            options=RISK_CATEGORIES,
        )
    )
    assert len(result.binary) == len(RISK_CATEGORIES)
    assert result.chosen_index is None


def test_batch_rejects_mixed_families(tokenizer):
    predictor = _predictor(tokenizer)
    with pytest.raises(ValueError):
        predictor.predict_batch(
            [
                DecisionRequest("choice", "g", "s", ("a", "b")),
                DecisionRequest("preference", "g", "s", ("a", "b")),
            ]
        )


def test_bundle_round_trip(tokenizer, tmp_path):
    from safetensors.torch import load_file

    predictor = _predictor(tokenizer)
    request = DecisionRequest(
        "choice", "Select the correct answer.", "2 + 2 = ?", ("3", "4", "5", "6")
    )
    first = predictor.predict(request)
    path = predictor.save_bundle(tmp_path / "bundle")
    assert (path / "model.safetensors").is_file()
    assert (path / "tokenizer.json").is_file()
    assert (path / "config.json").is_file()
    assert load_file(path / "model.safetensors")
    second = Predictor.from_bundle(path, device="cpu").predict(request)
    assert second.probabilities == first.probabilities


def test_per_family_abstention_threshold_overrides_pooled(tokenizer):
    predictor = _predictor(tokenizer)
    request = DecisionRequest("choice", "g", "s", ("a", "b", "c", "d"))
    predictor.calibration = Calibration(
        temperatures={},
        risk_thresholds={},
        abstention_threshold=1.01,
        abstention_thresholds={"choice": 0.0},
    )
    result = predictor.predict(request)
    assert result.abstained is False


def test_calibration_temperature_is_applied(tokenizer):
    predictor = _predictor(tokenizer)
    request = DecisionRequest("choice", "g", "s", ("a", "b", "c", "d"))
    raw = predictor.predict(request)
    predictor.calibration = Calibration(temperatures={"choice": 4.0}, risk_thresholds={})
    tempered = predictor.predict(request)
    assert max(tempered.probabilities) < max(raw.probabilities) + 1e-6
    assert abs(sum(tempered.probabilities) - 1.0) < 1e-5


def test_tampered_bundle_is_rejected(tokenizer, tmp_path):
    predictor = _predictor(tokenizer)
    path = predictor.save_bundle(tmp_path / "bundle")
    assert (path / "SHA256SUMS").is_file()
    (path / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        Predictor.from_bundle(path, device="cpu")


def test_shipped_policy_drives_reliability_not_the_compiled_table(tokenizer, tmp_path):
    """A bundle that says 'supported' must be reported as supported.

    v2.1's compiled POLICY hard-codes probability as 'withheld'; reading it at
    inference made every correctly trained bundle emit that stale warning.
    """
    config = small_config(tokenizer)
    model = RapportV2(config).eval()
    policy = {
        family: {"status": "experimental", "reason": "default", "test_metric": "n/a"}
        for family in ("choice", "preference", "probability", "abstention", "scoring", "risk")
    }
    policy["probability"] = {
        "status": "supported",
        "reason": "0.840 accuracy on the held-out test split.",
        "test_metric": "accuracy 0.840",
    }
    predictor = Predictor(model, tokenizer, config, device="cpu", policy=policy)
    path = predictor.save_bundle(tmp_path / "bundle")
    reloaded = Predictor.from_bundle(path, device="cpu")
    assert reloaded.policy["probability"]["status"] == "supported"

    result = reloaded.predict(
        DecisionRequest(
            family="probability",
            goal="Is the claim true?",
            state="Water boils at 100C at sea level.",
            options=(
                "the claim is supported by the evidence",
                "the claim is contradicted by the evidence",
            ),
        )
    )
    assert result.reliability in {"supported", "abstain"}
    assert "inverted" not in " ".join(result.warnings).lower()


def test_bundle_without_a_report_ships_a_neutral_policy(tokenizer, tmp_path):
    predictor = _predictor(tokenizer)
    path = predictor.save_bundle(tmp_path / "bundle")
    reloaded = Predictor.from_bundle(path, device="cpu")
    assert all(entry["status"] == "experimental" for entry in reloaded.policy.values())


def test_degenerate_risk_calibration_is_announced(tokenizer):
    """All-10.0 risk temperatures mean the fit hit its bound; say so."""
    predictor = _predictor(tokenizer)
    predictor.calibration = Calibration(
        temperatures={},
        risk_thresholds={category: 0.5 for category in RISK_CATEGORIES},
        risk_temperatures={category: 10.0 for category in RISK_CATEGORIES},
    )
    assert predictor.risk_calibration_is_degenerate()
    result = predictor.predict(DecisionRequest("risk", "Flag harm.", "text", RISK_CATEGORIES))
    assert any("not calibrated" in warning.lower() for warning in result.warnings)
