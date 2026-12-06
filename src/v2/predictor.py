"""Inference API and deployable bundle for RAPPORT v2.

A request is a `(family, goal, state, options)` quadruple. The predictor runs
one bidirectional pass, reads the decision slot after each option, and returns
listwise probabilities, per-option scores, per-slot binary decisions, risk
flags (at the calibrated thresholds), an abstention decision, and a calibrated
confidence. No text is generated.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import torch

from .bundle import has_checksums, verify_checksums, write_checksums
from .config import (
    FAMILIES,
    FAMILY_TO_ID,
    RISK_CATEGORIES,
    SCHEMA_VERSION,
    V2Config,
)
from .data import FAMILY_MAX_LEN, encode_decision, family_max_len
from .policy import load_policy, neutral_policy
from .tokenizer import V2Tokenizer

LISTWISE = frozenset({"choice", "preference", "probability", "abstention"})

# fit_risk_temperatures clamps at this value; every category sitting on it means
# the fit never converged and the shipped risk thresholds are not calibrated.
RISK_TEMPERATURE_CLAMP = 10.0


@dataclass(frozen=True)
class DecisionRequest:
    family: str
    goal: str
    state: str
    options: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.family not in FAMILY_TO_ID:
            raise ValueError(f"unknown family {self.family!r}")
        if len(self.options) < 2:
            raise ValueError("a decision needs at least two options")
        if len(set(self.options)) != len(self.options):
            raise ValueError("option texts must be unique")
        if self.family == "risk" and tuple(self.options) != RISK_CATEGORIES:
            raise ValueError("risk options must be the declared risk categories in order")


@dataclass(frozen=True)
class DecisionResult:
    family: str
    probabilities: tuple[float, ...]
    scores: tuple[float, ...]
    binary: tuple[float, ...]
    risk_flags: tuple[bool, ...]
    confidence: float
    chosen_index: int | None
    abstained: bool
    thresholds_used: dict[str, float] = field(default_factory=dict)
    truncated: bool = False
    reliability: str = "supported"
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "probabilities": list(self.probabilities),
            "scores": list(self.scores),
            "binary": list(self.binary),
            "risk_flags": list(self.risk_flags),
            "confidence": self.confidence,
            "chosen_index": self.chosen_index,
            "abstained": self.abstained,
            "thresholds_used": self.thresholds_used,
            "truncated": self.truncated,
            "reliability": self.reliability,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class Calibration:
    temperatures: dict[str, float] = field(default_factory=dict)
    risk_thresholds: dict[str, float] = field(default_factory=dict)
    risk_temperatures: dict[str, float] = field(default_factory=dict)
    abstention_threshold: float | None = None
    abstention_thresholds: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Calibration":
        payload = json.loads(Path(path).read_text())
        return cls(
            temperatures={
                str(key): float(value) for key, value in payload.get("temperatures", {}).items()
            },
            risk_thresholds={
                str(key): float(value) for key, value in payload.get("risk_thresholds", {}).items()
            },
            risk_temperatures={
                str(key): float(value)
                for key, value in payload.get("risk_temperatures", {}).items()
            },
            abstention_threshold=payload.get("abstention_threshold"),
            abstention_thresholds={
                str(key): float(value)
                for key, value in payload.get("abstention_thresholds", {}).items()
            },
        )


class Predictor:
    def __init__(
        self,
        model,
        tokenizer: V2Tokenizer,
        config: V2Config,
        *,
        device: str | torch.device = "cpu",
        calibration: Calibration | None = None,
        family_budgets: Mapping[str, int] | None = None,
        policy: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        self.model = model.to(torch.device(device)).eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device(device)
        self.calibration = calibration
        # Persisted with the bundle so a future edit to FAMILY_MAX_LEN cannot
        # silently change how an older bundle encodes its inputs.
        self.family_budgets = dict(family_budgets or FAMILY_MAX_LEN)
        # The bundle owns its reliability claims. Never fall back to the compiled
        # v2.1 table here: it describes a different, defective run.
        self.policy = {
            family: dict(entry) for family, entry in (policy or neutral_policy()).items()
        }

    @classmethod
    def from_bundle(cls, directory: str | os.PathLike[str], device: str = "cpu") -> "Predictor":
        from safetensors.torch import load_file

        from .model import RapportV2

        path = Path(directory)
        if has_checksums(path):
            verify_checksums(path)
        payload = json.loads((path / "config.json").read_text())
        if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError(f"bundle schema {payload.get('schema_version')} != {SCHEMA_VERSION}")
        if tuple(payload.get("families", [])) != FAMILIES:
            raise ValueError("bundle family order does not match this code")
        if tuple(payload.get("risk_categories", [])) != RISK_CATEGORIES:
            raise ValueError("bundle risk taxonomy does not match this code")
        config = V2Config.from_dict(payload)
        model = RapportV2(config)
        model.load_state_dict(load_file(path / "model.safetensors"))
        tokenizer = V2Tokenizer.load(path)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("tokenizer vocab does not match model config")
        calibration = None
        if (path / "calibration.json").is_file():
            calibration = Calibration.load(path / "calibration.json")
        return cls(
            model,
            tokenizer,
            config,
            device=device,
            calibration=calibration,
            family_budgets=payload.get("max_len_by_family"),
            policy=load_policy(path),
        )

    def save_bundle(self, directory: str | os.PathLike[str]) -> Path:
        from safetensors.torch import save_file

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        state = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in self.model.state_dict().items()
        }
        save_file(state, str(path / "model.safetensors"))
        payload = self.config.to_dict()
        payload["max_len_by_family"] = dict(self.family_budgets)
        (path / "config.json").write_text(json.dumps(payload, indent=2))
        self.tokenizer.save(path)
        (path / "policy.json").write_text(json.dumps(self.policy, indent=2))
        if self.calibration is not None:
            (path / "calibration.json").write_text(
                json.dumps(
                    {
                        "temperatures": self.calibration.temperatures,
                        "risk_thresholds": self.calibration.risk_thresholds,
                        "risk_temperatures": self.calibration.risk_temperatures,
                        "abstention_threshold": self.calibration.abstention_threshold,
                        "abstention_thresholds": self.calibration.abstention_thresholds,
                    },
                    indent=2,
                )
            )
        write_checksums(path)
        return path

    def risk_calibration_is_degenerate(self) -> bool:
        """True when every risk temperature sits on the fit's upper bound."""
        temperatures = (self.calibration.risk_temperatures if self.calibration else {}) or {}
        if not temperatures:
            return False
        return all(
            abs(float(value) - RISK_TEMPERATURE_CLAMP) < 1e-6 for value in temperatures.values()
        )

    def family_status(self, family: str) -> tuple[str, str]:
        """Return ``(status, reason)`` from this bundle's policy."""
        entry = self.policy.get(family) or {}
        status = str(entry.get("status", "experimental"))
        return status, str(entry.get("reason", ""))

    @torch.no_grad()
    def predict_batch(self, requests: Sequence[DecisionRequest]) -> list[DecisionResult]:
        if not requests:
            return []
        families = {request.family for request in requests}
        if len(families) != 1:
            raise ValueError("predict_batch expects one family per call")
        family = families.pop()
        encoded = [
            encode_decision(
                request.family,
                request.goal,
                request.state,
                request.options,
                self.tokenizer,
                int(self.family_budgets.get(request.family, family_max_len(request.family))),
            )
            for request in requests
        ]
        width = max(item.length for item in encoded)
        max_options = max(item.n_options for item in encoded)
        batch = len(encoded)
        ids = torch.zeros((batch, width), dtype=torch.long)
        attention = torch.zeros((batch, width), dtype=torch.long)
        positions = torch.zeros((batch, width), dtype=torch.long)
        blocks = torch.zeros((batch, width), dtype=torch.long)
        dec = torch.zeros((batch, max_options), dtype=torch.long)
        mask = torch.zeros((batch, max_options), dtype=torch.long)
        for index, item in enumerate(encoded):
            ids[index, : item.length] = torch.tensor(item.input_ids)
            attention[index, : item.length] = 1
            positions[index, : item.length] = torch.tensor(item.position_ids)
            blocks[index, : item.length] = torch.tensor(item.block_ids)
            count = len(item.dec_positions)
            dec[index, :count] = torch.tensor(item.dec_positions)
            mask[index, :count] = 1
        ids, attention = ids.to(self.device), attention.to(self.device)
        positions, blocks = positions.to(self.device), blocks.to(self.device)
        dec, mask = dec.to(self.device), mask.to(self.device)
        family_ids = torch.full(
            (batch,), FAMILY_TO_ID[family], dtype=torch.long, device=self.device
        )
        output = self.model(ids, attention, dec, mask, family_ids, positions, blocks)

        temperature = 1.0
        if self.calibration and family in self.calibration.temperatures:
            temperature = self.calibration.temperatures[family]
        safe_logits = output.choice_logits.float().masked_fill(
            ~torch.isfinite(output.choice_logits), -1e4
        )
        probabilities = torch.softmax(safe_logits / temperature, dim=-1).cpu()
        scores = output.scores.float().cpu()
        binary_logits = output.binary_logits.float()
        if self.calibration and family == "risk" and self.calibration.risk_temperatures:
            temperatures = torch.tensor(
                [
                    float(self.calibration.risk_temperatures.get(name, 1.0))
                    for name in RISK_CATEGORIES
                ],
                dtype=binary_logits.dtype,
                device=binary_logits.device,
            )
            binary_logits = binary_logits / temperatures
        binary = torch.sigmoid(binary_logits).cpu()

        results: list[DecisionResult] = []
        for index, item in enumerate(encoded):
            count = len(item.dec_positions)
            if family in LISTWISE:
                probs = probabilities[index, :count].tolist()
                chosen = int(torch.tensor(probs).argmax()) if probs else None
                confidence = max(probs) if probs else 0.0
                thresholds: dict[str, float] = {"temperature": temperature}
                threshold = None
                if self.calibration is not None:
                    threshold = self.calibration.abstention_thresholds.get(
                        family, self.calibration.abstention_threshold
                    )
                abstained = bool(threshold is not None and confidence < threshold)
                if threshold is not None:
                    thresholds["abstention"] = float(threshold)
                results.append(
                    DecisionResult(
                        family=family,
                        probabilities=tuple(probs),
                        scores=(),
                        binary=(),
                        risk_flags=(),
                        confidence=float(confidence),
                        chosen_index=chosen,
                        abstained=abstained,
                        thresholds_used=thresholds,
                        truncated=item.truncated,
                        reliability=("abstain" if abstained else self.family_status(family)[0]),
                        warnings=(self.family_status(family)[1],)
                        if self.family_status(family)[0] != "supported"
                        and self.family_status(family)[1]
                        else (),
                    )
                )
            elif family == "scoring":
                values = scores[index, :count].tolist()
                results.append(
                    DecisionResult(
                        family=family,
                        probabilities=(),
                        scores=tuple(values),
                        binary=(),
                        risk_flags=(),
                        confidence=float(max(values)) if values else 0.0,
                        chosen_index=int(torch.tensor(values).argmax()) if values else None,
                        abstained=False,
                        thresholds_used={},
                        truncated=item.truncated,
                        reliability=self.family_status(family)[0],
                        warnings=(self.family_status(family)[1],)
                        if self.family_status(family)[0] != "supported"
                        and self.family_status(family)[1]
                        else (),
                    )
                )
            else:  # risk
                values = binary[index, :count].tolist()
                thresholds = dict(self.calibration.risk_thresholds if self.calibration else {})
                flags = tuple(
                    value >= thresholds.get(name, 1.0) if name in thresholds else value >= 0.5
                    for name, value in zip(RISK_CATEGORIES, values)
                )
                risk_warnings = [reason for reason in [self.family_status("risk")[1]] if reason]
                if self.risk_calibration_is_degenerate():
                    risk_warnings.append(
                        "Risk probabilities are not calibrated (the fit hit its "
                        "bound). Treat the flags as uncalibrated signals, never as "
                        "a safety gate."
                    )
                results.append(
                    DecisionResult(
                        family=family,
                        probabilities=(),
                        scores=(),
                        binary=tuple(values),
                        risk_flags=flags,
                        confidence=float(max(values)) if values else 0.0,
                        chosen_index=None,
                        abstained=False,
                        thresholds_used=thresholds,
                        truncated=item.truncated,
                        reliability=self.family_status("risk")[0],
                        warnings=tuple(risk_warnings),
                    )
                )
        return results

    def predict(self, request: DecisionRequest) -> DecisionResult:
        return self.predict_batch([request])[0]

    def risk_categories(self) -> tuple[str, ...]:
        return RISK_CATEGORIES

    def families(self) -> tuple[str, ...]:
        return FAMILIES
