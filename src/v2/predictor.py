"""Inference API and deployable bundle for RAPPORT v2.

A request is a `(family, goal, state, options)` quadruple. The predictor runs
one bidirectional pass, reads the decision slot after each option, and returns
listwise probabilities, per-option scores, per-slot binary decisions and a
calibrated confidence. No text is generated.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

from .config import FAMILIES, FAMILY_TO_ID, RISK_CATEGORIES, V2Config
from .data import encode_decision
from .tokenizer import V2Tokenizer

LISTWISE = frozenset({"choice", "preference", "probability", "abstention"})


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


@dataclass(frozen=True)
class DecisionResult:
    family: str
    probabilities: tuple[float, ...]
    scores: tuple[float, ...]
    binary: tuple[float, ...]
    confidence: float
    chosen_index: int | None
    truncated: bool

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "probabilities": list(self.probabilities),
            "scores": list(self.scores),
            "binary": list(self.binary),
            "confidence": self.confidence,
            "chosen_index": self.chosen_index,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class Calibration:
    temperatures: dict[str, float]
    risk_thresholds: dict[str, float]
    abstention_threshold: float | None = None

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "Calibration":
        payload = json.loads(Path(path).read_text())
        return cls(
            temperatures={
                str(key): float(value)
                for key, value in payload.get("temperatures", {}).items()
            },
            risk_thresholds={
                str(key): float(value)
                for key, value in payload.get("risk_thresholds", {}).items()
            },
            abstention_threshold=payload.get("abstention_threshold"),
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
    ) -> None:
        self.model = model.to(torch.device(device)).eval()
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device(device)
        self.calibration = calibration

    @classmethod
    def from_bundle(cls, directory: str | os.PathLike[str], device: str = "cpu") -> "Predictor":
        from safetensors.torch import load_file

        from .model import RapportV2

        path = Path(directory)
        config = V2Config.from_dict(json.loads((path / "config.json").read_text()))
        model = RapportV2(config)
        model.load_state_dict(load_file(path / "model.safetensors"))
        tokenizer = V2Tokenizer.load(path)
        calibration = None
        if (path / "calibration.json").is_file():
            calibration = Calibration.load(path / "calibration.json")
        return cls(model, tokenizer, config, device=device, calibration=calibration)

    def save_bundle(self, directory: str | os.PathLike[str]) -> Path:
        from safetensors.torch import save_file

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        save_file(self.model.state_dict(), str(path / "model.safetensors"))
        (path / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2))
        self.tokenizer.save(path)
        if self.calibration is not None:
            (path / "calibration.json").write_text(
                json.dumps(
                    {
                        "temperatures": self.calibration.temperatures,
                        "risk_thresholds": self.calibration.risk_thresholds,
                        "abstention_threshold": self.calibration.abstention_threshold,
                    },
                    indent=2,
                )
            )
        return path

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
                self.config.max_len,
            )
            for request in requests
        ]
        width = max(item.length for item in encoded)
        max_options = max(item.n_options for item in encoded)
        ids = torch.zeros((len(encoded), width), dtype=torch.long)
        attention = torch.zeros((len(encoded), width), dtype=torch.long)
        dec = torch.zeros((len(encoded), max_options), dtype=torch.long)
        mask = torch.zeros((len(encoded), max_options), dtype=torch.long)
        for index, item in enumerate(encoded):
            ids[index, : item.length] = torch.tensor(item.input_ids)
            attention[index, : item.length] = 1
            count = len(item.dec_positions)
            dec[index, :count] = torch.tensor(item.dec_positions)
            mask[index, :count] = 1
        ids, attention = ids.to(self.device), attention.to(self.device)
        dec, mask = dec.to(self.device), mask.to(self.device)
        family_ids = torch.full(
            (len(encoded),), FAMILY_TO_ID[family], dtype=torch.long, device=self.device
        )
        output = self.model(ids, attention, dec, mask, family_ids)
        logits = output.choice_logits.float()
        temperature = 1.0
        if self.calibration and family in self.calibration.temperatures:
            temperature = self.calibration.temperatures[family]
        probabilities = torch.softmax(logits / temperature, dim=-1).cpu()
        scores = output.scores.float().cpu()
        binary = torch.sigmoid(output.binary_logits.float()).cpu()
        confidence = output.confidence.float().cpu()

        results: list[DecisionResult] = []
        for index, (request, item) in enumerate(zip(requests, encoded)):
            count = len(item.dec_positions)
            probs = probabilities[index, :count].tolist()
            chosen = int(torch.tensor(probs).argmax()) if family in LISTWISE else None
            results.append(
                DecisionResult(
                    family=family,
                    probabilities=tuple(probs),
                    scores=tuple(scores[index, :count].tolist()),
                    binary=tuple(binary[index, :count].tolist()),
                    confidence=float(confidence[index]),
                    chosen_index=chosen,
                    truncated=item.truncated,
                )
            )
        return results

    def predict(self, request: DecisionRequest) -> DecisionResult:
        return self.predict_batch([request])[0]

    def risk_categories(self) -> tuple[str, ...]:
        return RISK_CATEGORIES

    def families(self) -> tuple[str, ...]:
        return FAMILIES
