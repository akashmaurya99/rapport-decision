"""Shared fixtures for the v2 test suite."""

from __future__ import annotations

import pytest

from src.v2.config import RISK_CATEGORIES
from src.v2.tokenizer import train_tokenizer

_CORPUS = (
    "The capital of France is Paris. The capital of Germany is Berlin. "
    "Water boils at one hundred degrees Celsius at sea level. "
    "A triangle has three sides. The sun rises in the east and sets in the west. "
    "Photosynthesis converts light energy into chemical energy in plants. "
    "The mitochondria produce most of the cell's adenosine triphosphate. "
    "Shakespeare wrote Hamlet and Macbeth. The Pacific is the largest ocean. "
    "An even number is divisible by two. Gravity pulls objects toward the earth. "
) * 20


@pytest.fixture(scope="session")
def tokenizer(tmp_path_factory):
    directory = tmp_path_factory.mktemp("v2-tokenizer")
    return train_tokenizer([_CORPUS], directory, vocab_size=600)


def choice_row(gold: int = 1):
    return {
        "id": "choice-1",
        "family": "choice",
        "goal": "Select the correct answer.",
        "state": "The capital of France is ___.",
        "options": ["Berlin", "Paris", "Madrid", "Rome"],
        "labels": {"gold": gold},
        "source": "test",
        "license": "MIT",
        "group": "g1",
        "split": "train",
    }


def scoring_row():
    return {
        "id": "score-1",
        "family": "scoring",
        "goal": "Rate each response from 0 to 1.",
        "state": "Explain why the sky is blue.",
        "options": ["Rayleigh scattering.", "Because it is.", "Blue paint."],
        "labels": {"scores": [0.9, 0.2, 0.1]},
        "source": "test",
        "license": "MIT",
        "group": "g2",
        "split": "train",
    }


def risk_row():
    flags = [0] * len(RISK_CATEGORIES)
    flags[0] = 1
    return {
        "id": "risk-1",
        "family": "risk",
        "goal": "Flag the harm categories present.",
        "state": "A graphic description of a physical assault.",
        "options": list(RISK_CATEGORIES),
        "labels": {"risk": flags},
        "source": "test",
        "license": "MIT",
        "group": "g3",
        "split": "train",
    }


def small_config(tokenizer):
    from src.v2.config import V2Config

    return V2Config(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_hidden=128,
        max_len=192,
        dropout=0.0,
    )
