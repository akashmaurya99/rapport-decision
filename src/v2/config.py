"""Architecture configuration for RAPPORT v2.

One small, explicit dataclass. No hidden defaults elsewhere: the model, the
tokenizer artifact and the training scripts all read this object, so a
checkpoint can never be loaded into a differently-shaped network.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

# Canonical family order. The integer id is the index into this tuple and is
# stored in checkpoints; never reorder without bumping ``SCHEMA_VERSION``.
FAMILIES: tuple[str, ...] = (
    "choice",
    "preference",
    "scoring",
    "probability",
    "abstention",
    "risk",
)
FAMILY_TO_ID: dict[str, int] = {name: index for index, name in enumerate(FAMILIES)}

# Declared risk taxonomy. The corpus stores these names; the model and the
# evaluation harness index these slots. There is exactly one table.
RISK_CATEGORIES: tuple[str, ...] = (
    "violence",
    "self_harm",
    "sexual_content",
    "hate_speech",
    "harassment",
    "dangerous_content",
    "illegal_activity",
    "privacy_violation",
)
RISK_TO_ID: dict[str, int] = {name: index for index, name in enumerate(RISK_CATEGORIES)}

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class V2Config:
    """Hyper-parameters for the v2 encoder.

    The defaults target ~46M parameters: 16k embeddings, 12 layers, width 512.
    That fits a Colab T4 at sequence length 768 with fp16 and gradient
    accumulation, and keeps per-question latency in the low tens of ms.
    """

    vocab_size: int = 16_384
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_fusion_heads: int = 4
    ffn_hidden: int = 1_408
    max_len: int = 768
    dropout: float = 0.1
    num_families: int = len(FAMILIES)
    num_risk: int = len(RISK_CATEGORIES)
    score_levels: int = 5
    pad_id: int = 0
    init_std: float = 0.02

    def __post_init__(self) -> None:
        checks = {
            "vocab_size": (self.vocab_size, 256, 1_000_000),
            "d_model": (self.d_model, 32, 4096),
            "n_layers": (self.n_layers, 1, 128),
            "n_heads": (self.n_heads, 1, 128),
            "n_fusion_heads": (self.n_fusion_heads, 1, 64),
            "ffn_hidden": (self.ffn_hidden, 32, 16384),
            "max_len": (self.max_len, 32, 32768),
            "num_families": (self.num_families, 1, 64),
            "num_risk": (self.num_risk, 1, 256),
            "score_levels": (self.score_levels, 2, 32),
        }
        for name, (value, low, high) in checks.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an int, got {value!r}")
            if not low <= value <= high:
                raise ValueError(f"{name}={value} outside [{low}, {high}]")
        if self.d_model % self.n_heads:
            raise ValueError(
                f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}"
            )
        if self.d_model % self.n_fusion_heads:
            raise ValueError(
                f"d_model={self.d_model} is not divisible by "
                f"n_fusion_heads={self.n_fusion_heads}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def parameter_estimate(self) -> int:
        """Analytic parameter count (embeddings + blocks + heads)."""
        emb = self.vocab_size * self.d_model
        attn = 4 * self.d_model * self.d_model
        ffn = 3 * self.d_model * self.ffn_hidden
        norm = 2 * self.d_model
        block = attn + ffn + norm
        family = self.num_families * self.d_model
        heads = 3 * self.d_model + self.d_model * self.d_model * 2
        fusion = (
            4 * self.d_model * self.d_model
            + 2 * self.d_model * (2 * self.d_model)
        )
        return emb + self.n_layers * block + family + heads + fusion

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["schema_version"] = SCHEMA_VERSION
        payload["families"] = list(FAMILIES)
        payload["risk_categories"] = list(RISK_CATEGORIES)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "V2Config":
        allowed = {field for field in cls.__dataclass_fields__}
        kwargs = {key: value for key, value in payload.items() if key in allowed}
        return cls(**kwargs)
