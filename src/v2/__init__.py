"""RAPPORT v2: a from-scratch, Laya-class non-autoregressive decision model.

The public entry points live in the submodules:

* :mod:`src.v2.config`      — architecture hyper-parameters
* :mod:`src.v2.tokenizer`   — byte-level BPE tokenizer trained from scratch
* :mod:`src.v2.data`        — row contract, budgeted encoder, collator
* :mod:`src.v2.model`       — bidirectional encoder + decision-slot readout
* :mod:`src.v2.losses`      — listwise / score / multi-label objectives
* :mod:`src.v2.metrics`     — per-family, chance-corrected, calibration metrics
* :mod:`src.v2.calibration` — temperature, risk thresholds, abstention curve
"""

from .config import FAMILIES, FAMILY_TO_ID, RISK_CATEGORIES, V2Config

__all__ = ["FAMILIES", "FAMILY_TO_ID", "RISK_CATEGORIES", "V2Config"]
