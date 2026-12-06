"""Verify and smoke-test a deployed RAPPORT v2 bundle.

Usage::

    python -m scripts.v2.verify_bundle --bundle runs/v2/bundle_v21
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.bundle import verify_checksums  # noqa: E402
from src.v2.predictor import DecisionRequest, Predictor  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    checksums = verify_checksums(args.bundle)
    print(f"[verify] {len(checksums)} files, checksums OK")

    predictor = Predictor.from_bundle(args.bundle, device=args.device)
    supported = [
        family
        for family, entry in predictor.policy.items()
        if entry.get("status") == "supported"
    ]
    print(f"[verify] schema OK; supported={supported}")
    print(json.dumps(predictor.policy, indent=2))

    result = predictor.predict(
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
    print("[verify] smoke prediction:")
    print(json.dumps(result.as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
