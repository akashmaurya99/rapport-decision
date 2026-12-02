"""Command-line inference for a deployed RAPPORT v2 bundle.

Examples::

    python -m scripts.v2.predict --bundle runs/v2/bundle \
      --family probability --goal "Is the claim true?" \
      --state "Water boils at 100C at sea level." \
      --option "the claim is supported" --option "the claim is contradicted"

    echo '{"family":"risk","goal":"...","state":"...","options":[...]}' \
      | python -m scripts.v2.predict --bundle runs/v2/bundle --json -

Output is JSON with probabilities, scores, risk flags, confidence, abstention
and an explicit ``reliability`` field. Weak heads are never presented as
production-ready.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.config import RISK_CATEGORIES  # noqa: E402
from src.v2.policy import as_dict as policy_dict  # noqa: E402
from src.v2.predictor import DecisionRequest, Predictor  # noqa: E402


def _requests_from_payload(payload) -> list[DecisionRequest]:
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        raise ValueError("JSON payload must be an object or a list of objects")
    requests: list[DecisionRequest] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"request {index} is not an object")
        family = item.get("family")
        options = item.get("options")
        if family == "risk" and options is None:
            options = list(RISK_CATEGORIES)
        requests.append(
            DecisionRequest(
                family=family,
                goal=item.get("goal", ""),
                state=item.get("state", ""),
                options=tuple(options or ()),
            )
        )
    return requests


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a RAPPORT v2 decision bundle")
    parser.add_argument("--bundle", required=False, help="bundle directory")
    parser.add_argument("--json", default="", help="JSON request file, or '-' for stdin")
    parser.add_argument("--family", default="")
    parser.add_argument("--goal", default="")
    parser.add_argument("--state", default="")
    parser.add_argument("--option", action="append", default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--policy", action="store_true", help="print the reliability policy")
    args = parser.parse_args()

    if args.policy:
        print(json.dumps(policy_dict(), indent=2))
        return 0
    if not args.bundle:
        parser.error("--bundle is required unless --policy is used")

    predictor = Predictor.from_bundle(args.bundle, device=args.device)

    if args.json:
        text = sys.stdin.read() if args.json == "-" else open(args.json).read()
        requests = _requests_from_payload(json.loads(text))
    else:
        if not args.family:
            parser.error("--family is required for a single request")
        options = args.option or (list(RISK_CATEGORIES) if args.family == "risk" else [])
        requests = [
            DecisionRequest(
                family=args.family,
                goal=args.goal,
                state=args.state,
                options=tuple(options),
            )
        ]

    results: list[dict | None] = [None] * len(requests)
    grouped: dict[str, list[tuple[int, DecisionRequest]]] = defaultdict(list)
    for index, request in enumerate(requests):
        grouped[request.family].append((index, request))
    for family, items in grouped.items():
        outputs = predictor.predict_batch([request for _, request in items])
        for (index, _), output in zip(items, outputs):
            results[index] = output.as_dict()

    payload = results[0] if len(results) == 1 else results
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
