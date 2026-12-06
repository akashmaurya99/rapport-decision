"""Export a trained RAPPORT v2 checkpoint as a deployable bundle.

The bundle contains the weights, the architecture config, the tokenizer, the
calibration map, and a README. It is what `Predictor.from_bundle` loads.

Usage::

    python -m scripts.v2.export \
        --checkpoint runs/v2/sft/best.pt \
        --tokenizer artifacts/v2/tokenizer \
        --out bundle/rapport-v2 \
        --calibration runs/v2/report/calibration.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from src.v2.bundle import write_checksums  # noqa: E402
from src.v2.config import V2Config  # noqa: E402
from src.v2.model import RapportV2  # noqa: E402
from src.v2.predictor import Calibration, Predictor  # noqa: E402
from src.v2.tokenizer import V2Tokenizer  # noqa: E402

README = """# RAPPORT v2 bundle

Load with:

```python
from src.v2.predictor import Predictor, DecisionRequest

model = Predictor.from_bundle(".", device="cpu")
result = model.predict(DecisionRequest(
    family="choice",
    goal="Select the correct answer.",
    state="The capital of France is ___.",
    options=("Berlin", "Paris", "Madrid", "Rome"),
))
print(result.chosen_index, result.probabilities)
```

This is a bounded decision model: it returns structured decisions and
probabilities, never generated text.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default="")
    parser.add_argument(
        "--report",
        default="",
        help="evaluation report.json; derives policy.json from the held-out numbers",
    )
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = V2Config.from_dict(payload["config"])
    model = RapportV2(config)
    model.load_state_dict(payload["model"])
    tokenizer = V2Tokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise SystemExit(
            f"tokenizer vocab {tokenizer.vocab_size} != config vocab {config.vocab_size}"
        )
    calibration = Calibration.load(args.calibration) if args.calibration else None

    # The policy must be derived *before* save_bundle, because the bundle's
    # policy.json is written (and checksummed) there and Predictor reads it at
    # inference. Writing it afterwards made the checksums and inference disagree.
    policy = None
    if args.report:
        from src.v2.policy import derive_policy

        report = json.loads(open(args.report).read())
        policy = {
            family: {
                "status": item.status,
                "reason": item.reason,
                "test_metric": item.test_metric,
            }
            for family, item in derive_policy(report).items()
        }
        print(f"[export] policy derived from {args.report}")
    else:
        print(
            "[export] WARNING: no --report; shipping a neutral policy "
            "(no head is presented as validated)"
        )

    predictor = Predictor(
        model, tokenizer, config, device="cpu", calibration=calibration, policy=policy
    )
    path = predictor.save_bundle(args.out)
    (path / "README.md").write_text(README)
    write_checksums(path)
    print(f"[export] bundle -> {path} (SHA256SUMS written)")
    print(f"[export] params={model.parameter_count()}")


if __name__ == "__main__":
    main()
