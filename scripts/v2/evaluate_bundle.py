"""Verify a shipped bundle on held-out data, using the bundle's own calibration.

``scripts/v2/evaluate.py`` fits calibration and evaluates from a training
checkpoint; it needs the calib split and rewrites the calibration file. This
script answers a different, production question: *the artifact a user loads,
with the calibration it ships, scoring the held-out split*.

It loads the bundle through ``Predictor.from_bundle`` (so checksums, config and
tokenizer are validated exactly as in deployment), applies the shipped
temperatures/thresholds, and writes a report in the same schema as
``evaluate.py`` so ``policy.derive_policy`` can consume it.

Usage::

    python -m scripts.v2.evaluate_bundle \
        --bundle runs/v3/bundle --data-dir data/v3 --out runs/v3/report_test
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from src.v2.config import RISK_CATEGORIES  # noqa: E402
from src.v2.metrics import balanced_accuracy, brier, macro_f1, nll  # noqa: E402
from src.v2.predictor import Predictor  # noqa: E402

LISTWISE = {"choice", "preference", "probability", "abstention"}

# The bundle ships this many rows at once per family; scoring/preference run
# several options per row, so they get a smaller batch.
BATCH_BY_FAMILY = {
    "probability": 32,
    "abstention": 32,
    "preference": 16,
    "choice": 16,
    "scoring": 8,
    "risk": 32,
}

# fit_risk_temperatures clamps to this maximum; hitting it means the risk head
# never passed the calibration fit and the shipped number is not trustworthy.
RISK_CLAMP = 10.0


def calibrated_risk(predictor: Predictor, tensors: dict[str, torch.Tensor]) -> dict[str, object]:
    """Risk metrics at the thresholds the bundle actually ships."""
    calibration = predictor.calibration
    logits = tensors["binary"].float()
    target = tensors["label_risk"]
    temperatures = (calibration.risk_temperatures if calibration else {}) or {}
    thresholds = (calibration.risk_thresholds if calibration else {}) or {}
    if not temperatures or not thresholds:
        return {"shipped_thresholds": False}
    degenerate = all(abs(float(value) - RISK_CLAMP) < 1e-6 for value in temperatures.values())
    temperature = torch.tensor(
        [float(temperatures.get(name, RISK_CLAMP)) for name in RISK_CATEGORIES],
        dtype=logits.dtype,
    )
    probs = torch.sigmoid(logits / temperature)
    threshold_tensor = torch.tensor(
        [float(thresholds.get(name, 0.5)) for name in RISK_CATEGORIES], dtype=logits.dtype
    )
    fired = (probs >= threshold_tensor).float()
    return {
        "shipped_thresholds": True,
        "f1_at_calibrated_thresholds": macro_f1(fired, target),
        "balanced_accuracy_at_thresholds": balanced_accuracy(fired, target),
        "brier_macro": float(
            sum(brier(probs[:, i], target[:, i]) for i in range(len(RISK_CATEGORIES)))
            / len(RISK_CATEGORIES)
        ),
        "nll_macro": float(
            sum(nll(probs[:, i], target[:, i]) for i in range(len(RISK_CATEGORIES)))
            / len(RISK_CATEGORIES)
        ),
        "risk_temperatures": dict(temperatures),
        "risk_thresholds": dict(thresholds),
        # All-10.0 means the fit hit its clamp; the shipped risk numbers are then
        # uncalibrated and must not be presented as tuned.
        "calibration_degenerate": degenerate,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, help="bundle directory to verify")
    parser.add_argument("--data-dir", default="data/v3")
    parser.add_argument("--split", default="test", choices=["test", "dev", "ood"])
    parser.add_argument("--out", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=0, help="first N rows per family (smoke)")
    parser.add_argument(
        "--families",
        default="",
        help="comma-separated subset, e.g. probability,abstention (default: all)",
    )
    args = parser.parse_args()

    from scripts.v2.common import choose_device, group_by_family, read_rows, save_json
    from scripts.v2.evaluate import evaluate_family
    from scripts.v2.train_sft import infer_family

    device = choose_device(args.device or None)
    print(f"[verify] bundle={args.bundle} device={device}", flush=True)
    started = time.time()
    predictor = Predictor.from_bundle(args.bundle, device=str(device))
    predictor.model.eval()
    print(
        f"[verify] loaded in {time.time() - started:.1f}s "
        f"params={predictor.model.parameter_count() / 1e6:.2f}M "
        f"calibration={'yes' if predictor.calibration else 'no'}",
        flush=True,
    )

    path = os.path.join(args.data_dir, f"{args.split}.parquet")
    rows_by_family = group_by_family(read_rows(path))
    if args.limit:
        rows_by_family = {family: rows[: args.limit] for family, rows in rows_by_family.items()}

    calibration = predictor.calibration
    temperatures = (calibration.temperatures if calibration else {}) or {}
    abstention_thresholds = (calibration.abstention_thresholds if calibration else {}) or {}

    report: dict[str, object] = {}
    confidences: list[float] = []
    correct: list[float] = []

    for family, rows in sorted(rows_by_family.items()):
        if not rows:
            continue
        family_started = time.time()
        tensors = infer_family(
            predictor.model,
            rows,
            predictor.tokenizer,
            None,
            predictor.device,
            batch_size=BATCH_BY_FAMILY.get(family, 16),
            amp_dtype=None,
        )
        temperature = float(temperatures.get(family, 1.0))
        entry = evaluate_family(family, tensors, temperature)
        entry["temperature"] = temperature
        # risk's ``n`` is the number of category labels (rows x 8); keep a clear
        # row count alongside it.
        entry["n_rows"] = len(rows)
        elapsed = time.time() - family_started
        print(
            f"[verify] {family}: n={entry.get('n')} in {elapsed:.0f}s "
            f"({len(rows) / max(elapsed, 1e-9):.2f} rows/s)",
            flush=True,
        )

        if family in LISTWISE:
            safe = (
                tensors["logits"]
                .float()
                .masked_fill(~torch.isfinite(tensors["logits"].float()), -1e4)
            )
            probs = torch.softmax(safe / temperature, dim=-1)
            confidences.extend(probs.max(dim=-1).values.tolist())
            correct.extend((probs.argmax(dim=-1) == tensors["label_gold"].long()).float().tolist())
            threshold = abstention_thresholds.get(family)
            if threshold is not None:
                entry["abstention_threshold"] = float(threshold)
                # Deliberately not named coverage_at_5pct_error: evaluate.py
                # computes that on the calibration split, this is the evaluated
                # split, and the two must not be compared as the same number.
                entry["coverage_on_evaluated_split"] = float(
                    sum(1 for value in probs.max(dim=-1).values if value >= threshold) / len(probs)
                )

        if family == "risk":
            entry.update(calibrated_risk(predictor, tensors))
            if entry.get("calibration_degenerate"):
                print(
                    "[verify] WARNING: risk temperatures hit the clamp "
                    f"({RISK_CLAMP}); the risk head is uncalibrated",
                    flush=True,
                )

        report[family] = entry
        print(f"[verify] {family}: {entry}", flush=True)

    if confidences:
        report["selective"] = {
            "evaluated_split": args.split,
            "mean_confidence": float(sum(confidences) / len(confidences)),
            "accuracy": float(sum(correct) / len(correct)),
            "per_family": dict(abstention_thresholds),
        }

    out = args.out or os.path.join("runs", "v3", f"report_{args.split}")
    save_json(os.path.join(out, "report.json"), report)
    print(f"[verify] wrote {os.path.join(out, 'report.json')}")
    print(f"[verify] total {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
