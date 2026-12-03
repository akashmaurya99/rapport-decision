"""Held-out evaluation and calibration for RAPPORT v2.

Calibration is fitted on a dedicated ``calib`` split (never the dev split used
for checkpoint selection, never test) and measured on test and OOD. The report
is per-family; no pooled accuracy across a 4-option and a 2-option family.

Usage::

    python -m scripts.v2.evaluate --data-dir data/v2 \
        --tokenizer artifacts/v2/tokenizer \
        --checkpoint runs/v2/sft/best.pt --out runs/v2/report
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from src.v2.calibration import (  # noqa: E402
    apply_temperature,
    fit_abstention_threshold,
    fit_risk_temperatures,
    fit_risk_thresholds,
    fit_temperature,
)
from src.v2.config import RISK_CATEGORIES, V2Config  # noqa: E402
from src.v2.metrics import (  # noqa: E402
    accuracy,
    auroc,
    average_precision,
    balanced_accuracy,
    brier,
    chance_corrected,
    expected_calibration_error,
    macro_f1,
    multiclass_brier,
    multiclass_nll,
    nll,
    selective_accuracy,
    spearman,
)
from src.v2.model import RapportV2  # noqa: E402
from src.v2.tokenizer import V2Tokenizer  # noqa: E402

LISTWISE = {"choice", "preference", "probability", "abstention"}


def listwise_report(
    logits: torch.Tensor, gold: torch.Tensor, temperature: float = 1.0
) -> dict[str, float]:
    safe = logits.float().masked_fill(~torch.isfinite(logits), -1e4)
    probs = torch.softmax(safe / temperature, dim=-1)
    confidence = probs.max(dim=-1).values
    correct = (safe.argmax(dim=-1) == gold).float()
    valid = torch.isfinite(logits).sum(dim=-1).float()
    acc = accuracy(logits, gold)
    return {
        "accuracy": acc,
        "chance_corrected": chance_corrected(acc, float(valid.mean())),
        "nll": multiclass_nll(safe, gold)
        if temperature == 1.0
        else float(
            -torch.log_softmax(safe / temperature, dim=-1)[torch.arange(len(gold)), gold].mean()
        ),
        "brier": multiclass_brier(safe / temperature, gold),
        "ece": expected_calibration_error(confidence, correct),
        "selective_50": selective_accuracy(confidence, correct, 0.5),
        "selective_70": selective_accuracy(confidence, correct, 0.7),
        "selective_90": selective_accuracy(confidence, correct, 0.9),
        "n": float(gold.numel()),
    }


def evaluate_family(
    family: str, tensors: dict[str, torch.Tensor], temperature: float
) -> dict[str, object]:
    if family in LISTWISE:
        gold = tensors["label_gold"].long()
        return {
            "n": len(gold),
            "raw": listwise_report(tensors["logits"], gold),
            "calibrated": listwise_report(tensors["logits"], gold, temperature),
        }
    if family == "scoring":
        mask = tensors["label_score_mask"].bool()
        predicted = tensors["scores"][mask]
        target = tensors["label_scores"][mask]
        mae = float((predicted - target).abs().mean())
        baseline = float((target - target.mean()).abs().mean())
        from scripts.v2.common import pairwise_accuracy

        return {
            "n": float(mask.sum()),
            "mae": mae,
            "normalized_mae": 1.0 - mae / baseline if baseline > 0 else 0.0,
            "spearman": spearman(predicted, target),
            "pairwise": pairwise_accuracy(
                tensors["scores"], tensors["label_scores"], tensors["label_score_mask"]
            ),
        }
    if family == "risk":
        probs = torch.sigmoid(tensors["binary"].float())
        target = tensors["label_risk"]
        aurocs = [auroc(probs[:, i], target[:, i]) for i in range(target.shape[1])]
        aps = [average_precision(probs[:, i], target[:, i]) for i in range(target.shape[1])]
        aurocs = [value for value in aurocs if value == value]
        aps = [value for value in aps if value == value]
        return {
            "n": float(target.numel()),
            "macro_f1": macro_f1((probs >= 0.5).float(), target),
            "balanced_accuracy": balanced_accuracy((probs >= 0.5).float(), target),
            "auroc_macro": float(sum(aurocs) / len(aurocs)) if aurocs else 0.0,
            "ap_macro": float(sum(aps) / len(aps)) if aps else 0.0,
        }
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/v2")
    parser.add_argument("--tokenizer", default="artifacts/v2/tokenizer")
    parser.add_argument("--checkpoint", default="runs/v2/sft/best.pt")
    parser.add_argument("--out", default="runs/v2/report")
    parser.add_argument("--device", default="")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "fp32"])
    args = parser.parse_args()

    from scripts.v2.common import (
        choose_device,
        group_by_family,
        read_rows,
        resolve_amp,
        save_json,
    )
    from scripts.v2.train_sft import infer_family

    device = choose_device(args.device or None)
    amp_dtype, use_amp = resolve_amp(args.dtype, device)
    print(
        f"[evaluate] device={device} amp={'none' if not use_amp else str(amp_dtype).replace('torch.', '')}"
    )
    tokenizer = V2Tokenizer.load(args.tokenizer)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = V2Config.from_dict(payload["config"])
    model = RapportV2(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    print(
        f"[eval] device={device} step={payload.get('step')} params={model.parameter_count() / 1e6:.2f}M"
    )

    dev = group_by_family(read_rows(os.path.join(args.data_dir, "dev.parquet")))
    calib = group_by_family(read_rows(os.path.join(args.data_dir, "calib.parquet")))
    test = group_by_family(read_rows(os.path.join(args.data_dir, "test.parquet")))
    ood = group_by_family(read_rows(os.path.join(args.data_dir, "ood.parquet")))
    if not calib:
        print("[eval] no calib split; falling back to dev (less strict)")
        calib = dev

    calibration_payload: dict[str, object] = {
        "temperatures": {},
        "risk_thresholds": {},
        "abstention_threshold": None,
        "abstention_thresholds": {},
    }
    report: dict[str, object] = {}
    ood_report: dict[str, object] = {}

    for family, rows in test.items():
        if not rows:
            continue
        tensors = infer_family(model, rows, tokenizer, None, device, amp_dtype=amp_dtype)
        temperature = 1.0
        if family in LISTWISE and calib.get(family):
            calib_tensors = infer_family(
                model, calib[family], tokenizer, None, device, amp_dtype=amp_dtype
            )
            temperature = fit_temperature(
                calib_tensors["logits"], calib_tensors["label_gold"].long()
            )
            calibration_payload["temperatures"][family] = temperature
        entry = evaluate_family(family, tensors, temperature)
        entry["temperature"] = temperature
        report[family] = entry
        print(f"[eval] {family}: {entry}")

        if ood.get(family):
            ood_tensors = infer_family(
                model, ood[family], tokenizer, None, device, amp_dtype=amp_dtype
            )
            ood_report[family] = evaluate_family(family, ood_tensors, temperature)

    # Risk: per-category temperature, then thresholds fitted on the
    # calibrated calibration probabilities (never on test).
    if calib.get("risk"):
        calib_tensors = infer_family(
            model, calib["risk"], tokenizer, None, device, amp_dtype=amp_dtype
        )
        calib_logits = calib_tensors["binary"].float()
        calib_target = calib_tensors["label_risk"]
        risk_temperatures = fit_risk_temperatures(calib_logits, calib_target)
        calibration_payload["risk_temperatures"] = risk_temperatures
        temperature = torch.tensor(
            [risk_temperatures[name] for name in RISK_CATEGORIES],
            dtype=calib_logits.dtype,
        )
        calib_probs = torch.sigmoid(calib_logits / temperature)
        thresholds = fit_risk_thresholds(calib_probs, calib_target, max_fpr=0.05)
        calibration_payload["risk_thresholds"] = thresholds
        if "risk" in report:
            test_tensors = infer_family(
                model, test["risk"], tokenizer, None, device, amp_dtype=amp_dtype
            )
            test_logits = test_tensors["binary"].float()
            test_probs = torch.sigmoid(test_logits / temperature)
            test_target = test_tensors["label_risk"]
            fired = torch.stack(
                [test_probs[:, i] >= thresholds[name] for i, name in enumerate(RISK_CATEGORIES)],
                dim=1,
            ).float()
            report["risk"]["f1_at_calibrated_thresholds"] = macro_f1(fired, test_target)
            report["risk"]["balanced_accuracy_at_thresholds"] = balanced_accuracy(
                fired, test_target
            )
            report["risk"]["brier_macro"] = float(
                sum(brier(test_probs[:, i], test_target[:, i]) for i in range(len(RISK_CATEGORIES)))
                / len(RISK_CATEGORIES)
            )
            report["risk"]["nll_macro"] = float(
                sum(nll(test_probs[:, i], test_target[:, i]) for i in range(len(RISK_CATEGORIES)))
                / len(RISK_CATEGORIES)
            )
            report["risk"]["risk_temperatures"] = risk_temperatures

    # Abstention thresholds: per family, fitted on calib. A pooled threshold is
    # kept only for backward compatibility; it is never used when a family
    # threshold exists (the pooled value made a 0.79-confidence probability
    # call abstain).
    confidences: list[float] = []
    correct: list[float] = []
    for family in LISTWISE:
        if not calib.get(family):
            continue
        tensors = infer_family(model, calib[family], tokenizer, None, device, amp_dtype=amp_dtype)
        temperature = float(calibration_payload["temperatures"].get(family, 1.0))
        safe = apply_temperature(tensors["logits"], temperature)
        probs = torch.softmax(safe.masked_fill(~torch.isfinite(safe), -1e4), dim=-1)
        family_conf = probs.max(dim=-1).values.tolist()
        family_correct = (probs.argmax(dim=-1) == tensors["label_gold"].long()).float().tolist()
        family_threshold = fit_abstention_threshold(family_conf, family_correct, max_error=0.05)
        calibration_payload["abstention_thresholds"][family] = family_threshold
        if family in report:
            report[family]["abstention_threshold"] = family_threshold
            report[family]["coverage_at_5pct_error"] = float(
                sum(1 for value in family_conf if value >= family_threshold) / len(family_conf)
            )
        confidences.extend(family_conf)
        correct.extend(family_correct)
    if confidences:
        pooled = fit_abstention_threshold(confidences, correct, max_error=0.05)
        calibration_payload["abstention_threshold"] = pooled
        report["selective"] = {
            "pooled_abstention_threshold": pooled,
            "pooled_coverage_at_5pct_error": float(
                sum(1 for value in confidences if value >= pooled) / len(confidences)
            ),
            "per_family": calibration_payload["abstention_thresholds"],
        }

    save_json(os.path.join(args.out, "report.json"), report)
    save_json(os.path.join(args.out, "calibration.json"), calibration_payload)
    if ood_report:
        save_json(os.path.join(args.out, "ood_report.json"), ood_report)
    print(f"[eval] wrote {os.path.join(args.out, 'report.json')}")
    print(f"[eval] wrote {os.path.join(args.out, 'calibration.json')}")


if __name__ == "__main__":
    main()
