"""Held-out evaluation and calibration for RAPPORT v2.

Calibration is fitted on dev and measured on test. The report is per-family:
no pooled accuracy across a 4-option and a 2-option family.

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
    fit_risk_thresholds,
    fit_temperature,
)
from src.v2.config import RISK_CATEGORIES, V2Config  # noqa: E402
from src.v2.metrics import (  # noqa: E402
    accuracy,
    auroc,
    average_precision,
    brier,
    expected_calibration_error,
    macro_f1,
    nll,
    selective_accuracy,
    spearman,
)
from src.v2.model import RapportV2  # noqa: E402
from src.v2.tokenizer import V2Tokenizer  # noqa: E402

LISTWISE = {"choice", "preference", "probability", "abstention"}


def listwise_report(logits: torch.Tensor, gold: torch.Tensor) -> dict[str, float]:
    probs = torch.softmax(logits.float(), dim=-1)
    confidence = probs.max(dim=-1).values
    correct = (logits.argmax(dim=-1) == gold).float()
    return {
        "accuracy": accuracy(logits, gold),
        "ece": expected_calibration_error(confidence, correct),
        "brier": brier(confidence, correct),
        "nll": nll(confidence, correct),
        "selective_50": selective_accuracy(confidence, correct, 0.5),
        "selective_70": selective_accuracy(confidence, correct, 0.7),
        "selective_90": selective_accuracy(confidence, correct, 0.9),
        "n": float(gold.numel()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/v2")
    parser.add_argument("--tokenizer", default="artifacts/v2/tokenizer")
    parser.add_argument("--checkpoint", default="runs/v2/sft/best.pt")
    parser.add_argument("--out", default="runs/v2/report")
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    from scripts.v2.common import (
        choose_device,
        group_by_family,
        read_rows,
        save_json,
    )
    from scripts.v2.train_sft import infer_family

    device = choose_device(args.device or None)
    tokenizer = V2Tokenizer.load(args.tokenizer)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = V2Config.from_dict(payload["config"])
    model = RapportV2(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    print(f"[eval] device={device} step={payload.get('step')} params={model.parameter_count()/1e6:.2f}M")

    dev = group_by_family(read_rows(os.path.join(args.data_dir, "dev.parquet")))
    test = group_by_family(read_rows(os.path.join(args.data_dir, "test.parquet")))
    report: dict[str, object] = {}
    calibration_payload: dict[str, object] = {
        "temperatures": {},
        "risk_thresholds": {},
        "abstention_threshold": None,
    }

    for family, rows in test.items():
        if not rows:
            continue
        test_tensors = infer_family(model, rows, tokenizer, config.max_len, device)
        entry: dict[str, object] = {"n": len(rows)}

        if family in LISTWISE:
            logits = test_tensors["logits"]
            gold = test_tensors["label_gold"].long()
            entry["raw"] = listwise_report(logits, gold)
            dev_rows = dev.get(family, [])
            if dev_rows:
                dev_tensors = infer_family(model, dev_rows, tokenizer, config.max_len, device)
                temperature = fit_temperature(
                    dev_tensors["logits"], dev_tensors["label_gold"].long()
                )
                entry["temperature"] = temperature
                calibration_payload["temperatures"][family] = temperature
                entry["calibrated"] = listwise_report(
                    apply_temperature(logits, temperature), gold
                )
        elif family == "scoring":
            mask = test_tensors["label_score_mask"].bool()
            predicted = test_tensors["scores"][mask]
            target = test_tensors["label_scores"][mask]
            entry["mae"] = float((predicted - target).abs().mean())
            entry["spearman"] = spearman(predicted, target)
            entry["n"] = float(mask.sum())
        elif family == "risk":
            probs = torch.sigmoid(test_tensors["binary"].float())
            target = test_tensors["label_risk"]
            entry["auroc_macro"] = float(
                sum(auroc(probs[:, i], target[:, i]) for i in range(len(RISK_CATEGORIES)))
                / len(RISK_CATEGORIES)
            )
            entry["ap_macro"] = float(
                sum(
                    average_precision(probs[:, i], target[:, i])
                    for i in range(len(RISK_CATEGORIES))
                )
                / len(RISK_CATEGORIES)
            )
            entry["f1_at_0.5"] = macro_f1((probs >= 0.5).float(), target)
            dev_rows = dev.get("risk", [])
            if dev_rows:
                dev_tensors = infer_family(model, dev_rows, tokenizer, config.max_len, device)
                dev_probs = torch.sigmoid(dev_tensors["binary"].float())
                thresholds = fit_risk_thresholds(
                    dev_probs, dev_tensors["label_risk"], max_fpr=0.05
                )
                entry["thresholds"] = thresholds
                calibration_payload["risk_thresholds"] = thresholds
                fired = torch.stack(
                    [
                        probs[:, i] >= thresholds[name]
                        for i, name in enumerate(RISK_CATEGORIES)
                    ],
                    dim=1,
                ).float()
                entry["f1_at_dev_thresholds"] = macro_f1(fired, target)
                per_category = {}
                for index, name in enumerate(RISK_CATEGORIES):
                    per_category[name] = {
                        "auroc": auroc(probs[:, index], target[:, index]),
                        "ap": average_precision(probs[:, index], target[:, index]),
                    }
                entry["per_category"] = per_category
        report[family] = entry
        print(f"[eval] {family}: {entry}")

    save_json(os.path.join(args.out, "report.json"), report)
    save_json(os.path.join(args.out, "calibration.json"), calibration_payload)
    print(f"[eval] wrote {os.path.join(args.out, 'report.json')}")
    print(f"[eval] wrote {os.path.join(args.out, 'calibration.json')}")


if __name__ == "__main__":
    main()
