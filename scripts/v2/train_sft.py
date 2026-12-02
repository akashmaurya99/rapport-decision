"""Multi-task supervised fine-tuning for RAPPORT v2.

This is the stage that turns the self-pretrained encoder into a decision model.
It adds dev-based checkpoint selection, early stopping, family-balanced
sampling, gradient accumulation and resumable checkpoints — all of which v1
lacked.

Usage::

    python -m scripts.v2.train_sft --data-dir data/v2 \
        --tokenizer artifacts/v2/tokenizer --init runs/v2/pretrain.pt \
        --out runs/v2/sft --epochs 3 --batch 16 --accum 4
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402

from src.v2.config import V2Config  # noqa: E402
from src.v2.data import FamilyBatcher, collate  # noqa: E402
from src.v2.losses import total_loss  # noqa: E402
from src.v2.model import RapportV2  # noqa: E402
from src.v2.tokenizer import V2Tokenizer  # noqa: E402


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1.0 + math.cos(math.pi * min(1.0, progress)))


def autocast(device: torch.device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    )


@torch.no_grad()
def infer_family(
    model: RapportV2,
    rows: list[dict[str, Any]],
    tokenizer: V2Tokenizer,
    max_len: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    model.eval()
    collected: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(rows), batch_size):
        batch = collate(rows[start : start + batch_size], tokenizer, max_len)
        batch = {
            key: (
                value.to(device)
                if torch.is_tensor(value)
                else {
                    inner: inner_value.to(device)
                    for inner, inner_value in value.items()
                }
                if isinstance(value, dict)
                else value
            )
            for key, value in batch.items()
        }
        with autocast(device):
            output = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["dec_positions"],
                batch["option_mask"],
                batch["family_ids"],
            )
        pieces = {
            "logits": output.choice_logits.float().cpu(),
            "scores": output.scores.float().cpu(),
            "binary": output.binary_logits.float().cpu(),
            "confidence": output.confidence.float().cpu(),
        }
        for key, value in batch["labels"].items():
            pieces[f"label_{key}"] = value.float().cpu() if torch.is_tensor(value) else value
        for key, value in pieces.items():
            collected.setdefault(key, []).append(value)
    return {
        key: torch.cat(values, dim=0) if values and torch.is_tensor(values[0]) else values
        for key, values in collected.items()
    }


def evaluate(
    model: RapportV2,
    rows_by_family: dict[str, list[dict[str, Any]]],
    tokenizer: V2Tokenizer,
    max_len: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], float]:
    from scripts.v2.common import family_metrics, macro_score

    metrics: dict[str, dict[str, float]] = {}
    for family, rows in rows_by_family.items():
        if not rows:
            continue
        tensors = infer_family(model, rows, tokenizer, max_len, device)
        if family in {"choice", "preference", "probability", "abstention"}:
            labels = {"gold": tensors["label_gold"].long()}
        elif family == "scoring":
            labels = {
                "scores": tensors["label_scores"],
                "score_mask": tensors["label_score_mask"],
            }
        elif family == "risk":
            labels = {"risk": tensors["label_risk"]}
        else:
            labels = {}
        metrics[family] = family_metrics(
            family,
            tensors["logits"],
            tensors["scores"],
            tensors["binary"],
            tensors["confidence"],
            labels,
        )
    return metrics, macro_score(metrics)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/v2")
    parser.add_argument("--tokenizer", default="artifacts/v2/tokenizer")
    parser.add_argument("--init", default="")
    parser.add_argument("--out", default="runs/v2/sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--max-len", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="")
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    from scripts.v2.common import (
        choose_device,
        group_by_family,
        macro_score,
        read_rows,
        risk_pos_weight,
        save_json,
    )

    torch.manual_seed(args.seed)
    device = choose_device(args.device or None)
    tokenizer = V2Tokenizer.load(args.tokenizer)
    train_rows = read_rows(os.path.join(args.data_dir, "train.parquet"))
    dev_rows = read_rows(os.path.join(args.data_dir, "dev.parquet"))
    if not train_rows or not dev_rows:
        raise SystemExit("train/dev parquet missing; build the corpus first")
    train_by_family = group_by_family(train_rows)
    dev_by_family = group_by_family(dev_rows)
    print(
        f"[sft] device={device} train={len(train_rows)} dev={len(dev_rows)} "
        f"families={sorted(train_by_family)}"
    )

    config = V2Config(vocab_size=tokenizer.vocab_size)
    if args.max_len:
        config = V2Config(
            vocab_size=tokenizer.vocab_size, max_len=args.max_len
        )
    model = RapportV2(config).to(device)
    if args.init and os.path.isfile(args.init):
        payload = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(payload["model"], strict=False)
        print(
            f"[sft] init from {args.init} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    print(f"[sft] params={model.parameter_count() / 1e6:.2f}M")

    head_names = {"choice_head", "score_head", "binary_head", "confidence_head",
                  "family_scale", "family_bias", "dec_mlp", "dec_norm"}
    head_params, trunk_params = [], []
    for name, parameter in model.named_parameters():
        (head_params if any(name.startswith(prefix) for prefix in head_names) else trunk_params).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    pos_weight = risk_pos_weight(train_by_family.get("risk", [])).to(device)

    batcher = FamilyBatcher(train_by_family, args.batch, seed=args.seed)
    steps_per_epoch = batcher.steps_per_epoch()
    total_steps = max(1, steps_per_epoch * args.epochs)

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best.pt")
    last_path = os.path.join(out_dir, "last.pt")
    global_step = 0
    best_score = -1.0
    bad_evals = 0

    if args.resume == "auto":
        resume_path = last_path if os.path.isfile(last_path) else ""
    else:
        resume_path = args.resume
    if resume_path and os.path.isfile(resume_path):
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        global_step = int(payload.get("step", 0))
        best_score = float(payload.get("best_score", -1.0))
        print(f"[sft] resumed at step {global_step} (best {best_score:.4f})")

    model.train()
    running = 0.0
    seen = 0
    for epoch in range(args.epochs):
        for item in batcher.epoch():
            family = item["family"]
            batch = collate(item["rows"], tokenizer, config.max_len)
            batch = {
                key: (
                    value.to(device)
                    if torch.is_tensor(value)
                    else {
                        inner: inner_value.to(device)
                        for inner, inner_value in value.items()
                    }
                    if isinstance(value, dict)
                    else value
                )
                for key, value in batch.items()
            }
            lr_scale = cosine_lr(global_step, total_steps, 1.0, args.warmup)
            for index, group in enumerate(optimizer.param_groups):
                base = args.lr if index == 0 else args.head_lr
                group["lr"] = base * lr_scale
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                output = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["dec_positions"],
                    batch["option_mask"],
                    batch["family_ids"],
                )
                loss, _ = total_loss(
                    family, output, batch["labels"], pos_weight=pos_weight
                )
                loss = loss / args.accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.detach()) * args.accum
            seen += 1
            if seen % args.accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                global_step += 1
                if global_step % 50 == 0:
                    print(
                        f"[sft] step {global_step}/{total_steps} "
                        f"({family}) loss {running / max(1, seen):.4f}",
                        flush=True,
                    )
                    running = 0.0
                    seen = 0
                if global_step % args.eval_every == 0:
                    metrics, score = evaluate(
                        model, dev_by_family, tokenizer, config.max_len, device
                    )
                    print(f"[sft] dev @ {global_step}: score={score:.4f} {metrics}", flush=True)
                    payload = {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config.to_dict(),
                        "tokenizer": args.tokenizer,
                        "step": global_step,
                        "best_score": max(best_score, score),
                        "metrics": metrics,
                    }
                    torch.save(payload, last_path)
                    save_json(os.path.join(out_dir, "dev_metrics.json"), metrics)
                    if score > best_score:
                        best_score = score
                        bad_evals = 0
                        payload["best_score"] = best_score
                        torch.save(payload, best_path)
                        print(f"[sft] new best -> {best_path}", flush=True)
                    else:
                        bad_evals += 1
                        if bad_evals >= args.patience:
                            print(f"[sft] early stop at step {global_step}", flush=True)
                            break
                    model.train()
        if bad_evals >= args.patience:
            break

    if not os.path.isfile(best_path):
        torch.save(
            {
                "model": model.state_dict(),
                "config": config.to_dict(),
                "tokenizer": args.tokenizer,
                "step": global_step,
                "best_score": best_score,
            },
            best_path,
        )
    save_json(
        os.path.join(out_dir, "train_summary.json"),
        {
            "steps": global_step,
            "best_score": best_score,
            "params": model.parameter_count(),
            "config": config.to_dict(),
        },
    )
    print(f"[sft] done: best={best_path} score={best_score:.4f}")


if __name__ == "__main__":
    main()
