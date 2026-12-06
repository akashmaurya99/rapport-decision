"""Multi-task supervised fine-tuning for RAPPORT v2.

Adds dev-based checkpoint selection, early stopping, family-balanced sampling,
correct gradient accumulation, atomic resumable checkpoints and per-family
logging. These are the v1 failure modes the audit called out.

Usage::

    python -m scripts.v2.train_sft --data-dir data/v2 \
        --tokenizer artifacts/v2/tokenizer --init runs/v2/pretrain.pt \
        --out runs/v2/sft --epochs 3 --batch 16 --accum 4
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.v2.config import V2Config  # noqa: E402
from src.v2.data import (  # noqa: E402
    DEFAULT_MAX_LEN,
    FAMILY_MAX_LEN,
    FamilyBatcher,
    collate,
)
from src.v2.losses import total_loss  # noqa: E402
from src.v2.model import RapportV2  # noqa: E402
from src.v2.tokenizer import V2Tokenizer  # noqa: E402


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1.0 + math.cos(math.pi * min(1.0, progress)))


def autocast(device: torch.device, dtype: torch.dtype | None = None):
    """Autocast context; ``dtype`` comes from the resolved AMP setting."""
    return torch.autocast(
        device_type=device.type,
        dtype=dtype or torch.float16,
        enabled=device.type == "cuda",
    )


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = {
                inner: inner_value.to(device) if torch.is_tensor(inner_value) else inner_value
                for inner, inner_value in value.items()
            }
        else:
            moved[key] = value
    return moved


def _stream_fingerprint(
    args: argparse.Namespace,
    steps_per_epoch: int,
    train_by_family: dict[str, list[dict[str, Any]]],
    config: V2Config,
    world: int = 1,
) -> str:
    """Identify the exact batch stream a checkpoint was trained on.

    Resume replays the stream by micro-batch index. If ``--batch``, ``--accum``,
    ``--epochs``, the family weights, the seed or the row counts change, the
    replay is a different stream while ``step`` stays put: that silently trains
    on the wrong subset with a shifted LR schedule. The fingerprint makes that
    an error instead of a surprise.
    """
    import hashlib
    import json

    payload = {
        "batch": args.batch,
        "accum": args.accum,
        "epochs": args.epochs,
        "seed": args.seed,
        "weights": args.family_weights,
        "steps_per_epoch": steps_per_epoch,
        "rows": {family: len(rows) for family, rows in sorted(train_by_family.items())},
        "max_len": config.max_len,
        "max_len_override": args.max_len,
        "world": world,
        "global_batch": args.batch * world,
        "scoring_batch": getattr(args, "scoring_batch", 0),
        "grad_checkpoint": getattr(args, "grad_checkpoint", False),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _atomic_save(payload: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def infer_family(
    model: RapportV2,
    rows: list[dict[str, Any]],
    tokenizer: V2Tokenizer,
    max_len: int | None,
    device: torch.device,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Run one family. ``max_len=None`` uses the family's own context budget."""
    model.eval()
    collected: dict[str, list[torch.Tensor]] = {}
    for start in range(0, len(rows), batch_size):
        batch = _to_device(collate(rows[start : start + batch_size], tokenizer, max_len), device)
        with autocast(device, amp_dtype):
            output = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["dec_positions"],
                batch["option_mask"],
                batch["family_ids"],
                batch["position_ids"],
                batch["block_ids"],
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
    model.train()
    return {key: torch.cat(values, dim=0) for key, values in collected.items()}


def evaluate(
    model: RapportV2,
    rows_by_family: dict[str, list[dict[str, Any]]],
    tokenizer: V2Tokenizer,
    max_len: int | None,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> tuple[dict[str, dict[str, float]], float]:
    from scripts.v2.common import family_metrics, macro_score

    metrics: dict[str, dict[str, float]] = {}
    for family, rows in rows_by_family.items():
        if not rows:
            continue
        tensors = infer_family(model, rows, tokenizer, max_len, device, amp_dtype=amp_dtype)
        if family in {"choice", "preference", "probability", "abstention"}:
            labels = {"gold": tensors["label_gold"].long()}
        elif family == "scoring":
            labels = {"scores": tensors["label_scores"], "score_mask": tensors["label_score_mask"]}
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
    parser.add_argument(
        "--scoring-batch",
        type=int,
        default=0,
        help="per-family override; scoring rows are padded to 2048 and set the memory peak",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="recompute block activations instead of storing them (large memory cut)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--max-len", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="")
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="distributed data parallel (torchrun --nproc_per_node=N); --batch is per rank",
    )
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "fp32"])
    parser.add_argument("--no-fused", action="store_true", help="disable fused AdamW")
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="stop after N optimizer steps (2-rank DDP self-test); no best.pt required",
    )
    parser.add_argument(
        "--family-weights",
        default="",
        help='comma list, e.g. "choice=2.0,scoring=1.5,risk=1.5"',
    )
    args = parser.parse_args()

    from scripts.v2.common import (
        choose_device,
        group_by_family,
        make_adamw,
        read_rows,
        resolve_amp,
        risk_pos_weight,
        save_json,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device or None)
    rank, world, local_rank = 0, 1, 0
    if args.ddp and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist

        backend = "nccl" if device.type == "cuda" else "gloo"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29612")
        dist.init_process_group(backend=backend)
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if device.type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
    is_main = rank == 0
    global_batch = args.batch * world
    tokenizer = V2Tokenizer.load(args.tokenizer)
    train_rows = read_rows(os.path.join(args.data_dir, "train.parquet"))
    dev_rows = read_rows(os.path.join(args.data_dir, "dev.parquet"))
    if not train_rows or not dev_rows:
        raise SystemExit("train/dev parquet missing; build the corpus first")
    train_by_family = group_by_family(train_rows)
    dev_by_family = group_by_family(dev_rows)
    if is_main:
        print(
            f"[sft] device={device} train={len(train_rows)} dev={len(dev_rows)} "
            f"families={sorted(train_by_family)}"
        )

    config = V2Config(vocab_size=tokenizer.vocab_size, max_len=args.max_len or DEFAULT_MAX_LEN)
    amp_dtype, use_amp = resolve_amp(args.dtype, device)
    if is_main:
        print(
            f"[sft] max_len per family={FAMILY_MAX_LEN} "
            f"amp={'none' if not use_amp else str(amp_dtype).replace('torch.', '')}"
        )
    model = RapportV2(config).to(device)
    if args.grad_checkpoint:
        model.enable_gradient_checkpointing(True)
        if is_main:
            print("[sft] gradient checkpointing enabled")

    if args.init:
        if not os.path.isfile(args.init):
            raise SystemExit(f"--init checkpoint not found: {args.init}")
        payload = torch.load(args.init, map_location="cpu", weights_only=False)
        saved = V2Config.from_dict(payload.get("config", {}))
        if saved.vocab_size != config.vocab_size:
            raise SystemExit(
                f"init vocab {saved.vocab_size} != tokenizer vocab {config.vocab_size}"
            )
        missing, unexpected = model.load_state_dict(payload["model"], strict=True)
        if missing or unexpected:
            raise SystemExit(
                f"init state mismatch: missing={sorted(missing)} unexpected={sorted(unexpected)}"
            )
        if is_main:
            print(f"[sft] init from {args.init}")
    if is_main:
        print(f"[sft] params={model.parameter_count() / 1e6:.2f}M")

    head_prefixes = (
        "choice_head",
        "score_head",
        "binary_head",
        "dec_mlp",
        "dec_norm",
        "fusion",
        "family_embedding",
    )
    head_params, trunk_params = [], []
    for name, parameter in model.named_parameters():
        (head_params if name.startswith(head_prefixes) else trunk_params).append(parameter)
    optimizer = make_adamw(
        [
            {"params": trunk_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        disabled=args.no_fused,
    )
    # bf16 needs no loss scaling; fp16 does.
    scaler = (
        torch.amp.GradScaler("cuda")
        if device.type == "cuda" and use_amp and amp_dtype == torch.float16
        else None
    )
    pos_weight = risk_pos_weight(train_by_family.get("risk", [])).to(device)

    # DDP after the optimizer: the parameters are the same objects. The unused
    # heads of other families must be tolerated on every step.
    net = model
    if args.ddp and world > 1:
        # Same configuration as the pretraining DDP, which is proven to work:
        # every parameter is in the graph (the auxiliary zero term guarantees the
        # three heads), so find_unused_parameters is not needed.
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )
        if is_main:
            print(f"[sft] DDP world_size={world} local_rank={local_rank}")
    # Model init must be identical, but dropout should differ per rank; pretraining
    # seeds the same way. The batcher already uses seed + 100003*rank.
    torch.manual_seed(args.seed + rank)

    weights = None
    if args.family_weights:
        weights = {}
        for part in args.family_weights.split(","):
            if not part.strip():
                continue
            key, value = part.split("=")
            weights[key.strip()] = float(value)
        if is_main:
            print(f"[sft] family weights: {weights}")
    batch_sizes = {"scoring": args.scoring_batch} if args.scoring_batch else None
    batcher = FamilyBatcher(
        train_by_family,
        args.batch,
        seed=args.seed + 100_003 * rank,
        weights=weights,
        batch_sizes=batch_sizes,
    )
    per_family_batch = {
        family: (batch_sizes or {}).get(family, args.batch) for family in train_by_family
    }
    # One optimizer step consumes accum micro-batches on every rank, i.e.
    # accum * batch * world rows. steps_per_epoch must therefore use the global
    # batch, or a 2-GPU run silently trains world_size times more epochs.
    steps_per_epoch = sum(
        math.ceil(len(rows) / (per_family_batch[family] * world))
        for family, rows in train_by_family.items()
    )
    total_steps = max(1, steps_per_epoch * args.epochs // args.accum)
    smoke = args.smoke_steps > 0
    if smoke:
        total_steps = min(total_steps, args.smoke_steps)
    fingerprint = _stream_fingerprint(args, steps_per_epoch, train_by_family, config, world)
    if is_main:
        print(
            f"[sft] device={device} world={world} batch/rank={args.batch} "
            f"global_batch={global_batch} steps/epoch={steps_per_epoch} "
            f"total={total_steps} stream={fingerprint}"
        )

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best.pt")
    last_path = os.path.join(out_dir, "last.pt")
    global_step = 0
    micro_total = 0
    best_score = -1.0
    bad_evals = 0

    resume_path = last_path if args.resume == "auto" else args.resume
    if resume_path and os.path.isfile(resume_path):
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and payload.get("scaler"):
            scaler.load_state_dict(payload["scaler"])
        stored = payload.get("stream_fingerprint")
        if stored and stored != fingerprint:
            raise SystemExit(
                "checkpoint was trained on a different batch stream "
                f"({stored} != {fingerprint}); changing --batch/--accum/--epochs/"
                "--family-weights/--seed or the corpus makes resume replay the wrong "
                "rows. Start a fresh run instead."
            )
        if rank == 0 and payload.get("torch_rng") is not None:
            torch.set_rng_state(payload["torch_rng"])
        if rank == 0 and payload.get("cuda_rng") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])
        global_step = int(payload.get("step", 0))
        micro_total = int(payload.get("micro_total", global_step * args.accum))
        best_score = float(payload.get("best_score", -1.0))
        bad_evals = int(payload.get("bad_evals", 0))
        if is_main:
            print(f"[sft] resumed at step {global_step} (best {best_score:.4f}, bad {bad_evals})")

    def parameters() -> list[torch.nn.Parameter]:
        return list(model.parameters())

    def save(path: str) -> None:
        if not is_main:
            return
        _atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "config": config.to_dict(),
                "tokenizer": args.tokenizer,
                "step": global_step,
                "micro_total": micro_total,
                "stream_fingerprint": fingerprint,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
                "best_score": best_score,
                "bad_evals": bad_evals,
            },
            path,
        )

    from itertools import islice

    def batch_stream():
        for _ in range(args.epochs):
            yield from batcher.epoch()

    stream = batch_stream()
    if global_step > 0:
        # Exact resume: consume the micro-batches already applied. The family
        # order is seeded, so this replays the same stream without retraining.
        # ``micro_total`` is the number of micro-batches already applied, which
        # is not always ``global_step * accum`` after a partial flush.
        stream = islice(stream, micro_total, None)

    model.train()
    started = time.time()
    running = 0.0
    ran = 0
    tokens_seen = 0
    stop = False
    for item in stream:
        if global_step >= total_steps:
            stop = True
            break
        family = item["family"]
        budget = args.max_len or item["max_len"]
        batch = _to_device(collate(item["rows"], tokenizer, budget), device)
        if micro_total % args.accum == 0:
            optimizer.zero_grad(set_to_none=True)
        lr_scale = cosine_lr(global_step, total_steps, 1.0, args.warmup)
        for index, group in enumerate(optimizer.param_groups):
            base = args.lr if index == 0 else args.head_lr
            group["lr"] = base * lr_scale
        with autocast(device, amp_dtype):
            output = net(
                batch["input_ids"],
                batch["attention_mask"],
                batch["dec_positions"],
                batch["option_mask"],
                batch["family_ids"],
                batch["position_ids"],
                batch["block_ids"],
            )
            loss, components = total_loss(family, output, batch["labels"], pos_weight=pos_weight)
            # DDP must see every parameter in the graph, or it needs
            # find_unused_parameters=True -- which is what made the 2-GPU run
            # fragile. One family per batch leaves the other two heads unused, so
            # add them with a zero coefficient: the value is unchanged and their
            # gradient is zero, but DDP marks them ready (same as pretraining,
            # which runs find_unused_parameters=False successfully).
            # Every parameter, including biases, must be in the graph: a family
            # batch consumes one head, leaving the other heads' weights *and
            # biases* without gradients. DDP with find_unused_parameters=False
            # then dies on the *second* forward ("parameters that were not used
            # in producing loss"). Covering only the weights was the bug.
            aux = 0.0 * sum(
                parameter.sum()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
            loss = (loss + aux) / args.accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        running += float(loss.detach()) * args.accum
        ran += 1
        tokens_seen += int(batch["attention_mask"].sum())
        micro_total += 1

        if micro_total % args.accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters(), 1.0)
                optimizer.step()
            global_step += 1
            if is_main and global_step % args.log_every == 0:
                elapsed = max(1e-6, time.time() - started)
                print(
                    f"[sft] step {global_step}/{total_steps} ({family}) "
                    f"loss {running / max(1, ran):.4f} "
                    f"gn {float(grad_norm):.2f} tok/s {tokens_seen * world / elapsed:.0f} "
                    f"{components}",
                    flush=True,
                )
                running = 0.0
                ran = 0
                tokens_seen = 0
                started = time.time()
            if global_step % args.save_every == 0:
                save(last_path)
                if args.ddp and world > 1:
                    torch.distributed.barrier()
            if global_step % args.eval_every == 0:
                if args.ddp and world > 1:
                    torch.distributed.barrier()
                if is_main:
                    metrics, score = evaluate(
                        model, dev_by_family, tokenizer, None, device, amp_dtype=amp_dtype
                    )
                    print(f"[sft] dev @ {global_step}: score={score:.4f} {metrics}", flush=True)
                    save(last_path)
                    save_json(os.path.join(out_dir, "dev_metrics.json"), metrics)
                    if score > best_score:
                        best_score = score
                        bad_evals = 0
                        save(best_path)
                        print(f"[sft] new best -> {best_path}", flush=True)
                    else:
                        bad_evals += 1
                        if bad_evals >= args.patience:
                            print(f"[sft] early stop at step {global_step}", flush=True)
                            stop = True
                if args.ddp and world > 1:
                    import torch.distributed as dist

                    dist.barrier()
                    # only rank 0 knows the dev score; every rank must stop
                    flag = torch.tensor([1 if stop else 0], device=device)
                    dist.broadcast(flag, src=0)
                    stop = bool(flag.item())
                if stop:
                    break
                model.train()

    # Flush the final partial accumulation window.
    if micro_total % args.accum != 0 and not stop:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(parameters(), 1.0)
            optimizer.step()
        global_step += 1

    if is_main and not smoke and not os.path.isfile(best_path):
        raise SystemExit("no dev-selected checkpoint was produced; refusing to ship a model")

    if args.ddp and world > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        save_json(
            os.path.join(out_dir, "train_summary.json"),
            {
                "steps": global_step,
                "best_score": best_score,
                "params": model.parameter_count(),
                "config": config.to_dict(),
                "world_size": world,
                "batch_per_rank": args.batch,
            },
        )
        print(f"[sft] done: best={best_path} score={best_score:.4f}")


if __name__ == "__main__":
    main()
