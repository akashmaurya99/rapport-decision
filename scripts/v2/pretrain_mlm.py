"""Self-supervised masked-language-model pretraining for RAPPORT v2.

This is *our* pretraining: random initialisation, our tokenizer, our corpus,
and the **same sequence layout** the supervised stage uses. That matters: the
`[DEC]` slot is the only input to every prediction head, so pretraining must
put it in distribution. v1-style raw-text pretraining leaves it cold.

Objective: masked language modelling over content tokens (20% mask, 80/10/10),
with markers, task tokens and `[DEC]` never masked.

Usage::

    python -m scripts.v2.pretrain_mlm --data data/v2/train.parquet \
        --tokenizer artifacts/v2/tokenizer --out runs/v2/pretrain.pt \
        --steps 6000 --batch 16 --accum 4 --seq 512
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.v2.config import FAMILIES, V2Config  # noqa: E402
from src.v2.data import encode_row  # noqa: E402
from src.v2.model import RapportV2, RMSNorm  # noqa: E402
from src.v2.tokenizer import SPECIAL_TOKENS, V2Tokenizer  # noqa: E402

NUM_SPECIALS = len(SPECIAL_TOKENS)


def build_token_stream(
    rows: list[dict[str, Any]],
    tokenizer: V2Tokenizer,
    seq: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode rows in the SFT layout and flatten into arrays."""
    ids_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    block_parts: list[np.ndarray] = []
    lengths: list[int] = []
    for row in rows:
        try:
            encoded = encode_row(row, tokenizer, max_len=seq)
        except Exception:
            continue
        ids_parts.append(np.asarray(encoded.input_ids, dtype=np.int32))
        pos_parts.append(np.asarray(encoded.position_ids, dtype=np.int32))
        block_parts.append(np.asarray(encoded.block_ids, dtype=np.int32))
        lengths.append(encoded.length)
    if not ids_parts:
        raise SystemExit("no sequences produced; check the corpus and tokenizer")
    return (
        np.concatenate(ids_parts),
        np.concatenate(pos_parts),
        np.concatenate(block_parts),
        np.asarray(lengths, dtype=np.int32),
    )


def _batch(
    index: torch.Tensor,
    flat_ids: np.ndarray,
    flat_pos: np.ndarray,
    flat_block: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    seq: int,
) -> dict[str, torch.Tensor]:
    batch = len(index)
    ids = torch.zeros((batch, seq), dtype=torch.long)
    attention = torch.zeros((batch, seq), dtype=torch.long)
    positions = torch.zeros((batch, seq), dtype=torch.long)
    blocks = torch.zeros((batch, seq), dtype=torch.long)
    for row, sample in enumerate(index.tolist()):
        start = int(offsets[sample])
        length = min(int(lengths[sample]), seq)
        ids[row, :length] = torch.from_numpy(flat_ids[start : start + length].astype(np.int64))
        positions[row, :length] = torch.from_numpy(flat_pos[start : start + length].astype(np.int64))
        blocks[row, :length] = torch.from_numpy(flat_block[start : start + length].astype(np.int64))
        attention[row, :length] = 1
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "position_ids": positions,
        "block_ids": blocks,
    }


def mlm_mask(
    ids: torch.Tensor,
    pad_id: int,
    mask_id: int,
    vocab_size: int,
    generator: torch.Generator,
    rate: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask content tokens only; markers and `[DEC]` stay visible."""
    masked = ids.clone()
    labels = ids.clone()
    # The generator is CPU-owned; draw on CPU and move the mask to the token
    # device. (On CUDA, mixing a CPU generator with a CUDA tensor raises.)
    content = ids >= NUM_SPECIALS
    selected = torch.bernoulli(torch.full(ids.shape, rate), generator=generator).bool().to(ids.device)
    selected &= content
    labels[~selected] = -100
    if not selected.any():
        return masked, labels
    draw = torch.rand(ids.shape, generator=generator).to(ids.device)
    replace = selected & (draw < 0.8)
    random_slot = selected & (draw >= 0.8) & (draw < 0.9)
    masked[replace] = mask_id
    if random_slot.any():
        random_ids = torch.randint(
            NUM_SPECIALS, vocab_size, (int(random_slot.sum()),), generator=generator
        ).to(ids.device)
        masked[random_slot] = random_ids
    return masked, labels


class MLMHead(nn.Module):
    def __init__(self, config: V2Config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.norm = RMSNorm(config.d_model)
        self.decoder = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.norm(F.gelu(self.dense(hidden))))


def cosine_lr(step: int, total: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _atomic_save(payload: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/v2/train.parquet")
    parser.add_argument("--tokenizer", default="artifacts/v2/tokenizer")
    parser.add_argument("--out", default="runs/v2/pretrain.pt")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--mask-rate", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    from scripts.v2.common import choose_device, read_rows, save_json

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device or None)
    tokenizer = V2Tokenizer.load(args.tokenizer)
    rows = read_rows(args.data)
    if not rows:
        raise SystemExit(f"no rows at {args.data}")
    print(f"[pretrain] device={device} rows={len(rows)} vocab={tokenizer.vocab_size}")

    flat_ids, flat_pos, flat_block, lengths = build_token_stream(rows, tokenizer, args.seq)
    offsets = np.zeros(len(lengths), dtype=np.int64)
    np.cumsum(lengths[:-1], out=offsets[1:])
    print(f"[pretrain] sequences={len(lengths)} tokens={int(lengths.sum())}")

    # 2% document-disjoint holdout for dev loss.
    order = np.random.permutation(len(lengths))
    dev_count = max(64, int(0.02 * len(lengths)))
    dev_index = torch.from_numpy(order[:dev_count].astype(np.int64))
    train_index = torch.from_numpy(order[dev_count:].astype(np.int64))

    config = V2Config(vocab_size=tokenizer.vocab_size, max_len=max(768, args.seq))
    model = RapportV2(config).to(device)
    head = MLMHead(config).to(device)
    head.decoder.weight = model.token_embedding.weight  # tied
    print(f"[pretrain] params={model.parameter_count() / 1e6:.2f}M")

    unique = {id(parameter): parameter for parameter in (*model.parameters(), *head.parameters())}
    parameters = list(unique.values())
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01
    )
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None
    generator = torch.Generator().manual_seed(args.seed)
    mask_id = tokenizer.id_of("[MASK]")

    start_step = 0
    start_micro = 0
    best_dev = float("inf")
    if args.resume and os.path.isfile(args.resume):
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        head.load_state_dict(payload["head"])
        optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and payload.get("scaler"):
            scaler.load_state_dict(payload["scaler"])
        generator.set_state(payload["generator"])
        start_step = int(payload.get("step", 0))
        # New checkpoints store both ``step`` (optimizer steps) and ``micro``.
        # v2.0/v2.1 checkpoints predate ``micro`` and stored the micro-batch
        # counter in ``step``; treating that as optimizer steps would skip the
        # entire resumed run.
        start_micro = int(payload.get("micro", start_step))
        best_dev = float(payload.get("best_dev", float("inf")))
        print(f"[pretrain] resumed at step {start_step} (best dev {best_dev:.4f})")

    def dev_loss(batches: int = 32) -> float:
        model.eval()
        head.eval()
        losses: list[float] = []
        with torch.no_grad():
            for _ in range(batches):
                index = dev_index[torch.randint(0, len(dev_index), (args.batch,), generator=generator)]
                batch = {key: value.to(device) for key, value in _batch(index, flat_ids, flat_pos, flat_block, offsets, lengths, args.seq).items()}
                masked, labels = mlm_mask(
                    batch["input_ids"], tokenizer.pad_id, mask_id, config.vocab_size,
                    generator, args.mask_rate,
                )
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
                    hidden = model.encode(masked, batch["attention_mask"], batch["position_ids"], batch["block_ids"])
                    flat_labels = labels.reshape(-1)
                    keep = flat_labels != -100
                    logits = head(hidden.reshape(-1, config.d_model)[keep])
                    loss = F.cross_entropy(logits.float(), flat_labels[keep])
                losses.append(float(loss))
        model.train()
        head.train()
        return sum(losses) / max(1, len(losses))

    model.train()
    head.train()
    running = 0.0
    micro_window = 0
    tokens_seen = 0
    start_time = time.time()
    total_micro = args.steps * args.accum

    def save(path: str, opt_step: int, dev: float | None = None) -> None:
        _atomic_save(
            {
                "model": model.state_dict(),
                "head": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "generator": generator.get_state(),
                "config": config.to_dict(),
                "tokenizer": args.tokenizer,
                "step": opt_step,
                "micro": micro,
                "best_dev": best_dev,
                "dev_loss": dev,
            },
            path,
        )

    for micro in range(start_micro, total_micro):
        opt_step = micro // args.accum
        lr = cosine_lr(opt_step, args.steps, args.lr, args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if micro % args.accum == 0:
            optimizer.zero_grad(set_to_none=True)
        index = train_index[torch.randint(0, len(train_index), (args.batch,), generator=generator)]
        batch = {
            key: value.to(device)
            for key, value in _batch(
                index, flat_ids, flat_pos, flat_block, offsets, lengths, args.seq
            ).items()
        }
        masked, labels = mlm_mask(
            batch["input_ids"], tokenizer.pad_id, mask_id, config.vocab_size,
            generator, args.mask_rate,
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
            hidden = model.encode(
                masked, batch["attention_mask"], batch["position_ids"], batch["block_ids"]
            )
            flat_labels = labels.reshape(-1)
            keep = flat_labels != -100
            logits = head(hidden.reshape(-1, config.d_model)[keep])
            loss = F.cross_entropy(logits.float(), flat_labels[keep])
            loss = loss / args.accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        running += float(loss.detach()) * args.accum
        micro_window += 1
        tokens_seen += int(batch["attention_mask"].sum())

        if (micro + 1) % args.accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
            global_step = opt_step + 1
            if global_step % args.log_every == 0:
                elapsed = max(1e-6, time.time() - start_time)
                print(
                    f"[pretrain] step {global_step}/{args.steps} lr {lr:.2e} "
                    f"loss {running / max(1, micro_window):.4f} "
                    f"gn {float(grad_norm):.2f} tok/s {tokens_seen / elapsed:.0f}",
                    flush=True,
                )
                running = 0.0
                micro_window = 0
                tokens_seen = 0
                start_time = time.time()
            if global_step % args.save_every == 0:
                save(args.out, global_step)
                print(f"[pretrain] checkpoint @ {global_step} -> {args.out}", flush=True)
            if global_step and global_step % args.eval_every == 0:
                dev = dev_loss()
                print(f"[pretrain] dev loss {dev:.4f} @ {global_step}", flush=True)
                save(args.out, global_step, dev)
                save_json(
                    os.path.join(os.path.dirname(args.out), "pretrain_metrics.json"),
                    {"step": global_step, "dev_loss": dev},
                )
                if dev < best_dev:
                    best_dev = dev
                    save(args.out.replace(".pt", "-best.pt"), global_step, dev)

    save(args.out, args.steps)
    print(f"[pretrain] done -> {args.out}")


if __name__ == "__main__":
    main()
