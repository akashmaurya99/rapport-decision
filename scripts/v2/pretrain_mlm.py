"""Self-supervised masked-language-model pretraining for RAPPORT v2.

This is *our* pretraining: random initialisation, our tokenizer, our corpus.
It is the stage that supplies language and reading ability before the
supervised multi-task fine-tune. No pretrained weights are loaded anywhere.

Usage::

    python -m scripts.v2.pretrain_mlm --data data/v2/train.parquet \
        --tokenizer artifacts/v2/tokenizer --out runs/v2/pretrain.pt \
        --steps 20000 --batch 16 --seq 512 --lr 3e-4
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.v2.config import V2Config  # noqa: E402
from src.v2.model import RapportV2  # noqa: E402
from src.v2.tokenizer import V2Tokenizer  # noqa: E402


def build_chunks(
    rows: list[dict[str, Any]],
    tokenizer: V2Tokenizer,
    seq: int,
    max_chunks: int,
) -> torch.Tensor:
    sep = tokenizer.sep_id
    buffer: list[int] = []
    chunks: list[list[int]] = []
    for row in rows:
        texts = [row["goal"], row["state"], *row["options"]]
        for text in texts:
            ids = tokenizer.encode(text)[: seq - 1]
            buffer.extend(ids)
            buffer.append(sep)
            while len(buffer) >= seq:
                chunks.append(buffer[:seq])
                buffer = buffer[seq:]
                if len(chunks) >= max_chunks:
                    break
            if len(chunks) >= max_chunks:
                break
        if len(chunks) >= max_chunks:
            break
    if not chunks:
        raise SystemExit("no token chunks produced; check the corpus and tokenizer")
    return torch.tensor(chunks, dtype=torch.long)


def mlm_mask(
    ids: torch.Tensor,
    pad_id: int,
    mask_id: int,
    vocab_size: int,
    generator: torch.Generator,
    rate: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    masked = ids.clone()
    labels = ids.clone()
    probability = torch.full(ids.shape, rate)
    selected = torch.bernoulli(probability, generator=generator).bool()
    selected &= ids != pad_id
    if not selected.any():
        labels[:] = -100
        return masked, labels
    labels[~selected] = -100
    draw = torch.rand(ids.shape, generator=generator)
    replace = selected & (draw < 0.8)
    random = selected & (draw >= 0.8) & (draw < 0.9)
    masked[replace] = mask_id
    if random.any():
        masked[random] = torch.randint(
            2, vocab_size, (int(random.sum()),), generator=generator
        )
    return masked, labels


class MLMHead(nn.Module):
    def __init__(self, config: V2Config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.norm = nn.RMSNorm(config.d_model) if hasattr(nn, "RMSNorm") else nn.LayerNorm(config.d_model)
        self.decoder = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.norm(F.gelu(self.dense(hidden))))


def cosine_lr(step: int, total: int, base: float, warmup: int = 500) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * base * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/v2/train.parquet")
    parser.add_argument("--tokenizer", default="artifacts/v2/tokenizer")
    parser.add_argument("--out", default="runs/v2/pretrain.pt")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--max-chunks", type=int, default=200_000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    from scripts.v2.common import choose_device, read_rows

    device = choose_device(args.device or None)
    tokenizer = V2Tokenizer.load(args.tokenizer)
    rows = read_rows(args.data)
    if not rows:
        raise SystemExit(f"no rows at {args.data}")
    print(f"[pretrain] device={device} rows={len(rows)} tokenizer={tokenizer.vocab_size}")

    chunks = build_chunks(rows, tokenizer, args.seq, args.max_chunks)
    print(f"[pretrain] chunks={len(chunks)} tokens={chunks.numel()}")

    config = V2Config(vocab_size=tokenizer.vocab_size, max_len=max(768, args.seq))
    model = RapportV2(config).to(device)
    head = MLMHead(config).to(device)
    head.decoder.weight = model.token_embedding.weight  # tied
    model.train()
    head.train()
    print(f"[pretrain] params={model.parameter_count() / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(
        [*model.parameters(), *head.parameters()],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None
    generator = torch.Generator().manual_seed(13)
    mask_id = tokenizer.id_of("[MASK]")

    start_step = 0
    if args.resume and os.path.isfile(args.resume):
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        head.load_state_dict(payload["head"])
        start_step = int(payload.get("step", 0))
        print(f"[pretrain] resumed at step {start_step}")

    model.train()
    head.train()
    running = 0.0
    count = 0
    for step in range(start_step, args.steps):
        lr = cosine_lr(step, args.steps, args.lr, args.warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            index = torch.randint(0, len(chunks), (args.batch,), generator=generator)
            ids = chunks[index].to(device)
            masked, labels = mlm_mask(
                ids, tokenizer.pad_id, mask_id, config.vocab_size, generator
            )
            masked = masked.to(device)
            labels = labels.to(device)
            attention = (ids != tokenizer.pad_id).long()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
                hidden = model(
                    masked,
                    attention,
                    torch.zeros((ids.shape[0], 1), dtype=torch.long, device=device),
                    torch.ones((ids.shape[0], 1), dtype=torch.long, device=device),
                    torch.zeros((ids.shape[0],), dtype=torch.long, device=device),
                ).token_hidden
                logits = head(hidden)
                loss = F.cross_entropy(
                    logits.reshape(-1, config.vocab_size),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
                loss = loss / args.accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.detach()) * args.accum
            count += 1
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [*model.parameters(), *head.parameters()], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(
                [*model.parameters(), *head.parameters()], 1.0
            )
            optimizer.step()

        if step % args.log_every == 0:
            print(
                f"[pretrain] step {step}/{args.steps} lr {lr:.2e} "
                f"loss {running / max(1, count):.4f}",
                flush=True,
            )
            running = 0.0
            count = 0
        if step and step % args.save_every == 0:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "head": head.state_dict(),
                    "config": config.to_dict(),
                    "tokenizer": args.tokenizer,
                    "step": step,
                },
                args.out,
            )
            print(f"[pretrain] checkpoint -> {args.out}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "head": head.state_dict(),
            "config": config.to_dict(),
            "tokenizer": args.tokenizer,
            "step": args.steps,
        },
        args.out,
    )
    print(f"[pretrain] done -> {args.out}")


if __name__ == "__main__":
    main()
