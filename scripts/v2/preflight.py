"""End-to-end readiness check for a from-scratch training run.

This does **not** train a model and does not touch the GPU budget. It walks every
code path the paid run will use -- tokenizer, corpus shards, SFT collation, the
model, the MLM step, the SFT step, export/verify/load/predict -- on tiny inputs,
and exits non-zero on the first class of failure.

    python -m scripts.v2.preflight --corpus-dir data/rapport_corpus_1b --sft-dir data/v3

Run it immediately before renting a GPU, and again on the rented box: the same
command catches a missing shard, a tokenizer that does not match the corpus, a
model/config mismatch and a broken bundle writer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.v2.config import V2Config  # noqa: E402
from src.v2.data import FAMILY_MAX_LEN, collate  # noqa: E402
from src.v2.model import RapportV2  # noqa: E402
from src.v2.tokenizer import SPECIAL_TOKENS, V2Tokenizer  # noqa: E402


class Checker:
    def __init__(self) -> None:
        self.failures: list[tuple[str, str]] = []
        self.started = time.time()

    def check(self, name: str, function) -> bool:
        started = time.time()
        try:
            detail = function() or ""
        except Exception as error:  # noqa: BLE001 - a preflight reports, never raises
            self.failures.append((name, repr(error)))
            print(f"FAIL  {name}: {error}")
            return False
        print(f"ok    {name}  ({time.time() - started:.2f}s) {detail}")
        return True

    def finish(self) -> None:
        elapsed = time.time() - self.started
        print(f"\n[preflight] {elapsed:.1f}s")
        if self.failures:
            print(f"[preflight] {len(self.failures)} check(s) FAILED")
            for name, error in self.failures:
                print(f"  - {name}: {error}")
            raise SystemExit(1)
        print("[preflight] all checks passed")


def _device(requested: str) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _read(path: str) -> dict:
    import pyarrow.parquet as pq

    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return pq.read_table(path)


def check_tokenizer(path: str, tokenizer: V2Tokenizer) -> str:
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    sample = "Select the correct answer. The capital of France is Paris. [DEC] stays literal."
    ids = tokenizer.encode_text(sample)
    if not ids:
        raise ValueError("encode_text returned no ids")
    if min(ids) < len(SPECIAL_TOKENS):
        raise ValueError("content encoding produced a special id; [DEC] could be forged")
    if "Paris" not in tokenizer.decode(ids):
        raise ValueError("round-trip lost content")
    return f"vocab={tokenizer.vocab_size} specials={len(SPECIAL_TOKENS)}"


def check_sft(directory: str, tokenizer: V2Tokenizer, train: dict, manifest: dict) -> str:
    counts = {}
    for split in ("dev", "calib", "test", "ood"):
        table = _read(os.path.join(directory, f"{split}.parquet"))
        rows = table.to_pylist()
        if any(row.get("synthetic") for row in rows):
            raise ValueError(f"{split} contains synthetic rows")
        counts[split] = table.num_rows
        expected = (manifest.get("splits") or {}).get(split)
        if expected is not None and int(expected) != table.num_rows:
            raise ValueError(f"{split}: manifest {expected} != file {table.num_rows}")
    declared = (manifest.get("splits") or {}).get("train")
    if declared is not None and int(declared) != train.num_rows:
        raise ValueError(f"train: manifest {declared} != file {train.num_rows}")

    grouped: dict[str, list[dict]] = {}
    for row in train.to_pylist()[:40000]:
        grouped.setdefault(row["family"], []).append(row)
    widths = {}
    for family, rows in grouped.items():
        batch = collate(rows[:8], tokenizer, None)
        width = int(batch["input_ids"].shape[1])
        if width > FAMILY_MAX_LEN[family]:
            raise ValueError(f"{family}: collated width {width} exceeds its budget")
        if int(batch["attention_mask"].sum()) == 0:
            raise ValueError(f"{family}: empty batch")
        widths[family] = width
    synthetic = sum(1 for row in train.column("synthetic").to_pylist() if row)
    share = synthetic / max(1, train.num_rows)
    return f"train={train.num_rows:,} synthetic={share:.2%} eval={counts} observed_widths={widths}"


def check_corpus(corpus, seqs: list[int]) -> str:
    details = [f"{corpus.num_tokens:,} tokens", f"{corpus.num_docs:,} docs"]
    for seq in seqs:
        windows = corpus.window_count(seq)
        if windows < 1:
            raise ValueError(f"no windows at seq={seq}")
        batch = corpus.batch([int(windows // 2)], seq)
        ids = batch["input_ids"][0]
        attention = batch["attention_mask"][0]
        if not (ids[attention == 1] > 0).all():
            raise ValueError(f"seq={seq}: padding leaked into the content mask")
        if int(batch["block_ids"][0][attention == 1].min()) < 1:
            raise ValueError(f"seq={seq}: block 0 used for content (header leak)")
        details.append(f"seq={seq}:{windows:,}w")
    dev = corpus.dev_documents(16, np.random.default_rng(0))
    if not len(dev):
        raise ValueError("no dev documents")
    if int(corpus.batch_documents(dev, 256)["attention_mask"].sum()) == 0:
        raise ValueError("dev documents produced an empty batch")
    details.append(f"dev_docs={len(dev)}")
    return " ".join(details)


def check_mlm_steps(
    model: RapportV2,
    tokenizer: V2Tokenizer,
    corpus,
    sft_rows: list[dict],
    seqs: list[int],
    device: torch.device,
) -> str:
    from scripts.v2.pretrain_mlm import MLMHead, mlm_mask

    config = model.config
    head = MLMHead(config).to(device)
    head.decoder.weight = model.token_embedding.weight
    parameters = list({id(p): p for p in (*model.parameters(), *head.parameters())}.values())
    optimizer = torch.optim.AdamW(parameters, lr=1e-5)

    losses = {}
    for seq in seqs:
        if corpus is not None:
            arrays = {
                key: torch.from_numpy(value)
                for key, value in corpus.batch([int(corpus.window_count(seq) // 3)], seq).items()
            }
            arrays["position_ids"] = torch.arange(seq).unsqueeze(0)
        else:
            batch = collate(sft_rows[:1], tokenizer, seq)
            arrays = {
                key: batch[key]
                for key in ("input_ids", "attention_mask", "position_ids", "block_ids")
            }
        arrays = {key: value.to(device) for key, value in arrays.items()}
        generator = torch.Generator().manual_seed(0)
        masked, labels = mlm_mask(
            arrays["input_ids"],
            tokenizer.pad_id,
            tokenizer.id_of("[MASK]"),
            config.vocab_size,
            generator,
            0.2,
        )
        hidden = model.encode(
            masked, arrays["attention_mask"], arrays["position_ids"], arrays["block_ids"]
        )
        flat_labels = labels.reshape(-1)
        keep = flat_labels != -100
        if int(keep.sum()) == 0:
            raise ValueError(f"seq={seq}: no masked content tokens")
        logits = head(hidden.reshape(-1, config.d_model)[keep])
        loss = torch.nn.functional.cross_entropy(logits.float(), flat_labels[keep])
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite MLM loss at seq={seq}")
        loss.backward()
        losses[seq] = round(float(loss.detach()), 3)
    grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    if not torch.isfinite(grad) or float(grad) == 0.0:
        raise ValueError(f"bad gradient norm {float(grad)}")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    components: dict[str, float] | str = "skipped (no SFT rows)"
    choice_rows = [row for row in sft_rows if row["family"] == "choice"][:4]
    if choice_rows:
        from scripts.v2.train_sft import _to_device
        from src.v2.losses import total_loss

        sft_batch = _to_device(collate(choice_rows, tokenizer, None), device)
        output = model(
            sft_batch["input_ids"],
            sft_batch["attention_mask"],
            sft_batch["dec_positions"],
            sft_batch["option_mask"],
            sft_batch["family_ids"],
            sft_batch["position_ids"],
            sft_batch["block_ids"],
        )
        sft_loss, components = total_loss("choice", output, sft_batch["labels"])
        if not torch.isfinite(sft_loss):
            raise ValueError("non-finite SFT loss")
        sft_loss.backward()
        optimizer.step()
    return (
        f"params={model.parameter_count() / 1e6:.2f}M mlm_loss={losses} "
        f"grad={float(grad):.2f} sft={components}"
    )


def check_bundle(model: RapportV2, tokenizer: V2Tokenizer, config: V2Config) -> str:
    from src.v2.bundle import verify_checksums
    from src.v2.predictor import DecisionRequest, Predictor

    with tempfile.TemporaryDirectory() as directory:
        path = Predictor(model, tokenizer, config, device="cpu").save_bundle(directory)
        verify_checksums(path)
        payload = json.loads((path / "config.json").read_text())
        if "max_len_by_family" not in payload:
            raise ValueError("bundle does not record max_len_by_family")
        loaded = Predictor.from_bundle(path, device="cpu")
        result = loaded.predict(
            DecisionRequest(
                family="probability",
                goal="Is the claim true?",
                state="Water boils at 100 C at sea level.",
                options=(
                    "the claim is supported by the evidence",
                    "the claim is contradicted by the evidence",
                ),
            )
        )
        if len(result.probabilities) != 2 or abs(sum(result.probabilities) - 1.0) > 1e-3:
            raise ValueError("bundle prediction is not a valid distribution")
        return f"checksummed, reloaded; p={[round(p, 3) for p in result.probabilities]}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", default="")
    parser.add_argument("--sft-dir", default="data/v3")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--seq-plan", default="512,1024,2048")
    parser.add_argument("--tokens-target", type=int, default=1_000_000_000)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--accum", type=int, default=3)
    parser.add_argument("--skip-bundle", action="store_true")
    args = parser.parse_args()

    seqs = [int(part) for part in args.seq_plan.split(",") if part.strip()]
    tokenizer_path = args.tokenizer
    if not tokenizer_path and args.corpus_dir:
        tokenizer_path = os.path.join(args.corpus_dir, "input", "tokenizer")
    tokenizer_path = tokenizer_path or "artifacts/v2/tokenizer"

    checker = Checker()
    device = _device(args.device)
    print(f"[preflight] device={device} torch={torch.__version__} seqs={seqs}")

    def runtime() -> str:
        cuda = torch.cuda.is_available()
        return (
            f"cuda={cuda} bf16={torch.cuda.is_bf16_supported() if cuda else 'n/a'} "
            f"threads={torch.get_num_threads()}"
        )

    checker.check("runtime", runtime)
    tokenizer = V2Tokenizer.load(tokenizer_path)
    checker.check("tokenizer", lambda: check_tokenizer(tokenizer_path, tokenizer))

    train = None
    manifest: dict = {}
    if os.path.isdir(args.sft_dir):
        manifest = json.loads(open(os.path.join(args.sft_dir, "manifest.json")).read())
        train = _read(os.path.join(args.sft_dir, "train.parquet"))
        checker.check("sft corpus", lambda: check_sft(args.sft_dir, tokenizer, train, manifest))
    else:
        print(f"skip  sft corpus: {args.sft_dir} not present")

    corpus = None
    if args.corpus_dir and os.path.isdir(args.corpus_dir):
        from src.v2.tokens_corpus import TokenCorpus

        corpus = TokenCorpus(args.corpus_dir, dev_permille=15)
        checker.check("pretraining corpus", lambda: check_corpus(corpus, seqs))
    else:
        print(f"skip  pretraining corpus: {args.corpus_dir or 'not set'}")

    if train is None and corpus is None:
        print("skip  model step: no SFT rows and no pretraining corpus")
        checker.finish()
        return

    config = V2Config(vocab_size=tokenizer.vocab_size, max_len=max(seqs))
    model = RapportV2(config).to(device).train()
    sft_rows = train.to_pylist()[:20000] if train is not None else []
    checker.check(
        "model + MLM + SFT steps",
        lambda: check_mlm_steps(model, tokenizer, corpus, sft_rows, seqs, device),
    )
    if not args.skip_bundle:
        checker.check("bundle round-trip", lambda: check_bundle(model, tokenizer, config))

    mean_seq = sum(seqs) / len(seqs)
    tokens_per_step = args.batch * args.accum * mean_seq
    steps = int(args.tokens_target / tokens_per_step)
    print(
        f"\n[plan] tokens/step={tokens_per_step:,.0f} "
        f"steps_for_{args.tokens_target:,}={steps:,} "
        f"({args.batch}x{args.accum} at mean seq {mean_seq:.0f})"
    )
    print("[plan] 30-minute gate and 300M pilot: configs/v3/train_1b.yaml")
    checker.finish()


if __name__ == "__main__":
    main()
