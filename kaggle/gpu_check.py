"""Kaggle GPU gate: prove that both GPUs are actually used before spending quota.

Runs the real trainer on a synthetic corpus, single-GPU and DDP, at 512 and 2048,
and writes /kaggle/working/gpu_check.json. Exits non-zero when the second GPU is
missing or the DDP speedup is not close to 2x.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

# ``python kaggle/gpu_check.py`` puts kaggle/ on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = "/kaggle/working"
REPO = os.path.join(ROOT, "rapport-decision")
CORPUS = os.path.join(ROOT, "bench_corpus")
TOK = os.path.join(CORPUS, "tokenizer")
OUT = os.path.join(ROOT, "gpu_check.json")


def sh(
    cmd: list[str], cwd: str | None = None, env: dict | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)


def make_corpus() -> int:
    import numpy as np

    os.makedirs(os.path.join(CORPUS, "shards"), exist_ok=True)
    rng = np.random.default_rng(0)
    lengths = [512, 900, 150, 1200, 64, 2000, 40, 1024] * 700  # ~4.1M tokens

    from src.v2.tokenizer import train_tokenizer

    texts = [
        f"document {i} talks about item {i % 97} and the cost of change number {i % 31}"
        for i in range(20000)
    ]
    tok = train_tokenizer(texts, TOK, vocab_size=8192)
    vocab = tok.vocab_size
    docs = [rng.integers(16, vocab, size=int(n), dtype=np.uint16) for n in lengths]
    stream = np.concatenate(docs)
    np.save(os.path.join(CORPUS, "shards", "docs_00000.npy"), np.cumsum([len(d) for d in docs]))
    stream.tofile(os.path.join(CORPUS, "shards", "tokens_00000.bin"))
    manifest = {
        "finished": True,
        "tokens": int(stream.size),
        "docs": len(docs),
        "shards": [
            {
                "file": "tokens_00000.bin",
                "offsets": "docs_00000.npy",
                "tokens": int(stream.size),
                "docs": len(docs),
            }
        ],
    }
    with open(os.path.join(CORPUS, "manifest.json"), "w") as handle:
        json.dump(manifest, handle)
    return int(stream.size)


def bench(mode: str, seq: int, steps: int, batch: int) -> dict:
    out = os.path.join(ROOT, f"bench_{mode}_{seq}.pt")
    log = os.path.join(ROOT, f"bench_{mode}_{seq}.log")
    common = [
        "--tokens-dir",
        CORPUS,
        "--tokenizer",
        TOK,
        "--out",
        out,
        "--steps",
        str(steps),
        "--batch",
        str(batch),
        "--accum",
        "1",
        "--seq-plan",
        f"{seq}:1.0",
        "--dev-permille",
        "200",
        "--dev-docs",
        "64",
        "--eval-every",
        "100000",
        "--save-every",
        "100000",
        "--log-every",
        "1",
        "--dtype",
        "float16",
    ]
    if mode == "ddp":
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            "scripts/v2/pretrain_mlm.py",
            "--ddp",
            *common,
        ]
    else:
        cmd = [sys.executable, "-m", "scripts.v2.pretrain_mlm", *common]
    with open(log, "w") as handle:
        proc = subprocess.run(cmd, cwd=REPO, text=True, stdout=handle, stderr=subprocess.STDOUT)
    text = open(log).read()
    rates = [int(m.group(1)) for m in re.finditer(r"step \d+/\d+ .*?tok/s (\d+)", text)]
    vram = [float(m.group(1)) for m in re.finditer(r"peak_vram_gb=([\d.]+)", text)]
    return {
        "mode": mode,
        "seq": seq,
        "batch": batch,
        "returncode": proc.returncode,
        "tok_per_s": round(sum(rates) / len(rates)) if rates else 0,
        "peak_vram_gb": vram[-1] if vram else None,
        "steps_logged": len(rates),
        "tail": text[-1200:] if proc.returncode else "",
    }


def main() -> None:
    report: dict = {"stage": "start"}
    try:
        run(report)
    except Exception as error:  # noqa: BLE001 - a failed gate must still leave a report
        import traceback

        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()[-2000:]
        with open(OUT, "w") as handle:
            json.dump(report, handle, indent=2)
        print(report["traceback"], flush=True)
        raise SystemExit(1) from error


def run(report: dict) -> None:
    import torch

    report.update({"torch": torch.__version__, "cuda": torch.cuda.is_available()})
    if torch.cuda.is_available():
        report["device_count"] = torch.cuda.device_count()
        report["devices"] = [
            {
                "name": torch.cuda.get_device_name(i),
                "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
            }
            for i in range(torch.cuda.device_count())
        ]
    else:
        report["device_count"] = 0
    print(json.dumps(report, indent=2), flush=True)
    with open(OUT, "w") as handle:
        json.dump(report, handle, indent=2)
    tokens = make_corpus()
    print(f"[gate] synthetic corpus tokens={tokens}", flush=True)

    results = []
    for seq in (512, 2048):
        for mode in ("single", "ddp"):
            result = bench(mode, seq, steps=12, batch=8)
            print(json.dumps(result, indent=2), flush=True)
            results.append(result)
    report["results"] = results

    def rate(mode: str, seq: int) -> int:
        for item in results:
            if item["mode"] == mode and item["seq"] == seq:
                return item["tok_per_s"]
        return 0

    speedups = {}
    for seq in (512, 2048):
        single, ddp = rate("single", seq), rate("ddp", seq)
        speedups[str(seq)] = round(ddp / single, 3) if single else 0.0
    report["speedups"] = speedups
    report["ok"] = (
        report["device_count"] >= 2
        and all(item["returncode"] == 0 for item in results)
        and all(value >= 1.5 for value in speedups.values())
    )
    with open(OUT, "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"speedups": speedups, "ok": report["ok"]}, indent=2), flush=True)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
