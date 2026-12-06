"""Kaggle SFT driver: pretrained checkpoint -> fine-tune -> evaluate -> bundle.

Runs after the 1B pretraining kernel. It looks for, in order:

* the pretrained checkpoint in ``/kaggle/input`` (the pretrain kernel output,
  attached as a data source, possibly inside the artifacts zip);
* the SFT corpus in ``/kaggle/input`` (a private dataset upload of ``data/v3``);
  if absent it rebuilds it from the permissive sources over the network;
* the tokenizer in the corpus or the pretraining corpus folder.

Then it fine-tunes, evaluates on the real held-out split, exports a verified
bundle, and packages everything.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/kaggle/working"
RUN = os.path.join(WORK, "runs_sft")
SUMMARY = os.path.join(WORK, "SFT_SUMMARY.json")
LOG = os.path.join(WORK, "sft_driver.log")
INPUT = "/kaggle/input"
INPUT_FOLDER_ID = "1mTKrGz-yqHUzmjBAKuhLIFbuc-wNAowT"  # corpus input/ (tokenizer)

STATE: dict = {"started": time.time(), "stage": "start"}

# A stale checkout silently OOMed twice: the run must prove it has the fixes.
REQUIRED_MARKERS = {
    "src/v2/model.py": "gradient_checkpointing",
    "scripts/v2/train_sft.py": "--grad-checkpoint",
    "src/v2/data.py": "batch_sizes",
}


def verify_code() -> dict:
    missing = []
    for relative, marker in REQUIRED_MARKERS.items():
        path = os.path.join(REPO, relative)
        if not os.path.isfile(path) or marker not in open(path, encoding="utf-8").read():
            missing.append(f"{relative}:{marker}")
    if missing:
        raise RuntimeError(
            "stale checkout, missing " + ", ".join(missing) + "; run git reset --hard origin/main"
        )
    commit = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "commit": commit,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


def log(message: str) -> None:
    line = f"[sft] {message}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def write_summary() -> None:
    try:
        os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
        with open(SUMMARY, "w") as handle:
            json.dump(STATE, handle, indent=2)
    except OSError:
        pass


def run(
    cmd: list[str],
    cwd: str | None = None,
    timeout: int | None = None,
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout, env=env)


def find_file(name: str, root: str = INPUT) -> str | None:
    for directory, _, files in os.walk(root):
        if name in files:
            return os.path.join(directory, name)
    return None


def find_sft_dir() -> str | None:
    for directory, _, files in os.walk(INPUT):
        if {"train.parquet", "dev.parquet", "test.parquet"} <= set(files):
            return directory
    return None


def ensure_pretrained() -> str:
    # Same session as the pretraining run: the checkpoints are already local.
    for candidate in (
        os.path.join(WORK, "checkpoints", "pretrain-best.pt"),
        os.path.join(WORK, "checkpoints", "pretrain.pt"),
    ):
        if os.path.isfile(candidate):
            log(f"pretrained checkpoint (this session): {candidate}")
            return candidate
    path = find_file("pretrain-best.pt") or find_file("pretrain.pt")
    if path:
        log(f"pretrained checkpoint: {path}")
        return path
    for directory, _, files in os.walk(INPUT):
        for name in files:
            if not name.endswith(".zip"):
                continue
            archive = os.path.join(directory, name)
            with zipfile.ZipFile(archive) as bundle:
                candidates = [n for n in bundle.namelist() if n.endswith("pretrain-best.pt")]
                candidates += [n for n in bundle.namelist() if n.endswith("pretrain.pt")]
                if candidates:
                    out = os.path.join(WORK, "pretrain")
                    bundle.extract(candidates[0], out)
                    path = os.path.join(out, candidates[0])
                    log(f"extracted {candidates[0]} from {archive}")
                    return path
    raise RuntimeError(
        "no pretrained checkpoint in /kaggle/input; attach the pretrain kernel "
        "output or upload pretrain-best.pt as a dataset"
    )


def ensure_tokenizer(sft_dir: str) -> str:
    for candidate in (
        os.path.join(sft_dir, "tokenizer"),
        os.path.join(WORK, "tokenizer"),
        # the pretraining session copied the corpus here, tokenizer included
        os.path.join(WORK, "corpus_local", "input", "tokenizer"),
    ):
        if os.path.isfile(os.path.join(candidate, "tokenizer.json")):
            return candidate
    found = find_file("tokenizer.json", INPUT)
    if found:
        target = os.path.join(WORK, "tokenizer")
        os.makedirs(target, exist_ok=True)
        shutil.copy2(found, os.path.join(target, "tokenizer.json"))
        meta = find_file("tokenizer_meta.json", INPUT)
        if meta:
            shutil.copy2(meta, os.path.join(target, "tokenizer_meta.json"))
        return target
    import gdown

    target = os.path.join(WORK, "tokenizer_src")
    log("downloading tokenizer from the corpus folder")
    gdown.download_folder(
        url=f"https://drive.google.com/drive/folders/{INPUT_FOLDER_ID}",
        output=target,
        quiet=True,
        use_cookies=False,
        remaining_ok=True,
    )
    found = find_file("tokenizer.json", target)
    if not found:
        raise RuntimeError("tokenizer.json unavailable")
    out = os.path.join(WORK, "tokenizer")
    os.makedirs(out, exist_ok=True)
    shutil.copy2(found, os.path.join(out, "tokenizer.json"))
    meta = find_file("tokenizer_meta.json", target)
    if meta:
        shutil.copy2(meta, os.path.join(out, "tokenizer_meta.json"))
    return out


def rebuild_sft() -> str:
    log("no SFT corpus in /kaggle/input; rebuilding from permissive sources")
    run([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    real = os.path.join(REPO, "data", "v2")
    out = os.path.join(REPO, "data", "v3")
    proc = run(
        [
            sys.executable,
            "-m",
            "scripts.v2.build_corpus",
            "--out",
            real,
            "--per-family",
            "40000",
            "--v3",
        ],
        cwd=REPO,
        timeout=10800,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"corpus build failed:\n{proc.stdout[-1500:]}{proc.stderr[-800:]}")
    proc = run(
        [
            sys.executable,
            "-m",
            "scripts.v2.build_distill_corpus",
            "--real-dir",
            real,
            "--out",
            out,
            "--max-share",
            "0.10",
        ],
        cwd=REPO,
        timeout=5400,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"distill build failed:\n{proc.stdout[-1500:]}{proc.stderr[-800:]}")
    return out


def build_train_command(
    *,
    python: str,
    world: int,
    sft_dir: str,
    tokenizer: str,
    checkpoint: str,
    out: str,
    epochs: int,
    accum: int,
    per_rank: int,
    eval_every: int,
    grad_checkpoint: bool,
    scoring_batch: int,
    log_dir: str | None = None,
    smoke_steps: int = 0,
) -> list[str]:
    """Build the SFT argv. Pure so a test can prove DDP/checkpointing are on.

    An earlier version of this driver silently kept launching one GPU with batch
    16 because a string patch did not apply; the function now makes the launcher
    testable.
    """
    common = [
        "--data-dir",
        sft_dir,
        "--tokenizer",
        tokenizer,
        "--init",
        checkpoint,
        "--out",
        out,
        "--epochs",
        str(epochs),
        "--batch",
        str(per_rank),
        "--accum",
        str(accum),
        "--dtype",
        "float16",
        "--family-weights",
        "choice=2.0,scoring=1.5,risk=1.5",
        "--eval-every",
        str(eval_every),
        "--patience",
        "4",
    ]
    if grad_checkpoint:
        common.append("--grad-checkpoint")
    if scoring_batch:
        common.extend(["--scoring-batch", str(scoring_batch)])
    if smoke_steps:
        common.extend(["--smoke-steps", str(smoke_steps)])
    if world > 1:
        launcher = [python, "-m", "torch.distributed.run", "--standalone"]
        if log_dir:
            # Per-rank stdout/stderr files: torchrun otherwise swallows the real
            # traceback and only prints "ChildFailedError".
            launcher.extend(["--tee", "3", "--log-dir", log_dir])
        return [
            *launcher,
            f"--nproc_per_node={world}",
            "scripts/v2/train_sft.py",
            "--ddp",
            *common,
        ]
    return [python, "-m", "scripts.v2.train_sft", *common]


def read_ddp_logs(log_dir: str, limit: int = 4000) -> str:
    """Concatenate the per-rank launcher logs so a failure shows the traceback."""
    chunks: list[str] = []
    if not os.path.isdir(log_dir):
        return "(no per-rank logs)"
    for name in sorted(os.listdir(log_dir)):
        path = os.path.join(log_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        chunks.append(f"== {name} ==\n{text[-limit:]}")
    return "\n".join(chunks)[: 3 * limit] or "(empty logs)"


def main() -> None:
    os.makedirs(RUN, exist_ok=True)
    try:
        STATE["stage"] = "verify"
        write_summary()
        info = verify_code()
        STATE["code"] = info
        log(f"code verified: {info}")
        checkpoint = ensure_pretrained()
        sft_dir = find_sft_dir() or rebuild_sft()
        tokenizer = ensure_tokenizer(sft_dir)
        STATE.update({"checkpoint": checkpoint, "sft_dir": sft_dir, "tokenizer": tokenizer})
        log(f"sft corpus={sft_dir} tokenizer={tokenizer}")

        STATE["stage"] = "train"
        write_summary()
        # A checkpoint from a failed run has a different stream fingerprint
        # (world/batch), which would make train_sft refuse to start.
        if not os.environ.get("RAPPORT_SFT_RESUME"):
            shutil.rmtree(os.path.join(RUN, "sft"), ignore_errors=True)
        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        STATE["gpus"] = gpus
        if gpus < 1:
            raise RuntimeError("no CUDA device visible to the SFT driver")
        world = 2 if gpus >= 2 else 1
        per_rank = int(os.environ.get("RAPPORT_SFT_BATCH", "8" if world == 2 else "16"))
        eval_every = int(os.environ.get("RAPPORT_SFT_EVAL_EVERY", "500"))
        epochs = int(os.environ.get("RAPPORT_SFT_EPOCHS", "3"))
        accum = int(os.environ.get("RAPPORT_SFT_ACCUM", "4"))
        argv = build_train_command(
            python=sys.executable,
            world=world,
            sft_dir=sft_dir,
            tokenizer=tokenizer,
            checkpoint=checkpoint,
            out=os.path.join(RUN, "sft"),
            epochs=epochs,
            accum=accum,
            per_rank=per_rank,
            eval_every=eval_every,
            # Checkpointing is DDP-safe once find_unused_parameters is False and
            # every parameter (biases included) is in the graph; it also keeps
            # 8x2048 well below the limit if SDPA falls back to the math kernel.
            grad_checkpoint=True,
            scoring_batch=int(os.environ.get("RAPPORT_SFT_SCORING_BATCH", "8")),
            log_dir=os.path.join(WORK, "ddp_logs") if world > 1 else None,
        )
        env = {
            **os.environ,
            # fragmentation was part of the OOM; this lets the allocator reuse blocks
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OMP_NUM_THREADS": "1",
        }
        log(
            f"gpus={gpus} world={world} batch/rank={per_rank} "
            f"grad_checkpoint=True argv={' '.join(argv)}"
        )
        if world > 1:
            # 2-step DDP self-test: if this fails, the per-rank launcher logs name
            # the real exception before any GPU time is spent.
            probe = build_train_command(
                python=sys.executable,
                world=world,
                sft_dir=sft_dir,
                tokenizer=tokenizer,
                checkpoint=checkpoint,
                out=os.path.join(RUN, "probe"),
                epochs=1,
                accum=1,
                per_rank=2,
                eval_every=100000,
                grad_checkpoint=False,
                scoring_batch=2,
                log_dir=os.path.join(WORK, "ddp_logs"),
                smoke_steps=2,
            )
            log(f"ddp self-test: {' '.join(probe)}")
            test = run(probe, cwd=REPO, timeout=900, env=env)
            shutil.rmtree(os.path.join(RUN, "probe"), ignore_errors=True)
            if test.returncode != 0:
                log(f"ddp self-test FAILED:\n{read_ddp_logs(os.path.join(WORK, 'ddp_logs'))}")
                STATE["ddp_selftest"] = "failed"
                # Do not abort: run the proven single-GPU path and keep the
                # diagnosis in the log for the next fix.
                world = 1
                per_rank = 16
                argv = build_train_command(
                    python=sys.executable,
                    world=1,
                    sft_dir=sft_dir,
                    tokenizer=tokenizer,
                    checkpoint=checkpoint,
                    out=os.path.join(RUN, "sft"),
                    epochs=epochs,
                    accum=accum,
                    per_rank=per_rank,
                    eval_every=eval_every,
                    grad_checkpoint=True,
                    scoring_batch=int(os.environ.get("RAPPORT_SFT_SCORING_BATCH", "8")),
                )
                log(f"falling back to one GPU: {' '.join(argv)}")
            else:
                STATE["ddp_selftest"] = "passed"
                log("ddp self-test passed")

        started_train = time.time()
        proc = run(argv, cwd=REPO, timeout=21600, env=env)
        # If DDP dies immediately, do not leave the user blocked: retry on one
        # GPU with checkpointing, which is known to fit. Log it loudly.
        if proc.returncode != 0 and world > 1 and time.time() - started_train < 300:
            log("DDP launch failed quickly; falling back to one GPU with checkpointing")
            log(f"ddp rank logs:\n{read_ddp_logs(os.path.join(WORK, 'ddp_logs'))}")
            shutil.rmtree(os.path.join(RUN, "sft"), ignore_errors=True)
            argv = build_train_command(
                python=sys.executable,
                world=1,
                sft_dir=sft_dir,
                tokenizer=tokenizer,
                checkpoint=checkpoint,
                out=os.path.join(RUN, "sft"),
                epochs=epochs,
                accum=accum,
                per_rank=16,
                eval_every=eval_every,
                grad_checkpoint=True,
                scoring_batch=int(os.environ.get("RAPPORT_SFT_SCORING_BATCH", "8")),
            )
            log(f"fallback argv={' '.join(argv)}")
            proc = run(argv, cwd=REPO, timeout=21600, env=env)
            STATE["fallback_single_gpu"] = True
        STATE["train_returncode"] = proc.returncode
        log((proc.stdout or "")[-2000:])
        if proc.returncode != 0:
            raise RuntimeError(
                f"SFT failed (exit {proc.returncode})\n"
                f"STDOUT tail:\n{(proc.stdout or '')[-3000:]}\n"
                f"STDERR tail:\n{(proc.stderr or '')[-3000:]}"
            )

        STATE["stage"] = "evaluate"
        write_summary()
        proc = run(
            [
                sys.executable,
                "-m",
                "scripts.v2.evaluate",
                "--data-dir",
                sft_dir,
                "--tokenizer",
                tokenizer,
                "--checkpoint",
                os.path.join(RUN, "sft", "best.pt"),
                "--out",
                os.path.join(RUN, "report"),
                "--dtype",
                "float16",
            ],
            cwd=REPO,
            timeout=3600,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"evaluate failed:\n{proc.stdout[-1200:]}{proc.stderr[-800:]}")

        STATE["stage"] = "export"
        write_summary()
        bundle = os.path.join(RUN, "bundle")
        proc = run(
            [
                sys.executable,
                "-m",
                "scripts.v2.export",
                "--checkpoint",
                os.path.join(RUN, "sft", "best.pt"),
                "--tokenizer",
                tokenizer,
                "--out",
                bundle,
                "--calibration",
                os.path.join(RUN, "report", "calibration.json"),
            ],
            cwd=REPO,
            timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"export failed:\n{proc.stdout[-1200:]}{proc.stderr[-800:]}")
        proc = run(
            [sys.executable, "-m", "scripts.v2.verify_bundle", "--bundle", bundle],
            cwd=REPO,
            timeout=1800,
        )
        STATE["bundle_verified"] = proc.returncode == 0
        if proc.returncode != 0:
            raise RuntimeError(f"bundle verification failed:\n{proc.stdout[-1200:]}")

        STATE["stage"] = "package"
        write_summary()
        archive = os.path.join(WORK, "rapport_sft_artifacts.zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zipped:
            for name in ("best.pt", "last.pt"):
                path = os.path.join(RUN, "sft", name)
                if os.path.isfile(path):
                    zipped.write(path, os.path.join("sft", name))
            # every evaluation artefact: test report, OOD report, calibration,
            # dev metrics. Losing report.json hides the held-out numbers.
            report_dir = os.path.join(RUN, "report")
            if os.path.isdir(report_dir):
                for name in sorted(os.listdir(report_dir)):
                    path = os.path.join(report_dir, name)
                    if os.path.isfile(path):
                        zipped.write(path, os.path.join("report", name))
            for name in sorted(os.listdir(bundle)):
                path = os.path.join(bundle, name)
                if os.path.isfile(path):
                    zipped.write(path, os.path.join("bundle", name))
            zipped.write(SUMMARY, "SFT_SUMMARY.json")
            zipped.write(LOG, "sft_driver.log")
        STATE["artifacts"] = {"zip_mb": round(os.path.getsize(archive) / 1e6, 1)}
        STATE["ok"] = True
        log(f"packaged -> {archive}")
    except Exception as error:  # noqa: BLE001
        STATE["ok"] = False
        STATE["error"] = repr(error)
        log(f"FAILED at {STATE['stage']}: {error}")
        raise SystemExit(1) from error
    finally:
        write_summary()


if __name__ == "__main__":
    main()
