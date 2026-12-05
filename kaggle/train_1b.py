"""Kaggle 1B pretraining driver.

One kernel does everything so a 12-hour session is used, not wasted:

1. download the 1B corpus from Drive and verify SHA-256;
2. preflight (tokenizer, corpus, model, MLM step);
3. GPU gate: exercises both T4s (DDP) against a single GPU at 512 and 2048 and
   refuses to train unless the second GPU is real and gives a speedup;
4. derive the token budget from the *measured* throughput so the run finishes
   inside the session (never times out mid-step);
5. train, checkpoint every 250 steps plus a 300M-token gate checkpoint;
6. package the checkpoints and a summary JSON for download.

It is launched by the kernel bootstrap and runs server-side: the user's machine
can be off.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/kaggle/working"
CORPUS = os.environ.get("RAPPORT_CORPUS_DIR") or os.path.join(WORK, "rapport_corpus_1b")
RUN = os.path.join(WORK, "runs_v3")
CKPT = os.path.join(WORK, "checkpoints")
SUMMARY = os.path.join(WORK, "SUMMARY.json")
LOG = os.path.join(WORK, "run.log")
INPUT = "/kaggle/input"

CORPUS_URL = "https://drive.google.com/drive/folders/1lXzHGzlXvjsAl-kQ_Gk6EvvSL7GBypXq"
# Individual ids from the shared folder: the manifest first tells us exactly
# which shards must exist, so the 2 GB download can be verified and resumed
# file-by-file instead of relying on one folder scrape.
DRIVE_FILES = {
    "manifest.json": "15atbtI5JwLI8TAgpbt7VokZoVUC5LZCm",
    "SHA256SUMS": "1zGMytKL__DTBV0V8JhQ0UzQTbVVjGlf9",
}
DRIVE_FOLDERS = {
    "shards": "1Jtt76J3IyUi1CJj_m0v28Kmnj8dGJmUq",
    "input": "1mTKrGz-yqHUzmjBAKuhLIFbuc-wNAowT",
}
# Kaggle allows 12 h; an interactive session can be shorter, so the launcher can
# pass RAPPORT_SESSION_LIMIT (e.g. 32400 for a 9 h interactive window).
SESSION_LIMIT = int(os.environ.get("RAPPORT_SESSION_LIMIT", "43200"))
# Planning knobs: a resumed run must keep the original schedule (same total
# steps), and the gate rate is optimistic, so a safety factor is applied.
RESUME_PATH = os.environ.get("RAPPORT_RESUME", "")
TOKENS_TARGET = int(os.environ.get("RAPPORT_TOKENS_TARGET", "1000000000"))
SPEED_FACTOR = float(os.environ.get("RAPPORT_SPEED_FACTOR", "0.8"))
MARGIN = 1_800  # leave time to package and finish cleanly

STATE: dict = {"stage": "start", "started": time.time()}


def log(message: str) -> None:
    line = f"[driver] {message}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def run(
    cmd: list[str], cwd: str | None = None, timeout: int | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)


def write_summary() -> None:
    try:
        os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
        with open(SUMMARY, "w") as handle:
            json.dump(STATE, handle, indent=2)
    except OSError:
        pass


def locate_corpus_input(root: str = INPUT) -> str | None:
    """Find an attached corpus dataset under /kaggle/input.

    Uploading the corpus once as a private Kaggle Dataset removes the 2 GB Drive
    download (and its rate limits) from every future session. Accepts either an
    extracted folder or a zip.
    """
    for directory, dirs, files in os.walk(root):
        if "manifest.json" in files and "shards" in dirs:
            return directory
    for directory, _, files in os.walk(root):
        for name in files:
            if not name.lower().endswith(".zip"):
                continue
            target = os.path.join(WORK, "corpus_from_zip")
            try:
                shutil.unpack_archive(os.path.join(directory, name), target)
            except Exception as error:  # noqa: BLE001
                log(f"could not extract {name}: {error!r}")
                continue
            for inside, dirs, files in os.walk(target):
                if "manifest.json" in files and "shards" in dirs:
                    return inside
    return None


def _place(name: str) -> str | None:
    """Find a downloaded file anywhere under CORPUS and return its path."""
    for root, _, files in os.walk(CORPUS):
        if name in files:
            return os.path.join(root, name)
    return None


def _gdown_file(file_id: str, target: str) -> bool:
    import gdown

    os.makedirs(os.path.dirname(target), exist_ok=True)
    for attempt in range(1, 6):
        try:
            gdown.download(id=file_id, output=target, quiet=True, resume=True)
        except Exception as error:  # noqa: BLE001 - retried below
            log(f"file {os.path.basename(target)} attempt {attempt}: {error!r}")
        if os.path.isfile(target) and os.path.getsize(target) > 0:
            return True
        time.sleep(5 * attempt)
    return False


def _gdown_folder(folder_id: str) -> None:
    import gdown

    for attempt in range(1, 6):
        try:
            gdown.download_folder(
                url=f"https://drive.google.com/drive/folders/{folder_id}",
                output=CORPUS,
                quiet=True,
                use_cookies=False,
                remaining_ok=True,
            )
        except Exception as error:  # noqa: BLE001 - retried below
            log(f"folder {folder_id} attempt {attempt}: {error!r}")
        time.sleep(10 * attempt)


def download_corpus() -> None:
    STATE["stage"] = "download"
    write_summary()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    os.makedirs(os.path.join(CORPUS, "shards"), exist_ok=True)
    os.makedirs(os.path.join(CORPUS, "input", "tokenizer"), exist_ok=True)

    manifest_path = os.path.join(CORPUS, "manifest.json")
    if not os.path.isfile(manifest_path):
        log("manifest first")
        if not _gdown_file(DRIVE_FILES["manifest.json"], manifest_path):
            raise RuntimeError("could not download manifest.json")
    manifest = json.load(open(manifest_path))
    # The manifest names every shard and offsets file; only those are required.
    expected = []
    for shard in manifest.get("shards", []):
        expected.extend([shard["file"], shard["offsets"]])
    missing = [name for name in expected if not _place(name)]
    log(f"corpus files present={len(expected) - len(missing)}/{len(expected)}")
    if missing:
        _gdown_folder(DRIVE_FOLDERS["shards"])
        for name in expected:
            found = _place(name)
            if found and os.path.abspath(found) != os.path.abspath(
                os.path.join(CORPUS, "shards", name)
            ):
                shutil.move(found, os.path.join(CORPUS, "shards", name))
        missing = [
            name for name in expected if not os.path.isfile(os.path.join(CORPUS, "shards", name))
        ]
        if missing:
            raise RuntimeError(f"{len(missing)} shard files missing after download: {missing[:4]}")

    tokenizer_file = os.path.join(CORPUS, "input", "tokenizer", "tokenizer.json")
    if not os.path.isfile(tokenizer_file):
        _gdown_folder(DRIVE_FOLDERS["input"])
        found = _place("tokenizer.json")
        if found:
            shutil.copy2(found, tokenizer_file)
        for meta in ("tokenizer_meta.json",):
            found_meta = _place(meta)
            if found_meta:
                shutil.copy2(found_meta, os.path.join(CORPUS, "input", "tokenizer", meta))
    if not os.path.isfile(tokenizer_file):
        raise RuntimeError("tokenizer.json missing after download")

    sums = os.path.join(CORPUS, "SHA256SUMS")
    if not os.path.isfile(sums):
        _gdown_file(DRIVE_FILES["SHA256SUMS"], sums)
    log("corpus download complete")


def localize_corpus(path: str) -> str:
    """Copy the corpus off /kaggle/input before training.

    Random memmap reads against the read-only dataset mount are much slower than
    local disk; a 2 GB copy takes ~30 s and removed the 3x throughput gap seen
    between a local benchmark and the real run.
    """
    if not path.startswith("/kaggle/input"):
        return path
    target = os.path.join(WORK, "corpus_local")
    if os.path.isfile(os.path.join(target, "manifest.json")):
        return target
    log("copying corpus from /kaggle/input to local disk")
    shutil.copytree(path, target)
    log(f"local corpus at {target}")
    return target


def verify_corpus() -> None:
    STATE["stage"] = "verify"
    write_summary()
    manifest = json.load(open(os.path.join(CORPUS, "manifest.json")))
    shards = manifest.get("shards", [])
    missing = [
        s["file"] for s in shards if not os.path.isfile(os.path.join(CORPUS, "shards", s["file"]))
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} shard files missing, e.g. {missing[:3]}")
    sums = os.path.join(CORPUS, "SHA256SUMS")
    if os.path.isfile(sums):
        proc = run(["sha256sum", "-c", "SHA256SUMS"], cwd=CORPUS, timeout=1200)
        if proc.returncode != 0:
            raise RuntimeError(f"SHA256SUMS mismatch: {proc.stdout[-800:]}{proc.stderr[-400:]}")
        log("sha256 verified")
    STATE["corpus"] = {
        "tokens": manifest.get("tokens"),
        "docs": manifest.get("docs"),
        "shards": len(shards),
    }
    log(f"corpus ok: {STATE['corpus']}")


def preflight() -> None:
    STATE["stage"] = "preflight"
    write_summary()
    proc = run(
        [sys.executable, "-m", "scripts.v2.preflight", "--corpus-dir", CORPUS, "--sft-dir", ""],
        cwd=REPO,
        timeout=1200,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"preflight failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-800:]}")
    log("preflight passed")


def _rates(text: str) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r"step \d+/\d+ .*?tok/s (\d+)", text)]


def bench(mode: str, seq: int, steps: int, batch: int) -> dict:
    out = os.path.join(WORK, f"gate_{mode}_{seq}.pt")
    common = [
        "--tokens-dir",
        CORPUS,
        "--tokenizer",
        os.path.join(CORPUS, "input", "tokenizer"),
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
        "15",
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
    proc = run(cmd, cwd=REPO, timeout=1800)
    if os.path.isfile(out):
        os.remove(out)  # a 600 MB gate checkpoint must not fill /kaggle/working
    text = (proc.stdout or "") + (proc.stderr or "")
    rates = _rates(text)
    vram = [float(m.group(1)) for m in re.finditer(r"peak_vram_gb=([\d.]+)", text)]
    return {
        "mode": mode,
        "seq": seq,
        "batch": batch,
        "returncode": proc.returncode,
        "tok_per_s": round(sum(rates) / len(rates)) if rates else 0,
        "peak_vram_gb": vram[-1] if vram else None,
        "tail": text[-800:] if proc.returncode else "",
    }


def gate() -> dict:
    STATE["stage"] = "gate"
    write_summary()
    results = []
    for seq in (512, 2048):
        for mode in ("single", "ddp"):
            result = bench(mode, seq, steps=6, batch=8)
            log(json.dumps({k: result[k] for k in ("mode", "seq", "tok_per_s", "returncode")}))
            results.append(result)
    speedups = {}
    for seq in (512, 2048):
        single = next(
            (r["tok_per_s"] for r in results if r["mode"] == "single" and r["seq"] == seq), 0
        )
        ddp = next((r["tok_per_s"] for r in results if r["mode"] == "ddp" and r["seq"] == seq), 0)
        speedups[str(seq)] = round(ddp / single, 3) if single else 0.0
    ok = all(r["returncode"] == 0 for r in results) and all(v >= 1.5 for v in speedups.values())
    STATE["gate"] = {"results": results, "speedups": speedups, "ok": ok}
    write_summary()
    log(f"gate speedups={speedups} ok={ok}")
    if not ok:
        raise RuntimeError("2-GPU gate failed; refusing to spend the session")
    return STATE["gate"]


def plan_budget(gate_result: dict | None) -> dict:
    if gate_result is None:
        # Resuming: the session already proved the GPUs, and the budget is the
        # original schedule. Skip a redundant 5-minute benchmark.
        use_ddp, world, batch, accum = True, 2, 12, 3
        blended = 70_000.0
    else:
        rates = gate_result["results"]
        single = {r["seq"]: r["tok_per_s"] for r in rates if r["mode"] == "single"}
        ddp = {r["seq"]: r["tok_per_s"] for r in rates if r["mode"] == "ddp"}
        use_ddp = gate_result["ok"]
        chosen = ddp if use_ddp else single
        r512, r2048 = max(1, chosen.get(512, 1)), max(1, chosen.get(2048, 1))
        r1024 = max(1, int((r512 * r2048) ** 0.5))
        weights = {512: 0.35, 1024: 0.25, 2048: 0.40}
        blended = 1.0 / sum(weights[s] / {512: r512, 1024: r1024, 2048: r2048}[s] for s in weights)
        blended *= SPEED_FACTOR
        world = 2 if use_ddp else 1
        batch, accum = (12, 3) if use_ddp else (24, 3)
    elapsed = time.time() - STATE["started"]
    usable = max(3600.0, SESSION_LIMIT - elapsed - MARGIN)
    avg_seq = 0.75 * (0.35 * 512 + 0.25 * 1024 + 0.40 * 2048) + 0.25 * 2048
    tokens_per_step = batch * accum * world * avg_seq
    budget_tokens = (
        TOKENS_TARGET if RESUME_PATH else min(TOKENS_TARGET, int(blended * usable))
    )
    steps = max(1, int(budget_tokens / tokens_per_step))
    plan = {
        "world": world,
        "batch_per_rank": batch,
        "accum": accum,
        "avg_seq": round(avg_seq),
        "tokens_per_step": round(tokens_per_step),
        "blended_tok_per_s": round(blended),
        "usable_seconds": round(usable),
        "budget_tokens": budget_tokens,
        "steps": steps,
        "eta_hours": round(steps * tokens_per_step / blended / 3600, 2),
        "resume": RESUME_PATH or None,
        "speed_factor": SPEED_FACTOR,
    }
    STATE["plan"] = plan
    write_summary()
    log(f"plan={json.dumps(plan)}")
    return plan


def train(plan: dict) -> int:
    STATE["stage"] = "train"
    write_summary()
    cmd = [
        "--tokens-dir",
        CORPUS,
        "--tokenizer",
        os.path.join(CORPUS, "input", "tokenizer"),
        "--out",
        os.path.join(CKPT, "pretrain.pt"),
        "--tokens-target",
        str(plan["budget_tokens"]),
        "--batch",
        str(plan["batch_per_rank"]),
        "--accum",
        str(plan["accum"]),
        "--seq-plan",
        "512:0.35,1024:0.25,2048:0.40",
        "--long-context-frac",
        "0.25",
        "--dtype",
        "float16",
        "--gate-tokens",
        "300000000",
        "--eval-every",
        "500",
        "--eval-batches",
        "16",
        "--save-every",
        "250",
        "--log-every",
        "25",
    ]
    os.makedirs(CKPT, exist_ok=True)
    if RESUME_PATH:
        cmd.extend(["--resume", RESUME_PATH])
    if plan["world"] == 2:
        argv = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            "scripts/v2/pretrain_mlm.py",
            "--ddp",
            *cmd,
        ]
    else:
        argv = [sys.executable, "-m", "scripts.v2.pretrain_mlm", *cmd]
    deadline = STATE["started"] + SESSION_LIMIT - 900
    with open(os.path.join(WORK, "train.log"), "w") as handle:
        proc = subprocess.Popen(argv, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if time.time() > deadline:
                log("deadline reached; terminating trainer so checkpoints can be packaged")
                proc.terminate()
                try:
                    proc.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(15)
    log(f"trainer exit={proc.returncode}")
    STATE["trainer_exit"] = proc.returncode
    return proc.returncode


def package() -> None:
    STATE["stage"] = "package"
    files = (
        sorted(
            (f for f in os.listdir(CKPT) if f.endswith(".pt")),
            key=lambda name: os.path.getmtime(os.path.join(CKPT, name)),
        )
        if os.path.isdir(CKPT)
        else []
    )
    archive = os.path.join(WORK, "rapport_pretrain_artifacts.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
        for name in files:
            bundle.write(os.path.join(CKPT, name), name)
        for extra in ("SUMMARY.json", "train.log"):
            path = os.path.join(WORK, extra)
            if os.path.isfile(path):
                bundle.write(path, extra)
        # Ship the tokenizer with the weights: SFT must use the exact tokenizer
        # the checkpoint was trained with, not whatever it finds later.
        tokenizer_dir = os.path.join(CORPUS, "input", "tokenizer")
        if os.path.isdir(tokenizer_dir):
            for name in sorted(os.listdir(tokenizer_dir)):
                path = os.path.join(tokenizer_dir, name)
                if os.path.isfile(path):
                    bundle.write(path, os.path.join("tokenizer", name))
    STATE["artifacts"] = {
        "checkpoints": files,
        "zip_mb": round(os.path.getsize(archive) / 1e6, 1),
        "latest_mb": round(os.path.getsize(os.path.join(CKPT, files[-1])) / 1e6, 1) if files else 0,
    }
    write_summary()
    log(f"packaged {files} -> {archive} ({STATE['artifacts']['zip_mb']} MB)")


def main() -> None:
    global CORPUS
    try:
        attached = os.environ.get("RAPPORT_CORPUS_DIR") or locate_corpus_input()
        if attached:
            CORPUS = localize_corpus(attached)
            log(f"using corpus at {CORPUS}")
        else:
            log("no attached corpus found; falling back to the Drive download")
            download_corpus()
        verify_corpus()
        preflight()
        plan = plan_budget(None if RESUME_PATH else gate())
        train(plan)
        package()
        STATE["ok"] = True
    except Exception as error:  # noqa: BLE001
        STATE["ok"] = False
        STATE["error"] = repr(error)
        log(f"FAILED at {STATE['stage']}: {error}")
        try:
            package()
        except Exception:  # noqa: BLE001
            pass
        raise SystemExit(1) from error
    finally:
        write_summary()
        if os.path.isdir(WORK):
            for name in (
                "gate_single_512.pt",
                "gate_single_2048.pt",
                "gate_ddp_512.pt",
                "gate_ddp_2048.pt",
            ):
                path = os.path.join(WORK, name)
                if os.path.isfile(path):
                    os.remove(path)
            for name in ("bench_single_512.pt", "bench_single_2048.pt"):
                path = os.path.join(WORK, name)
                if os.path.isfile(path):
                    os.remove(path)


if __name__ == "__main__":
    main()
