from __future__ import annotations

import importlib.util
import os

from src.v2.textsim import word_ngrams


def _load(name: str):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "kaggle", name)
    spec = importlib.util.spec_from_file_location(f"kaggle_{name[:-3]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_budget_fits_the_session_and_caps_at_one_billion():
    driver = _load("train_1b.py")
    driver.SESSION_LIMIT = 43_200
    driver.MARGIN = 1_800
    driver.STATE["started"] = 0.0
    gate = {
        "ok": True,
        "results": [
            {"mode": "single", "seq": 512, "tok_per_s": 30_000, "returncode": 0},
            {"mode": "single", "seq": 2048, "tok_per_s": 40_000, "returncode": 0},
            {"mode": "ddp", "seq": 512, "tok_per_s": 60_000, "returncode": 0},
            {"mode": "ddp", "seq": 2048, "tok_per_s": 90_000, "returncode": 0},
        ],
    }
    # start the clock at "now" so usable time is the full window
    import time

    driver.STATE["started"] = time.time()
    plan = driver.plan_budget(gate)
    assert plan["world"] == 2
    assert plan["batch_per_rank"] == 12 and plan["accum"] == 3
    assert plan["budget_tokens"] <= 1_000_000_000
    assert plan["eta_hours"] < 12
    assert plan["steps"] > 0


def test_plan_budget_falls_back_to_one_gpu():
    driver = _load("train_1b.py")
    import time

    driver.STATE["started"] = time.time()
    gate = {
        "ok": False,
        "results": [
            {"mode": "single", "seq": 512, "tok_per_s": 25_000, "returncode": 0},
            {"mode": "single", "seq": 2048, "tok_per_s": 30_000, "returncode": 0},
        ],
    }
    plan = driver.plan_budget(gate)
    assert plan["world"] == 1
    assert plan["batch_per_rank"] == 24
    assert plan["eta_hours"] < 12


def test_driver_token_rate_parser():
    driver = _load("train_1b.py")
    log = (
        "[pretrain] step 1/50 lr 1e-06 seq 512 loss 9.7 gn 5.1 tok/s 12345\n"
        "[pretrain] step 2/50 lr 2e-06 seq 2048 loss 9.6 gn 5.0 tok/s 23456\n"
    )
    assert driver._rates(log) == [12345, 23456]
    assert driver._rates("nothing here") == []


def test_sft_driver_finds_nothing_when_input_is_empty(tmp_path, monkeypatch):
    driver = _load("train_sft.py")
    monkeypatch.setattr(driver, "INPUT", str(tmp_path))
    assert driver.find_file("pretrain-best.pt") is None
    assert driver.find_sft_dir() is None
    import pytest

    with pytest.raises(RuntimeError):
        driver.ensure_pretrained()


def test_word_ngrams_still_used_for_split_checks():
    # Guard the decontamination primitive the Kaggle drivers rely on indirectly.
    assert word_ngrams("a b c d e f g h i j k l m n o", 13)
    assert not word_ngrams("too short", 13)


def test_locate_corpus_input_finds_an_extracted_dataset(tmp_path):
    import json

    driver = _load("train_1b.py")
    root = tmp_path / "input" / "rapport-corpus-1b"
    (root / "shards").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"finished": True, "shards": []}))
    assert driver.locate_corpus_input(str(tmp_path / "input")) == str(root)


def test_locate_corpus_input_unzips_a_dataset(tmp_path):
    import json
    import zipfile

    driver = _load("train_1b.py")
    source = tmp_path / "payload"
    (source / "shards").mkdir(parents=True)
    (source / "shards" / "tokens_00000.bin").write_bytes(b"\x01\x02")
    (source / "manifest.json").write_text(json.dumps({"finished": True, "shards": []}))
    archive = tmp_path / "input" / "corpus.zip"
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in source.rglob("*"):
            if path.is_file():
                zipped.write(path, path.relative_to(source))
    driver.WORK = str(tmp_path / "work")
    found = driver.locate_corpus_input(str(tmp_path / "input"))
    assert found and os.path.isfile(os.path.join(found, "manifest.json"))


def test_sft_driver_builds_a_two_gpu_checkpointed_command():
    # This is the regression that caused three identical 14.5 GB OOMs: the
    # launcher silently kept using one GPU with batch 16 and no checkpointing.
    driver = _load("train_sft.py")
    common = dict(
        python="py", sft_dir="/d", tokenizer="/t", checkpoint="/c", out="/o",
        epochs=3, accum=4, eval_every=1000, grad_checkpoint=False, scoring_batch=8,
    )
    two = driver.build_train_command(
        world=2, per_rank=8, log_dir="/logs", **common
    )
    joined = " ".join(two)
    assert "torch.distributed.run" in joined
    assert "--nproc_per_node=2" in joined and "--ddp" in two
    assert "--tee 3" in joined and "--log-dir /logs" in joined
    # DDP + checkpointing + find_unused_parameters conflicts, so the 2-GPU
    # command must NOT enable checkpointing; batch 8/rank fits without it.
    assert "--grad-checkpoint" not in two
    assert two[two.index("--batch") + 1] == "8"
    assert two[two.index("--scoring-batch") + 1] == "8"

    one = driver.build_train_command(
        world=1, per_rank=16, **{**common, "grad_checkpoint": True}
    )
    single = " ".join(one)
    assert "torch.distributed.run" not in single and "--ddp" not in one
    assert one[one.index("--batch") + 1] == "16"
    # checkpointing is required on one GPU too, or 16 x 2048 OOMs again
    assert "--grad-checkpoint" in one


def test_sft_driver_run_helper_accepts_env():
    # A test for the exact failure that stopped the 2-GPU run: the helper was
    # called with env= but did not accept it.
    import sys

    driver = _load("train_sft.py")
    proc = driver.run(
        [sys.executable, "-c", "import os;print(os.environ.get('RAPPORT_PROBE'))"],
        env={**os.environ, "RAPPORT_PROBE": "1"},
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "1"
