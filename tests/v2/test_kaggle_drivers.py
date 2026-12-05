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
