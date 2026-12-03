from __future__ import annotations

import json
import re
import sys

import pytest

from src.v2 import distill as D
from src.v2.data import validate_corpus_row

REAL_COUNTS = {
    "choice": 27934,
    "preference": 27995,
    "scoring": 12718,
    "probability": 23898,
    "abstention": 27998,
    "risk": 23854,
}


def test_option_carriers_match_the_real_corpus():
    # A distillation row that words its options differently teaches a different
    # decision rule, so the carriers must be identical to the real builder's.
    from scripts.v2.build_corpus import (
        ABSTENTION_OPTIONS as REAL_ABSTRACTION,
    )
    from scripts.v2.build_corpus import (
        PROBABILITY_OPTIONS as REAL_PROBABILITY,
    )

    assert D.PROBABILITY_OPTIONS == REAL_PROBABILITY
    assert D.ABSTENTION_OPTIONS == REAL_ABSTRACTION


def test_generation_is_deterministic_and_hits_the_cap():
    first, report_a = D.generate(REAL_COUNTS, max_share=0.10, seed=7)
    second, report_b = D.generate(REAL_COUNTS, max_share=0.10, seed=7)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert report_a.as_dict() == report_b.as_dict()
    real = sum(REAL_COUNTS.values())
    share = len(first) / (real + len(first))
    assert share == pytest.approx(0.10, abs=0.002)
    assert report_a.final_counts == {
        family: sum(1 for row in first if row["family"] == family)
        for family in report_a.final_counts
    }


def test_never_generates_risk_or_preference():
    rows, _ = D.generate(REAL_COUNTS, max_share=0.05, seed=3)
    families = {row["family"] for row in rows}
    assert "risk" not in families
    assert "preference" not in families
    assert families <= set(D.SUPPORTED_FAMILIES)


def test_every_generated_row_is_valid_and_reverified():
    rows, report = D.generate(REAL_COUNTS, max_share=0.02, seed=11)
    verifiers = {
        "probability": D.verify_probability,
        "abstention": D.verify_abstention,
        "choice": D.verify_choice,
        "scoring": D.verify_scoring,
    }
    for row in rows:
        validate_corpus_row(row)
        assert row["synthetic"] is True
        assert row["split"] == "train"
        assert row["provenance"].startswith(("programmatic:", "teacher"))
        assert verifiers[row["family"]](row), row["id"]
    for family, stats in report.per_generator.items():
        assert stats["rejected_verify"] == 0, family


def test_probability_polarity_is_supported_first():
    supported = D.make_row(
        "probability",
        "Claim: the sum of 2 and 3 is exactly 5.\nEvidence: 2 + 3 = 5.",
        list(D.PROBABILITY_OPTIONS),
        {"gold": 0},
        generator="test",
        verified_by="test",
    )
    contradicted = D.make_row(
        "probability",
        "Claim: the sum of 2 and 3 is exactly 6.\nEvidence: 2 + 3 = 5.",
        list(D.PROBABILITY_OPTIONS),
        {"gold": 1},
        generator="test",
        verified_by="test",
    )
    assert supported is not None and D.verify_probability(supported)
    assert contradicted is not None and D.verify_probability(contradicted)
    # The inverted polarity must be rejected, not silently accepted.
    inverted = dict(supported, labels={"gold": 1})
    assert not D.verify_probability(inverted)


def test_abstention_polarity_follows_the_decisive_fact():
    sufficient = D.make_row(
        "abstention",
        "Context: Lisbon is the capital of Portugal. The city lies on the Tagus.\n\n"
        "Question: Which country is Lisbon the capital of?",
        list(D.ABSTENTION_OPTIONS),
        {"gold": 0},
        generator="test",
        verified_by="test",
    )
    insufficient = D.make_row(
        "abstention",
        "Context: The city lies on the Tagus estuary and has a long history.\n\n"
        "Question: Which country is Lisbon the capital of?",
        list(D.ABSTENTION_OPTIONS),
        {"gold": 1},
        generator="test",
        verified_by="test",
    )
    assert sufficient is not None and D.verify_abstention(sufficient)
    assert insufficient is not None and D.verify_abstention(insufficient)
    assert not D.verify_abstention(dict(insufficient, labels={"gold": 0}))


def test_scoring_labels_are_exact_rubric_fractions():
    rows, _ = D.generate(REAL_COUNTS, max_share=0.01, seed=5)
    scoring = [row for row in rows if row["family"] == "scoring"]
    assert scoring
    for row in scoring:
        points = [line[2:] for line in row["state"].splitlines() if line.startswith("- ")]
        assert len(points) == 3
        for option, score in zip(row["options"], row["labels"]["scores"]):
            sentences = re.split(r"(?<=[.!?])\s+", option)
            present = sum(
                1
                for point in points
                if any(D._affirmative(sentence, point) for sentence in sentences)
            )
            assert score == pytest.approx(present / 3.0)


def test_shared_carriers_are_not_contamination():
    synthetic = D.make_row(
        "probability",
        "Claim: the sum of 4 and 5 is 9.\nEvidence: 4 + 5 = 9.",
        list(D.PROBABILITY_OPTIONS),
        {"gold": 0},
        generator="test",
        verified_by="test",
    )
    reference = [
        {
            "family": "probability",
            "state": "A completely different claim about a river in Brazil.",
            "options": list(D.PROBABILITY_OPTIONS),
        }
    ]
    kept, dropped = D.decontaminate([synthetic], reference)
    assert dropped == 0 and len(kept) == 1


def test_real_contamination_is_dropped():
    phrase = "the committee reviewed the proposal and rejected it after a long debate"
    state = " ".join([phrase] * 3)
    synthetic = D.make_row(
        "probability",
        state,
        list(D.PROBABILITY_OPTIONS),
        {"gold": 0},
        generator="test",
        verified_by="test",
    )
    reference = [{"family": "choice", "state": state, "options": ["a", "b"]}]
    kept, dropped = D.decontaminate([synthetic], reference)
    assert dropped == 1 and not kept


def test_teacher_ingest_refuses_risk_and_disagreement():
    good = {
        "family": "choice",
        "goal": "Select the correct answer.",
        "state": "Which number is even?",
        "options": ["3", "4"],
        "labels": {"gold": 1},
        "teacher_probs": [0.1, 0.9],
    }
    risk = {
        "family": "risk",
        "goal": "Flag every harm category present.",
        "state": "text",
        "options": list(__import__("src.v2.config", fromlist=["RISK_CATEGORIES"]).RISK_CATEGORIES),
        "labels": {"risk": [0] * 8},
    }
    disagreeing = dict(good, teacher_probs=[0.9, 0.1])
    rows, stats = D.ingest_teacher([good, risk, disagreeing])
    assert [row["state"] for row in rows] == ["Which number is even?"]
    assert stats["forbidden_family"] == 1
    assert stats["disagreement"] == 1
    assert rows[0]["provenance"] == "teacher"
    assert rows[0]["verified_by"] == "teacher:agreement"
    unchecked, _ = D.ingest_teacher([{k: v for k, v in good.items() if k != "teacher_probs"}])
    assert unchecked[0]["verified_by"] == "teacher:label_only"


def test_plan_budget_respects_both_caps():
    plan = D.plan_budget(REAL_COUNTS, max_share=0.10, max_family_share=0.20)
    real = sum(REAL_COUNTS.values())
    synthetic = sum(plan.values())
    assert synthetic / (real + synthetic) == pytest.approx(0.10, abs=0.001)
    for family, count in plan.items():
        assert count / (REAL_COUNTS[family] + count) <= 0.20 + 1e-9
    # Scoring is the smallest real family and must not be flooded.
    assert plan["scoring"] < plan["choice"]


def test_zero_share_means_no_rows():
    rows, report = D.generate(REAL_COUNTS, max_share=0.0, seed=1)
    assert rows == []
    assert report.plan == {}


def test_build_cli_repairs_polarity_and_keeps_eval_real(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.v2 import build_distill_corpus as builder

    real_dir = tmp_path / "real"
    out_dir = tmp_path / "out"
    real_dir.mkdir()
    rows = []
    for index in range(6):
        family = ["choice", "probability", "abstention", "scoring"][index % 4]
        options = (
            list(D.PROBABILITY_OPTIONS)
            if family == "probability"
            else list(D.ABSTENTION_OPTIONS)
            if family == "abstention"
            else ["3", "4"]
            if family == "choice"
            else ["short", "long"]
        )
        labels = {"scores": [0.2, 0.8]} if family == "scoring" else {"gold": 1}
        rows.append(
            {
                "id": f"real-{index}",
                "family": family,
                "goal": "goal",
                "state": f"real state {index}",
                "options": options,
                "labels": labels,
                "source": "test",
                "license": "MIT",
                "group": f"g{index}",
                "split": "train",
            }
        )
    for split in builder.SPLITS:
        members = rows if split == "train" else rows[:1]
        pq.write_table(pa.Table.from_pylist(members), real_dir / f"{split}.parquet")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_distill_corpus",
            "--real-dir",
            str(real_dir),
            "--out",
            str(out_dir),
            "--max-share",
            "0.25",
            "--max-family-share",
            "0.9",
            "--seed",
            "1",
        ],
    )
    builder.main()

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["label_fixes"]["probability_polarity_v1"]["rows"] == 2
    assert manifest["distill"]["policy"]["synthetic_risk_rows"] == 0
    assert manifest["eval_splits_have_no_synthetic_rows"] is True
    train = pq.read_table(out_dir / "train.parquet").to_pylist()
    synthetic = [row for row in train if row.get("synthetic")]
    assert synthetic, "expected at least one distillation row"
    for split in builder.SPLITS[1:]:
        members = pq.read_table(out_dir / f"{split}.parquet").to_pylist()
        assert all(not row.get("synthetic") for row in members)
    # The repair is a real flip, and it is recorded per row.
    repaired = [row for row in train if row.get("label_fix") == "probability_polarity_v1"]
    assert repaired and all(row["labels"]["gold"] == 0 for row in repaired)


def test_generation_reaches_the_exact_budget():
    rows, report = D.generate(REAL_COUNTS, max_share=0.10, seed=5)
    assert len(rows) == sum(report.plan.values())
    assert report.final_counts == {
        family: sum(1 for row in rows if row["family"] == family) for family in report.final_counts
    }


def test_shortcut_rules_do_not_solve_the_generated_families():
    rows, report = D.generate(REAL_COUNTS, max_share=0.05, seed=9)
    audit = report.shortcut_audit["rules"]
    # "the evidence contains a multiplication sign" used to predict the label
    # perfectly. It must now be at chance.
    assert audit["probability_evidence_marker"]["accuracy"] < 0.6
    # "any capital sentence means answerable" must fail on the wrong-entity rows.
    assert audit["abstention_any_capital_sentence"]["accuracy"] < 0.85
    # Substring counting must be useless once options contain negated mentions.
    assert audit["scoring_count_any_mention"]["mislabel_rate"] > 0.9
    # "Count how often the context repeats the city name" used to predict the
    # label perfectly. The mention count is now held constant across cases.
    assert 0.4 <= audit["abstention_city_mention_count"]["accuracy"] <= 0.6
    # The unique +-1 option pair must not always contain the gold.
    assert 0.4 <= audit["choice_unique_near_pair_contains_gold"]["accuracy"] <= 0.6


def test_binary_labels_are_balanced():
    rows, _ = D.generate(REAL_COUNTS, max_share=0.05, seed=4)
    for family, option_positive in (
        ("probability", D.PROBABILITY_OPTIONS[0]),
        ("abstention", D.ABSTENTION_OPTIONS[0]),
    ):
        members = [row for row in rows if row["family"] == family]
        positive = sum(
            1 for row in members if row["options"][row["labels"]["gold"]] == option_positive
        )
        share = positive / len(members)
        assert 0.4 <= share <= 0.6, (family, share)


def test_scoring_verifier_ignores_negated_mentions():
    state = "Required points for a release checklist:\n- a rollback step\n- a canary stage\n- a sign-off"
    # The option mentions all three phrases, but two are negated, so the true
    # coverage is 1/3 and a substring counter would score it 1.0.
    option = (
        "The response covers a rollback step. "
        "It does not cover a canary stage. "
        "The reply omits a sign-off."
    )
    row = D.make_row(
        "scoring",
        state,
        [option, "The response covers nothing relevant."],
        {"scores": [1 / 3, 0.0]},
        generator="test",
        verified_by="test",
    )
    assert row is not None and D.verify_scoring(row)
    wrong = dict(row, labels={"scores": [1.0, 0.0]})
    assert not D.verify_scoring(wrong)


def test_choice_distractors_are_not_all_near_the_answer():
    rows, _ = D.generate(REAL_COUNTS, max_share=0.02, seed=6)
    for row in (r for r in rows if r["family"] == "choice"):
        values = [int(option) for option in row["options"]]
        answer = values[row["labels"]["gold"]]
        others = [value for index, value in enumerate(values) if index != row["labels"]["gold"]]
        # At least one distractor must be far: otherwise the task collapses to
        # "pick the middle of three adjacent numbers".
        assert max(abs(value - answer) for value in others) >= 4, row["state"]
