from __future__ import annotations

from scripts.v2.build_distill_corpus import near_dup_resplit
from scripts.v2.near_dup import analyse

PARAGRAPH = (
    "The committee reviewed the proposal and rejected it after a long debate about "
    "cost, timing and the effect on the surrounding neighbourhood. Members said the "
    "budget was unrealistic, the schedule was too tight, and the consultation had "
    "been rushed. A revised proposal is expected before the next council meeting."
)
VARIANT = PARAGRAPH.replace("long debate", "lengthy debate")
OTHER = "Stock markets fell sharply after the central bank raised rates again."


def test_analyse_flags_a_cross_split_near_duplicate():
    documents = [
        ("train", "a", PARAGRAPH),
        ("test", "b", VARIANT),
        ("dev", "c", OTHER),
    ]
    report = analyse(documents, threshold=0.5)
    assert report["duplicate_groups"] == 1
    assert report["cross_split_groups"] == 1
    assert report["near_duplicate_documents"] == 1


def test_short_documents_are_not_counted_as_duplicates():
    # Every short document used to collapse onto the all-zero signature and look
    # like a 1.0 duplicate of every other short document.
    # Distinct short texts: they must not collide just because they have no
    # shingles. (Identical short texts are real duplicates and are grouped.)
    documents = [("train", str(index), f"yes {index}") for index in range(5)]
    documents.append(("dev", "long", PARAGRAPH))
    documents.append(("test", "other", OTHER))
    report = analyse(documents, threshold=0.5)
    assert report["too_short_to_shingle"] == 5
    assert report["near_duplicate_documents"] == 0
    assert report["cross_split_groups"] == 0


def test_resplit_puts_a_near_duplicate_cluster_in_one_split():
    real = {
        "train": [{"id": "1", "state": PARAGRAPH, "group": "g1", "split": "train"}],
        "test": [{"id": "2", "state": VARIANT, "group": "g2", "split": "test"}],
        "dev": [{"id": "3", "state": OTHER, "group": "g3", "split": "dev"}],
        "calib": [
            {
                "id": "4",
                "state": "Another unrelated sentence about marine biology.",
                "group": "g4",
                "split": "calib",
            }
        ],
        "ood": [],
    }
    resplit, stats = near_dup_resplit(real, threshold=0.5)
    where = {row["id"]: split for split, rows in resplit.items() for row in rows}
    assert where["1"] == where["2"]
    assert stats["rows_moved"] >= 1
    assert stats["groups"] == 3
    # Every row keeps exactly one split, and no row is lost.
    assert len(where) == 4
    assert sum(stats["splits_after"].values()) == 4


def test_resplit_is_idempotent():
    real = {
        "train": [{"id": "1", "state": PARAGRAPH, "group": "g1", "split": "train"}],
        "test": [{"id": "2", "state": VARIANT, "group": "g2", "split": "test"}],
        "dev": [{"id": "3", "state": OTHER, "group": "g3", "split": "dev"}],
        "calib": [],
        "ood": [],
    }
    first, _ = near_dup_resplit(real, threshold=0.5)
    second, stats = near_dup_resplit(first, threshold=0.5)
    assert stats["rows_moved"] == 0
    assert {split: len(rows) for split, rows in first.items()} == {
        split: len(rows) for split, rows in second.items()
    }
