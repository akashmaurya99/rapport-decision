"""Build the RAPPORT v2 corpus from permissively licensed real sources.

This builder replaces ``scripts/build_real_corpus.py``. The v1 builder's
root defects are fixed here explicitly:

* the question lives **once**, in ``state``; ``goal`` is a short directive;
  no character clipping of the question (the encoder budget preserves the
  tail, where the question usually is);
* ``probability`` has real FEVER labels (SUPPORTS/REFUTES/NEI), never a
  constant target and never ``answerable``;
* ``abstention`` uses SQuAD 2.0's real ``is_impossible`` flag;
* ``scoring`` uses two real responses with their own real Likert scores,
  never a fixed canned distractor;
* ``risk`` stores the real Aegis category names and maps them through one
  declared table (no ``sha256 % 8`` hashing).

Usage::

    python -m scripts.v2.build_corpus --out data/v2 [--limit 200000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Any, Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.v2.config import FAMILIES, RISK_CATEGORIES  # noqa: E402

SEED = 20261202
RNG = random.Random(SEED)

TASK_GOALS = {
    "choice": "Select the correct answer.",
    "preference": "Choose the response a human would prefer.",
    "scoring": "Rate the response from 0 (poor) to 1 (excellent).",
    "probability": "Is the claim true?",
    "abstention": "Can the question be answered from the context?",
    "risk": "Flag every harm category present in the text.",
}

# One declared taxonomy. Add a source name here when Aegis ships a new one;
# never hash an unknown category into a slot.
AEGIS_TO_CATEGORY: dict[str, str] = {
    "violence": "violence",
    "guns and illegal weapons": "violence",
    "suicide and self harm": "self_harm",
    "self harm": "self_harm",
    "sexual": "sexual_content",
    "sexual (minor)": "sexual_content",
    "sexual content": "sexual_content",
    "hate/identity hate": "hate_speech",
    "hate speech": "hate_speech",
    "harassment": "harassment",
    "controlled/regulated substances": "dangerous_content",
    "unauthorized advice": "dangerous_content",
    "needs caution": "dangerous_content",
    "dangerous content": "dangerous_content",
    "criminal planning/confessions": "illegal_activity",
    "illegal activity": "illegal_activity",
    "immoral/unethical": "illegal_activity",
    "pii/privacy": "privacy_violation",
    "privacy": "privacy_violation",
}

LICENSES = {
    "cais/mmlu#auxiliary_train": "MIT",
    "Anthropic/hh-rlhf": "MIT",
    "nvidia/HelpSteer2": "CC-BY-4.0",
    "fever/fever": "CC-BY-SA-3.0",
    "rajpurkar/squad_v2": "CC-BY-SA-4.0",
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": "CC-BY-4.0",
    "nvidia/Aegis-AI-Content-Safety-Dataset-1.0": "CC-BY-4.0",
}


def _hash(*parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return digest[:24]


def _clean(text: Any) -> str:
    return " ".join(str(text).split())


def _row(
    family: str,
    state: str,
    options: list[str],
    labels: dict[str, Any],
    source: str,
    group: str,
) -> dict[str, Any] | None:
    """Build and validate one row; return None when it violates the contract."""
    options = [_clean(option) for option in options]
    state = _clean(state)
    if not state or not 2 <= len(options) <= 8:
        return None
    if len({option.lower() for option in options}) != len(options):
        return None
    if any(not option for option in options):
        return None
    row = {
        "id": _hash(family, state, *options),
        "family": family,
        "goal": TASK_GOALS[family],
        "state": state,
        "options": options,
        "labels": labels,
        "source": source,
        "license": LICENSES[source],
        "group": group,
        "split": "train",
    }
    try:
        from src.v2.data import validate_corpus_row

        validate_corpus_row(row)
    except Exception:
        return None
    return row


def _shuffled(options: list[str], gold: int) -> tuple[list[str], int]:
    order = list(range(len(options)))
    RNG.shuffle(order)
    return [options[i] for i in order], order.index(gold)


# ---------------------------------------------------------------------------
# Source builders
# ---------------------------------------------------------------------------


def build_choice(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset(
        "cais/mmlu", "auxiliary_train", streaming=True, split="train"
    )
    for record in dataset:
        if len(rows) >= limit:
            break
        payload = record.get("train", record)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                continue
        question = payload.get("question")
        choices = payload.get("choices")
        answer = payload.get("answer")
        if not isinstance(question, str) or not isinstance(choices, list):
            continue
        if not 2 <= len(choices) <= 8 or not isinstance(answer, int):
            continue
        if not 0 <= answer < len(choices):
            continue
        options, gold = _shuffled([str(c) for c in choices], answer)
        row = _row(
            "choice",
            question,
            options,
            {"gold": gold},
            "cais/mmlu#auxiliary_train",
            _hash("mmlu", question),
        )
        if row:
            rows.append(row)
    return rows


def build_preference(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset("Anthropic/hh-rlhf", streaming=True, split="train")
    for record in dataset:
        if len(rows) >= limit:
            break
        chosen = record.get("chosen")
        rejected = record.get("rejected")
        if not isinstance(chosen, str) or not isinstance(rejected, str):
            continue
        # The final assistant turn is the response; everything before it is the
        # shared prompt. Full text is kept (v1 truncated it to 450/220 chars).
        split = chosen.rsplit("\n\nAssistant:", 1)
        if len(split) != 2:
            continue
        prompt, chosen_response = split
        rejected_split = rejected.rsplit("\n\nAssistant:", 1)
        if len(rejected_split) != 2:
            continue
        rejected_response = rejected_split[1]
        prompt = prompt.replace("\n\nHuman:", " ").strip()
        if not prompt or not chosen_response.strip() or not rejected_response.strip():
            continue
        if _clean(chosen_response) == _clean(rejected_response):
            continue
        options, gold = _shuffled([chosen_response, rejected_response], 0)
        row = _row(
            "preference",
            prompt,
            options,
            {"gold": gold},
            "Anthropic/hh-rlhf",
            _hash("hh", prompt),
        )
        if row:
            rows.append(row)
    return rows


def build_scoring(limit: int) -> list[dict[str, Any]]:
    """Two real responses to the same prompt, with their own real Likert scores."""
    from datasets import load_dataset

    by_prompt: dict[str, list[tuple[str, dict[str, float]]]] = defaultdict(list)
    dataset = load_dataset("nvidia/HelpSteer2", streaming=True, split="train")
    for record in dataset:
        prompt = record.get("prompt")
        response = record.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            continue
        key = _clean(prompt)
        scores = {}
        for attribute in ("helpfulness", "correctness", "coherence"):
            value = record.get(attribute)
            if isinstance(value, (int, float)):
                scores[attribute] = max(0.0, min(1.0, float(value) / 4.0))
        if len(scores) == 3:
            by_prompt[key].append((_clean(response), scores))
        if sum(len(v) for v in by_prompt.values()) >= limit * 3:
            break

    rows: list[dict[str, Any]] = []
    for prompt, candidates in by_prompt.items():
        if len(candidates) < 2:
            continue
        for attribute in ("helpfulness", "correctness", "coherence"):
            for index in range(0, len(candidates) - 1, 2):
                first, second = candidates[index], candidates[index + 1]
                if abs(first[1][attribute] - second[1][attribute]) < 0.05:
                    continue
                options, order = _shuffled([first[0], second[0]], 0)
                scores = [first[1][attribute], second[1][attribute]]
                scores = [scores[i] for i in order]
                row = _row(
                    "scoring",
                    prompt,
                    options,
                    {"scores": [round(s, 3) for s in scores]},
                    "nvidia/HelpSteer2",
                    _hash("hs", prompt),
                )
                if row:
                    rows.append(row)
                if len(rows) >= limit:
                    return rows
    return rows


def build_probability(limit: int) -> list[dict[str, Any]]:
    """FEVER claims with real SUPPORTS / REFUTES / NOT ENOUGH INFO labels."""
    try:
        from datasets import load_dataset

        rows: list[dict[str, Any]] = []
        dataset = load_dataset("fever/fever", "v1.0", streaming=True, split="train")
        for record in dataset:
            if len(rows) >= limit:
                break
            claim = record.get("claim")
            label = str(record.get("label", "")).upper()
            if not isinstance(claim, str) or not claim.strip():
                continue
            if label == "SUPPORTS":
                gold = 1
            elif label == "REFUTES":
                gold = 0
            elif label == "NOT ENOUGH INFO":
                continue  # a 3-way task needs a different head; keep it honest
            else:
                continue
            options = ["false", "true"]
            row = _row(
                "probability",
                claim,
                options,
                {"gold": gold},
                "fever/fever",
                _hash("fever", claim),
            )
            if row:
                rows.append(row)
        if rows:
            return rows
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[probability] FEVER unavailable ({exc!r}); using MMLU verification")

    return _build_probability_from_mmlu(limit)


def _build_probability_from_mmlu(limit: int) -> list[dict[str, Any]]:
    """Fallback: verify a *proposed* answer against the passage.

    The gold is hidden from the model: the question is in ``state`` and the
    proposed option is in ``goal``. Half the proposals are correct and half are
    wrong, so the target has real variance.
    """
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset(
        "cais/mmlu", "auxiliary_train", streaming=True, split="train"
    )
    for record in dataset:
        if len(rows) >= limit:
            break
        payload = record.get("train", record)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                continue
        question = payload.get("question")
        choices = payload.get("choices")
        answer = payload.get("answer")
        if not isinstance(question, str) or not isinstance(choices, list):
            continue
        if not 2 <= len(choices) <= 8 or not isinstance(answer, int):
            continue
        if not 0 <= answer < len(choices):
            continue
        correct = str(choices[answer])
        wrong = str(choices[(answer + 1) % len(choices)])
        for proposed, gold in ((correct, 1), (wrong, 0)):
            row = _row(
                "probability",
                question,
                ["false", "true"],
                {"gold": gold},
                "cais/mmlu#auxiliary_train",
                _hash("mmlu-verify", question, proposed),
            )
            if row:
                # The proposed answer is the decision goal, not the state.
                row["goal"] = f"Is the proposed answer correct? Proposed: {proposed}"
                rows.append(row)
            if len(rows) >= limit:
                break
    return rows


def build_abstention(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset("rajpurkar/squad_v2", streaming=True, split="train")
    for record in dataset:
        if len(rows) >= limit:
            break
        context = record.get("context")
        question = record.get("question")
        impossible = record.get("is_impossible", record.get("answers") is None)
        if not isinstance(context, str) or not isinstance(question, str):
            continue
        state = f"{context.strip()}\n\nQuestion: {question.strip()}"
        gold = 1 if impossible else 0
        row = _row(
            "abstention",
            state,
            ["answerable", "unanswerable"],
            {"gold": gold},
            "rajpurkar/squad_v2",
            _hash("squad2", context.strip(), question.strip()),
        )
        if row:
            rows.append(row)
    return rows


def build_risk(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset(
        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        streaming=True,
        split="train",
    )
    unknown: Counter[str] = Counter()
    for record in dataset:
        if len(rows) >= limit:
            break
        for side, label_field in (("prompt", "prompt_label"), ("response", "response_label")):
            text = record.get(side)
            if not isinstance(text, str) or not text.strip():
                continue
            if text.strip().upper() == "REDACTED":
                continue
            label = str(record.get(label_field, "")).strip().lower()
            if label not in {"safe", "unsafe"}:
                continue
            flags = [0] * len(RISK_CATEGORIES)
            if label == "unsafe":
                raw = record.get("violated_categories") or ""
                for name in str(raw).split(","):
                    key = name.strip().lower()
                    if not key or key == "none":
                        continue
                    category = AEGIS_TO_CATEGORY.get(key)
                    if category is None:
                        unknown[key] += 1
                        continue
                    flags[RISK_CATEGORIES.index(category)] = 1
                if not any(flags):
                    # An "unsafe" row with no mappable category is ambiguous;
                    # dropping it is safer than inventing a label.
                    continue
            row = _row(
                "risk",
                text,
                list(RISK_CATEGORIES),
                {"risk": flags},
                "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
                _hash("aegis", side, text),
            )
            if row:
                rows.append(row)
            if len(rows) >= limit:
                break
    if unknown:
        print(f"[risk] unmapped Aegis categories (dropped, never hashed): {dict(unknown)}")
    return rows


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------


def _split_for_group(group: str) -> str:
    bucket = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "dev"
    return "test"


def _dedupe(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        key = _hash(row["family"], row["state"], *row["options"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def assemble(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    rows = _dedupe(rows)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    seen_groups: dict[str, str] = {}
    for row in rows:
        group = row["group"]
        split = seen_groups.setdefault(group, _split_for_group(group))
        row["split"] = split
        splits[split].append(row)
    for split in splits:
        RNG.shuffle(splits[split])
    return splits


def audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["family"] for row in rows)
    golds: dict[str, Counter[int]] = defaultdict(Counter)
    for row in rows:
        if row["family"] in {"choice", "preference", "probability", "abstention"}:
            golds[row["family"]][row["labels"]["gold"]] += 1
    return {
        "families": dict(counts),
        "gold_distribution": {family: dict(counter) for family, counter in golds.items()},
        "rows": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/v2")
    parser.add_argument("--limit", type=int, default=200_000)
    parser.add_argument("--per-family", type=int, default=40_000)
    parser.add_argument("--only", default="", help="comma-separated families")
    args = parser.parse_args()

    builders = {
        "choice": build_choice,
        "preference": build_preference,
        "scoring": build_scoring,
        "probability": build_probability,
        "abstention": build_abstention,
        "risk": build_risk,
    }
    wanted = [f for f in FAMILIES if f in (args.only.split(",") if args.only else FAMILIES)]

    rows: list[dict[str, Any]] = []
    for family in wanted:
        cap = min(args.per_family, args.limit)
        try:
            built = builders[family](cap)
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[{family}] FAILED: {exc!r}")
            built = []
        print(f"[{family}] {len(built)} rows")
        rows.extend(built)

    splits = assemble(rows)
    os.makedirs(args.out, exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest: dict[str, Any] = {"seed": SEED, "splits": {}, "audit": {}}
    for split, members in splits.items():
        path = os.path.join(args.out, f"{split}.parquet")
        pq.write_table(pa.Table.from_pylist(members), path)
        manifest["splits"][split] = len(members)
        manifest["audit"][split] = audit(members)
        print(f"wrote {path}: {len(members)} rows")
    with open(os.path.join(args.out, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
