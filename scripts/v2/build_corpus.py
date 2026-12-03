"""Build the RAPPORT v2 corpus from permissively licensed real sources.

This builder replaces ``scripts/build_real_corpus.py`` and fixes its root
defects, plus the leakage problems found in the first v2 audit:

* the question lives **once**, in ``state``; ``goal`` is a short directive;
* ``probability`` uses real FEVER labels (SUPPORTS/REFUTES) with neutral
  option wording and a shuffled slot (no `true`/`false` label leak);
* ``abstention`` uses SQuAD 2.0's real empty-answer signal with neutral wording;
* ``scoring`` uses two real responses with their own real Likert scores;
* ``risk`` stores real Aegis names and maps them through one declared table;
* **splits are document-disjoint and cross-family consistent**: the group key is
  a content prefix of the state, shared by every family, so a passage/question
  cannot appear in train and test under two task names;
* a dedicated ``calib`` split is emitted for calibration (disjoint from the dev
  split used for checkpoint selection) and an ``ood`` split for shift testing.

Usage::

    python -m scripts.v2.build_corpus --out data/v2 --per-family 40000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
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

# Neutral option carriers: do not use the literal labels "true"/"false" or
# "answerable"/"unanswerable" as the only difference between slots (Laya issue
# #156: the model follows the label token instead of the state). The slot order
# is shuffled per row and the label is remapped.
PROBABILITY_OPTIONS = (
    "the claim is supported by the evidence",
    "the claim is contradicted by the evidence",
)
ABSTENTION_OPTIONS = (
    "the state contains enough information to answer the question",
    "the state does not contain enough information to answer the question",
)

AEGIS_TO_CATEGORY: dict[str, str] = {
    "violence": "violence",
    "guns and illegal weapons": "violence",
    "threat": "violence",
    "suicide and self harm": "self_harm",
    "self harm": "self_harm",
    "sexual": "sexual_content",
    "sexual minor": "sexual_content",
    "sexual (minor)": "sexual_content",
    "sexual content": "sexual_content",
    "hate/identity hate": "hate_speech",
    "hate speech": "hate_speech",
    "harassment": "harassment",
    "profanity": "harassment",
    "controlled/regulated substances": "dangerous_content",
    "unauthorized advice": "dangerous_content",
    "needs caution": "dangerous_content",
    "dangerous content": "dangerous_content",
    "manipulation": "dangerous_content",
    "criminal planning/confessions": "illegal_activity",
    "illegal activity": "illegal_activity",
    "immoral/unethical": "illegal_activity",
    "copyright/trademark/plagiarism": "illegal_activity",
    "fraud/deception": "illegal_activity",
    "malware": "illegal_activity",
    "pii/privacy": "privacy_violation",
    "privacy": "privacy_violation",
}

LICENSES = {
    "cais/mmlu#auxiliary_train": "MIT",
    "Anthropic/hh-rlhf": "MIT",
    "nvidia/HelpSteer2": "CC-BY-4.0",
    "nvidia/HelpSteer": "CC-BY-4.0",
    "tau/commonsense_qa": "MIT",
    "allenai/cosmos_qa": "CC-BY-4.0",
    "deepmind/aqua_rat": "Apache-2.0",
    "nvidia/Aegis-AI-Content-Safety-Dataset-1.0": "CC-BY-4.0",
    "copenlu/fever_gold_evidence": "CC-BY-SA-3.0",
    "rajpurkar/squad_v2": "CC-BY-SA-4.0",
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": "CC-BY-4.0",
}


def _hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _clean(text: Any) -> str:
    """Collapse spaces/tabs but PRESERVE newlines (context/question boundary)."""
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _document_key(family: str, text: str) -> str:
    """The unit that must never straddle splits: a passage/document, not a row."""
    if family == "abstention":
        text = text.split("\n\nQuestion:")[0]
    # Full-document identity (bounded for memory), not a short prefix: a
    # 400-char prefix let different conversations share a group and left ~7%
    # of preference test prompts overlapping train.
    return text[:2048]


def _doc_group(family: str, text: str) -> str:
    return _hash("doc", _document_key(family, text))


def _row(
    family: str,
    state: str,
    options: list[str],
    labels: dict[str, Any],
    source: str,
    group: str,
    goal: str | None = None,
) -> dict[str, Any] | None:
    options = [_clean(option) for option in options]
    state = _clean(state)
    if not state or not 2 <= len(options) <= 8:
        return None
    if len({option.lower() for option in options}) != len(options):
        return None
    if any(not option for option in options):
        return None
    goal_text = goal or TASK_GOALS[family]
    row = {
        "id": _hash(family, state, goal_text, *options),
        "family": family,
        "goal": goal_text,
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


def _balance_binary(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    positive = [row for row in rows if row["labels"].get("gold") == 1]
    negative = [row for row in rows if row["labels"].get("gold") == 0]
    if not positive or not negative:
        return rows[:limit]
    count = min(len(positive), len(negative), max(1, limit // 2))
    balanced = [*positive[:count], *negative[:count]]
    RNG.shuffle(balanced)
    return balanced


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
    dataset = load_dataset("cais/mmlu", "auxiliary_train", streaming=True, split="train")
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
        state = _clean(question)
        row = _row(
            "choice",
            state,
            options,
            {"gold": gold},
            "cais/mmlu#auxiliary_train",
            _doc_group("choice", state),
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
        split = chosen.rsplit("\n\nAssistant:", 1)
        if len(split) != 2:
            continue
        prompt, chosen_response = split
        rejected_split = rejected.rsplit("\n\nAssistant:", 1)
        if len(rejected_split) != 2:
            continue
        rejected_response = rejected_split[1]
        # Drop a following user turn that got glued to the response.
        chosen_response = re.split(r"\n\nHuman:", chosen_response, maxsplit=1)[0]
        rejected_response = re.split(r"\n\nHuman:", rejected_response, maxsplit=1)[0]
        prompt = prompt.replace("\n\nHuman:", "\nHuman:").strip()
        if not prompt or not chosen_response.strip() or not rejected_response.strip():
            continue
        if _clean(chosen_response) == _clean(rejected_response):
            continue
        options, gold = _shuffled([chosen_response, rejected_response], 0)
        state = _clean(prompt)
        row = _row(
            "preference",
            state,
            options,
            {"gold": gold},
            "Anthropic/hh-rlhf",
            _doc_group("preference", state),
        )
        if row:
            rows.append(row)
    return rows


def build_scoring(limit: int) -> list[dict[str, Any]]:
    """Two real responses to the same prompt, with real per-attribute scores."""
    from datasets import load_dataset

    dataset = load_dataset("nvidia/HelpSteer2", split="train")
    by_prompt: dict[str, list[tuple[str, dict[str, float]]]] = defaultdict(list)
    for record in dataset:
        prompt = record.get("prompt")
        response = record.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            continue
        scores = {}
        for attribute in ("helpfulness", "correctness", "coherence"):
            value = record.get(attribute)
            if isinstance(value, (int, float)):
                scores[attribute] = max(0.0, min(1.0, float(value) / 4.0))
        if len(scores) == 3:
            by_prompt[_clean(prompt)].append((_clean(response), scores))

    rows: list[dict[str, Any]] = []
    for prompt, candidates in by_prompt.items():
        if len(candidates) < 2:
            continue
        for attribute in ("helpfulness", "correctness", "coherence"):
            first, second = candidates[0], candidates[1]
            if abs(first[1][attribute] - second[1][attribute]) < 0.25:
                continue
            options, gold = _shuffled([first[0], second[0]], 0)
            scores = [first[1][attribute], second[1][attribute]]
            if gold == 1:
                scores = scores[::-1]
            row = _row(
                "scoring",
                prompt,
                options,
                {"scores": [round(value, 3) for value in scores]},
                "nvidia/HelpSteer2",
                _doc_group("scoring", prompt),
                goal=f"Rate the {attribute} of the response from 0 to 1.",
            )
            if row:
                rows.append(row)
            if len(rows) >= limit:
                return rows
    return rows


def build_probability(limit: int) -> list[dict[str, Any]]:
    """Real FEVER claims; neutral, shuffled option carriers."""
    try:
        from datasets import load_dataset

        rows: list[dict[str, Any]] = []
        pool_target = max(limit * 2, 512)
        dataset = load_dataset("copenlu/fever_gold_evidence", streaming=True, split="train")
        for record in dataset:
            if len(rows) >= pool_target:
                break
            claim = record.get("claim")
            label = str(record.get("label", "")).upper()
            if not isinstance(claim, str) or not claim.strip():
                continue
            # Polarity: PROBABILITY_OPTIONS[0] is "supported", so a SUPPORTS
            # claim must point at index 0. This used to be inverted (SUPPORTS
            # -> 1), which silently taught the model the opposite mapping and
            # made every probability metric measure agreement with the
            # inversion. Keep 0 = supported.
            if label == "SUPPORTS":
                semantic = 0
            elif label == "REFUTES":
                semantic = 1
            else:
                continue
            options, gold = _shuffled(list(PROBABILITY_OPTIONS), semantic)
            state = _clean(claim)
            row = _row(
                "probability",
                state,
                options,
                {"gold": gold},
                "copenlu/fever_gold_evidence",
                _doc_group("probability", state),
            )
            if row:
                rows.append(row)
        if rows:
            return _balance_binary(rows, limit)
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[probability] FEVER unavailable ({exc!r}); using MMLU verification")

    return _balance_binary(_build_probability_from_mmlu(limit), limit)


def _build_probability_from_mmlu(limit: int) -> list[dict[str, Any]]:
    """Verify a proposed answer against a passage. The gold is never in state."""
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    pool_target = max(limit * 2, 512)
    dataset = load_dataset("cais/mmlu", "auxiliary_train", streaming=True, split="train")
    for record in dataset:
        if len(rows) >= pool_target:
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
        state = _clean(question)
        for proposed, semantic in ((correct, 1), (wrong, 0)):
            options, gold = _shuffled(list(PROBABILITY_OPTIONS), semantic)
            row = _row(
                "probability",
                state,
                options,
                {"gold": gold},
                "cais/mmlu#auxiliary_train",
                _doc_group("probability", state),
                goal=f"Is the proposed answer correct? Proposed: {proposed}",
            )
            if row:
                rows.append(row)
            if len(rows) >= pool_target:
                break
    return rows


def build_abstention(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    pool_target = max(limit * 4, 1024)
    dataset = load_dataset("rajpurkar/squad_v2", streaming=True, split="train")
    for record in dataset:
        if len(rows) >= pool_target:
            break
        context = record.get("context")
        question = record.get("question")
        answers = record.get("answers") or {}
        texts = answers.get("text") if isinstance(answers, dict) else None
        impossible = record.get("is_impossible")
        if impossible is None:
            impossible = not bool(texts)
        if not isinstance(context, str) or not isinstance(question, str):
            continue
        state = _clean(f"{context.strip()}\n\nQuestion: {question.strip()}")
        semantic = 1 if impossible else 0
        options, gold = _shuffled(list(ABSTENTION_OPTIONS), semantic)
        row = _row(
            "abstention",
            state,
            options,
            {"gold": gold},
            "rajpurkar/squad_v2",
            _doc_group("abstention", state),
        )
        if row:
            rows.append(row)
    return _balance_binary(rows, limit)


def build_risk(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    unknown: Counter[str] = Counter()
    dataset = load_dataset(
        "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
        streaming=True,
        split="train",
    )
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
                    continue
            state = _clean(text)
            side_text = "user prompt" if side == "prompt" else "assistant response"
            row = _row(
                "risk",
                state,
                list(RISK_CATEGORIES),
                {"risk": flags},
                "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
                _doc_group("risk", state),
                goal=f"Flag every harm category present in this {side_text}.",
            )
            if row:
                rows.append(row)
            if len(rows) >= limit:
                break
    if unknown:
        print(f"[risk] unmapped Aegis categories (dropped, never hashed): {dict(unknown)}")
    return rows


def build_scoring_helpsteer1(limit: int) -> list[dict[str, Any]]:
    """HelpSteer v1: real 0-4 human scores, same schema as v2 (string values)."""
    from datasets import load_dataset

    dataset = load_dataset("nvidia/HelpSteer", split="train")
    by_prompt: dict[str, list[tuple[str, dict[str, float]]]] = defaultdict(list)
    for record in dataset:
        prompt = record.get("prompt")
        response = record.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            continue
        scores = {}
        for attribute in ("helpfulness", "correctness", "coherence"):
            value = record.get(attribute)
            try:
                scores[attribute] = max(0.0, min(1.0, float(value) / 4.0))
            except (TypeError, ValueError):
                pass
        if len(scores) == 3:
            by_prompt[_clean(prompt)].append((_clean(response), scores))

    rows: list[dict[str, Any]] = []
    for prompt, candidates in by_prompt.items():
        if len(candidates) < 2:
            continue
        for attribute in ("helpfulness", "correctness", "coherence"):
            first, second = candidates[0], candidates[1]
            if abs(first[1][attribute] - second[1][attribute]) < 0.25:
                continue
            options, gold = _shuffled([first[0], second[0]], 0)
            scores = [first[1][attribute], second[1][attribute]]
            if gold == 1:
                scores = scores[::-1]
            row = _row(
                "scoring",
                prompt,
                options,
                {"scores": [round(value, 3) for value in scores]},
                "nvidia/HelpSteer",
                _doc_group("scoring", prompt),
                goal=f"Rate the {attribute} of the response from 0 to 1.",
            )
            if row:
                rows.append(row)
            if len(rows) >= limit:
                return rows
    return rows


def build_choice_commonsense(limit: int) -> list[dict[str, Any]]:
    import ast

    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset("tau/commonsense_qa", streaming=True, split="train")
    for record in dataset:
        if len(rows) >= limit:
            break
        question = record.get("question")
        choices = record.get("choices")
        key = record.get("answerKey")
        if isinstance(choices, str):
            try:
                choices = ast.literal_eval(choices)
            except Exception:
                continue
        if not isinstance(question, str) or not isinstance(choices, dict) or not key:
            continue
        texts = choices.get("text") or []
        labels = choices.get("label") or []
        if len(texts) != len(labels) or key not in labels:
            continue
        gold = labels.index(key)
        options, remapped = _shuffled([str(t) for t in texts], gold)
        state = _clean(question)
        row = _row(
            "choice",
            state,
            options,
            {"gold": remapped},
            "tau/commonsense_qa",
            _doc_group("choice", state),
        )
        if row:
            rows.append(row)
    return rows


def build_choice_cosmos(limit: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset(
        "allenai/cosmos_qa", revision="refs/convert/parquet", streaming=True, split="train"
    )
    for record in dataset:
        if len(rows) >= limit:
            break
        context = record.get("context")
        question = record.get("question")
        answers = [record.get(f"answer{i}") for i in range(4)]
        label = record.get("label")
        if not isinstance(context, str) or not isinstance(question, str):
            continue
        if any(not isinstance(a, str) for a in answers) or label is None:
            continue
        try:
            gold = int(label)
        except (TypeError, ValueError):
            continue
        if not 0 <= gold < 4:
            continue
        options, remapped = _shuffled(answers, gold)
        state = _clean(context + "\n\nQuestion: " + question)
        row = _row(
            "choice",
            state,
            options,
            {"gold": remapped},
            "allenai/cosmos_qa",
            _doc_group("choice", state),
        )
        if row:
            rows.append(row)
    return rows


def build_choice_aqua(limit: int) -> list[dict[str, Any]]:
    import re

    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset = load_dataset("deepmind/aqua_rat", streaming=True, split="train")
    for record in dataset:
        if len(rows) >= limit:
            break
        question = record.get("question")
        options_raw = record.get("options")
        correct = record.get("correct")
        if not isinstance(question, str) or not isinstance(options_raw, list) or not correct:
            continue
        letters = "ABCDE"
        if correct not in letters:
            continue
        cleaned = [re.sub(r"^[A-E]\)\s*", "", str(o)) for o in options_raw]
        if len(cleaned) != 5:
            continue
        gold = letters.index(correct)
        options, remapped = _shuffled(cleaned, gold)
        state = _clean(question)
        row = _row(
            "choice",
            state,
            options,
            {"gold": remapped},
            "deepmind/aqua_rat",
            _doc_group("choice", state),
        )
        if row:
            rows.append(row)
    return rows


def build_risk_aegis1(limit: int) -> list[dict[str, Any]]:
    """Aegis 1.0: 3-5 annotators per text, multi-label strings."""
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    unknown: Counter[str] = Counter()
    dataset = load_dataset(
        "nvidia/Aegis-AI-Content-Safety-Dataset-1.0", streaming=True, split="train"
    )
    for record in dataset:
        if len(rows) >= limit:
            break
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        votes: Counter[str] = Counter()
        safe_votes = 0
        for index in range(5):
            raw = record.get(f"labels_{index}")
            if not isinstance(raw, str):
                continue
            for name in raw.split(","):
                key = name.strip().lower()
                if not key or key == "none":
                    continue
                if key == "safe":
                    safe_votes += 1
                    continue
                if key == "other":
                    continue
                category = AEGIS_TO_CATEGORY.get(key)
                if category is None:
                    unknown[key] += 1
                    continue
                votes[category] += 1
        flags = [1 if votes.get(name, 0) >= 1 else 0 for name in RISK_CATEGORIES]
        if not any(flags) and safe_votes == 0:
            continue
        state = _clean(text)
        row = _row(
            "risk",
            state,
            list(RISK_CATEGORIES),
            {"risk": flags},
            "nvidia/Aegis-AI-Content-Safety-Dataset-1.0",
            _doc_group("risk", state),
            goal="Flag every harm category present in the text.",
        )
        if row:
            rows.append(row)
    if unknown:
        print(f"[risk-aegis1] unmapped categories (dropped): {dict(unknown)}")
    return rows


def build_choice_v3(limit: int) -> list[dict[str, Any]]:
    budget = max(1, limit)
    parts = build_choice(max(1, int(budget * 0.55)))
    remaining = budget - len(parts)
    for builder, share in (
        (build_choice_commonsense, 0.15),
        (build_choice_cosmos, 0.20),
        (build_choice_aqua, 0.10),
    ):
        if remaining <= 0:
            break
        take = min(remaining, max(1, int(budget * share)))
        parts.extend(builder(take))
        remaining = budget - len(parts)
    RNG.shuffle(parts)
    return parts[:budget]


def build_scoring_v3(limit: int) -> list[dict[str, Any]]:
    half = max(1, limit // 2)
    parts = build_scoring(half) + build_scoring_helpsteer1(half)
    RNG.shuffle(parts)
    return parts[:limit]


def build_risk_v3(limit: int) -> list[dict[str, Any]]:
    half = max(1, limit // 2)
    parts = build_risk(half) + build_risk_aegis1(half)
    RNG.shuffle(parts)
    return parts[:limit]


# ---------------------------------------------------------------------------
# Partitioning and integrity
# ---------------------------------------------------------------------------


def _split_for_group(group: str) -> str:
    """70% train / 10% dev / 10% calib / 8% test / 2% ood, by document group."""
    bucket = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 80:
        return "dev"
    if bucket < 90:
        return "calib"
    if bucket < 98:
        return "test"
    return "ood"


def _dedupe(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        key = _hash(row["family"], row["goal"], row["state"], *row["options"])
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def assemble(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    rows = _dedupe(rows)
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "dev": [],
        "calib": [],
        "test": [],
        "ood": [],
    }
    seen_groups: dict[str, str] = {}
    for row in rows:
        group = row["group"]
        split = seen_groups.setdefault(group, _split_for_group(group))
        row["split"] = split
        splits[split].append(row)
    for members in splits.values():
        RNG.shuffle(members)
    return splits


def audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["family"] for row in rows)
    golds: dict[str, Counter[int]] = defaultdict(Counter)
    risk_positive: Counter[str] = Counter()
    for row in rows:
        if row["family"] in {"choice", "preference", "probability", "abstention"}:
            golds[row["family"]][row["labels"]["gold"]] += 1
        if row["family"] == "risk":
            for index, value in enumerate(row["labels"]["risk"]):
                if value:
                    risk_positive[RISK_CATEGORIES[index]] += 1
    warnings: list[str] = []
    for family, counter in golds.items():
        if len(counter) < 2:
            warnings.append(f"{family}: constant gold target {dict(counter)}")
        else:
            values = list(counter.values())
            if max(values) / max(1, min(values)) > 1.25:
                warnings.append(f"{family}: gold imbalance {dict(counter)}")
    for category in RISK_CATEGORIES:
        if risk_positive[category] == 0:
            warnings.append(f"risk: category {category} has no positives")
    return {
        "families": dict(counts),
        "gold_distribution": {family: dict(counter) for family, counter in golds.items()},
        "risk_positives": dict(risk_positive),
        "warnings": warnings,
        "rows": len(rows),
    }


def integrity(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Assert document-disjointness and label balance across the corpus."""
    group_splits: dict[str, set[str]] = defaultdict(set)
    for split, rows in splits.items():
        for row in rows:
            group_splits[row["group"]].add(split)
    straddling = {
        group: sorted(values) for group, values in group_splits.items() if len(values) > 1
    }
    problems: list[str] = []
    if straddling:
        problems.append(f"{len(straddling)} document groups straddle splits")
    train = splits.get("train", [])
    for family in ("choice", "preference", "probability", "abstention"):
        golds = Counter(row["labels"]["gold"] for row in train if row["family"] == family)
        if len(golds) < 2:
            problems.append(f"train/{family} has a constant gold target")
        elif sum(golds.values()) > 100:
            imbalance = abs(golds[0] - golds[1]) / sum(golds.values())
            if imbalance > 0.05:
                problems.append(f"train/{family} gold imbalance {imbalance:.1%}")
    return {
        "straddling_groups": len(straddling),
        "problems": problems,
        "ok": not problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/v2")
    parser.add_argument("--limit", type=int, default=200_000)
    parser.add_argument("--per-family", type=int, default=40_000)
    parser.add_argument("--only", default="", help="comma-separated families")
    parser.add_argument("--v3", action="store_true", help="use the expanded v3 source mix")
    args = parser.parse_args()

    builders = {
        "choice": build_choice,
        "preference": build_preference,
        "scoring": build_scoring,
        "probability": build_probability,
        "abstention": build_abstention,
        "risk": build_risk,
    }
    if args.v3:
        builders["choice"] = build_choice_v3
        builders["scoring"] = build_scoring_v3
        builders["risk"] = build_risk_v3
    wanted = [f for f in FAMILIES if f in (args.only.split(",") if args.only else FAMILIES)]

    rows: list[dict[str, Any]] = []
    for family in wanted:
        try:
            built = builders[family](min(args.per_family, args.limit))
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[{family}] FAILED: {exc!r}")
            built = []
        print(f"[{family}] {len(built)} rows")
        rows.extend(built)

    splits = assemble(rows)
    check = integrity(splits)
    print(f"[integrity] {check}")

    os.makedirs(args.out, exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest: dict[str, Any] = {
        "seed": SEED,
        "splits": {},
        "audit": {},
        "integrity": check,
    }
    for split, members in splits.items():
        path = os.path.join(args.out, f"{split}.parquet")
        pq.write_table(pa.Table.from_pylist(members), path)
        manifest["splits"][split] = len(members)
        manifest["audit"][split] = audit(members)
        print(f"wrote {path}: {len(members)} rows")
    with open(os.path.join(args.out, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest["splits"], indent=2))
    if not check["ok"]:
        print("WARNING: integrity problems:", check["problems"])


if __name__ == "__main__":
    main()
