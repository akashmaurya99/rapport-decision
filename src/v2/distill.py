"""Verified synthetic decision rows for SFT augmentation.

Why this module exists
----------------------
A 49.6M decision encoder learns *behaviour* from SFT, not from MLM. The only
honest way to add "distillation" data at this scale is to add decision episodes
whose labels can be checked. This module therefore generates episodes whose
ground truth is **computable**, and re-verifies every one of them with a second,
independent code path before it is allowed into the corpus.

Hard policy (enforced here, not by convention):

* **`risk` is never generated.** Safety labels must come from real annotations;
  synthetic harm labels are a liability, not data.
* **`preference` is never generated.** There is no programmatic notion of "the
  response a human would prefer"; faking it teaches a bias.
* Every row must pass :func:`src.v2.data.validate_corpus_row`.
* Every row is re-parsed by its verifier; a row whose label does not survive
  re-derivation is dropped and counted, never silently kept.
* Rows are capped as a share of the real training set, overall *and* per family.

What the generated families actually teach
------------------------------------------
* ``probability``  -- decide whether a claim is supported by the provided
  evidence (sum, divisibility, primality), i.e. evidence grounding, not vibes.
* ``abstention``   -- decide whether the state contains the decisive fact, with
  topically related but non-decisive hard negatives.
* ``choice``       -- multi-step arithmetic with three computed distractors that
  each correspond to a specific reasoning slip.
* ``scoring``      -- rubric-coverage scoring where the score is the verified
  fraction of required points.

The rows are template-diverse, not open-domain. That is the honest limit of
programmatic generation, and the reason the cap is 10%, not 50%.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

# These must match ``scripts/v2/build_corpus.py`` exactly: a distillation row
# that words the options differently would teach a different decision rule.
# ``tests/v2/test_distill.py`` asserts equality.
PROBABILITY_OPTIONS: tuple[str, ...] = (
    "the claim is supported by the evidence",
    "the claim is contradicted by the evidence",
)
ABSTENTION_OPTIONS: tuple[str, ...] = (
    "the state contains enough information to answer the question",
    "the state does not contain enough information to answer the question",
)

GOALS: dict[str, str] = {
    "choice": "Select the correct answer.",
    "scoring": "Rate the response from 0 (poor) to 1 (excellent).",
    "probability": "Is the claim true?",
    "abstention": "Can the question be answered from the context?",
}

SOURCE = "rapport-distill-programmatic"
LICENSE = "project-generated"
SUPPORTED_FAMILIES: tuple[str, ...] = ("choice", "probability", "abstention", "scoring")
FORBIDDEN_FAMILIES: tuple[str, ...] = ("risk", "preference")

_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_SPACE = re.compile(r"[ \t]+")
_NEWLINES = re.compile(r"\n{3,}")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _clean(text: str) -> str:
    """Collapse spaces/tabs but PRESERVE newlines (claim/evidence, bullet lists)."""
    text = _ZERO_WIDTH.sub("", str(text).replace("\r\n", "\n").replace("\r", "\n"))
    text = _SPACE.sub(" ", text)
    text = _NEWLINES.sub("\n\n", text)
    return text.strip()


def _sha1(*parts: str) -> str:
    digest = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


def _shuffled(rng: random.Random, options: Sequence[str], gold: int) -> tuple[list[str], int]:
    order = list(range(len(options)))
    rng.shuffle(order)
    return [options[i] for i in order], order.index(gold)


def make_row(
    family: str,
    state: str,
    options: Sequence[str],
    labels: Mapping[str, Any],
    *,
    goal: str | None = None,
    generator: str,
    verified_by: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build and validate one row; return ``None`` if it violates the contract."""
    from .data import validate_corpus_row

    options = [_clean(option) for option in options]
    state = _clean(state)
    if not state or not 2 <= len(options) <= 8:
        return None
    if any(not option for option in options):
        return None
    if len({option for option in options}) != len(options):
        return None
    goal_text = goal or GOALS[family]
    row: dict[str, Any] = {
        "id": f"distill-{family}-{_sha1(family, state, goal_text, *options)}",
        "family": family,
        "goal": goal_text,
        "state": state,
        "options": options,
        "labels": dict(labels),
        "source": SOURCE,
        "license": LICENSE,
        "group": f"distill:{generator}:{_sha1(state)[:12]}",
        "split": "train",
        "synthetic": True,
        "provenance": f"programmatic:{generator}",
        "verified_by": verified_by,
    }
    if extra:
        row.update(dict(extra))
    try:
        validate_corpus_row(row)
    except Exception:
        return None
    return row


@dataclass
class Candidate:
    row: dict[str, Any]
    verify: Callable[[dict[str, Any]], bool]


@dataclass
class GenStats:
    generated: int = 0
    rejected_contract: int = 0
    rejected_verify: int = 0
    rejected_duplicate: int = 0
    kept: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "generated": self.generated,
            "rejected_contract": self.rejected_contract,
            "rejected_verify": self.rejected_verify,
            "rejected_duplicate": self.rejected_duplicate,
            "kept": self.kept,
        }


def _fill(
    rng: random.Random,
    count: int,
    build: Callable[[random.Random], dict[str, Any] | None],
    verify: Callable[[dict[str, Any]], bool],
    *,
    attempts_factor: int = 60,
) -> list[Candidate]:
    """Draw unique, contract-valid candidates until ``count`` is reached.

    Each generator's entropy is finite (a fixed fact table, a finite prime
    pool), so this stops after a bounded number of attempts and returns fewer
    rows rather than looping forever. The shortfall shows up in the report.
    """
    out: list[Candidate] = []
    seen: set[tuple[str, str, str, tuple[str, ...]]] = set()
    attempts = 0
    limit = max(count * attempts_factor, 200)
    while len(out) < count and attempts < limit:
        attempts += 1
        row = build(rng)
        if row is None:
            continue
        key = row_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(Candidate(row, verify))
    return out


# ---------------------------------------------------------------------------
# probability: claim vs. provided evidence
# ---------------------------------------------------------------------------

_SUM_CLAIM = re.compile(r"^Claim: the sum of (\d+) and (\d+) is (\d+)\.$")
_SUM_EVIDENCE = re.compile(r"^Evidence: (\d+) \+ (\d+) = (\d+)\.$")
_DIV_CLAIM = re.compile(r"^Claim: (\d+) is divisible by (\d+)\.$")
_DIV_EVIDENCE = re.compile(r"^Evidence: (\d+) = (\d+) × (\d+) \+ (\d+)\.$")
_PRIME_CLAIM = re.compile(r"^Claim: (\d+) is prime\.$")
_PRIME_FACTOR = re.compile(r"^Evidence: (\d+) = (\d+) × (\d+)\.$")
_PRIME_SEARCH = re.compile(r"^Evidence: (\d+) has no divisor between 2 and (\d+)\.$")


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    limit = math.isqrt(value)
    for divisor in range(3, limit + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _split_claim_evidence(state: str) -> tuple[str, str]:
    lines = state.split("\n")
    return lines[0], lines[1] if len(lines) > 1 else ""


def verify_probability(row: dict[str, Any]) -> bool:
    """Re-derive the gold label from the claim and the evidence text."""
    claim, evidence = _split_claim_evidence(row["state"])
    options = list(row["options"])
    if len(options) != 2 or set(options) != set(PROBABILITY_OPTIONS):
        return False
    gold = row["labels"].get("gold")
    if not isinstance(gold, int) or not 0 <= gold < len(options):
        return False
    gold_option = options[gold]
    supported = gold_option == PROBABILITY_OPTIONS[0]

    match = _SUM_CLAIM.match(claim)
    if match:
        a, b, claimed = (int(value) for value in match.groups())
        ev = _SUM_EVIDENCE.match(evidence)
        if not ev:
            return False
        ea, eb, total = (int(value) for value in ev.groups())
        if (ea, eb) != (a, b) or ea + eb != total:
            return False
        return supported == (claimed == total)

    match = _DIV_CLAIM.match(claim)
    if match:
        value, divisor = (int(part) for part in match.groups())
        ev = _DIV_EVIDENCE.match(evidence)
        if not ev:
            return False
        n, d, quotient, remainder = (int(part) for part in ev.groups())
        if (n, d) != (value, divisor) or d < 2 or remainder >= d:
            return False
        if n != d * quotient + remainder:
            return False
        return supported == (remainder == 0)

    match = _PRIME_CLAIM.match(claim)
    if match:
        value = int(match.group(1))
        factor = _PRIME_FACTOR.match(evidence)
        if factor:
            n, p, q = (int(part) for part in factor.groups())
            if n != value or p < 2 or q < 2 or p * q != n:
                return False
            return supported is False  # a proper factorisation refutes primality
        search = _PRIME_SEARCH.match(evidence)
        if not search:
            return False
        n, limit = (int(part) for part in search.groups())
        if n != value or limit != math.isqrt(value):
            return False
        return supported == _is_prime(value)
    return False


_PRIMES: tuple[int, ...] = tuple(value for value in range(53, 4001) if _is_prime(value))


def _prob_sum(rng: random.Random) -> dict[str, Any] | None:
    a, b = rng.randint(12, 98), rng.randint(12, 98)
    total = a + b
    delta = 0 if rng.random() < 0.5 else rng.choice([-3, -2, -1, 1, 2, 3])
    state = f"Claim: the sum of {a} and {b} is {total + delta}.\nEvidence: {a} + {b} = {total}."
    options, gold = _shuffled(rng, PROBABILITY_OPTIONS, 0 if delta == 0 else 1)
    return make_row(
        "probability", state, options, {"gold": gold},
        generator="probability_sum", verified_by="rule:sum_equality",
    )


def _prob_divisibility(rng: random.Random) -> dict[str, Any] | None:
    divisor = rng.randint(3, 12)
    quotient = rng.randint(4, 60)
    # Half divisible, half not: a binary head trained on 80/20 evidence is a
    # prior, not a decision rule.
    remainder = 0 if rng.random() < 0.5 else rng.randint(1, divisor - 1)
    value = divisor * quotient + remainder
    state = (
        f"Claim: {value} is divisible by {divisor}.\n"
        f"Evidence: {value} = {divisor} × {quotient} + {remainder}."
    )
    options, gold = _shuffled(rng, PROBABILITY_OPTIONS, 0 if remainder == 0 else 1)
    return make_row(
        "probability", state, options, {"gold": gold},
        generator="probability_divisibility", verified_by="rule:division_remainder",
    )


def _prob_primality(rng: random.Random) -> dict[str, Any] | None:
    if rng.random() < 0.5:
        value = rng.choice(_PRIMES)
        state = (
            f"Claim: {value} is prime.\n"
            f"Evidence: {value} has no divisor between 2 and {math.isqrt(value)}."
        )
    else:
        p, q = rng.randint(3, 43), rng.randint(3, 43)
        value = p * q
        state = f"Claim: {value} is prime.\nEvidence: {value} = {p} × {q}."
    options, gold = _shuffled(rng, PROBABILITY_OPTIONS, 0 if _is_prime(value) else 1)
    return make_row(
        "probability", state, options, {"gold": gold},
        generator="probability_primality", verified_by="rule:primality",
    )


def gen_probability(rng: random.Random, count: int) -> list[Candidate]:
    builders = (_prob_sum, _prob_divisibility, _prob_primality)
    return _fill(rng, count, lambda r: r.choice(builders)(r), verify_probability)


# ---------------------------------------------------------------------------
# abstention: is the decisive fact present?
# ---------------------------------------------------------------------------

CAPITALS: tuple[tuple[str, str, str], ...] = (
    ("Lisbon", "Portugal", "the Tagus estuary"),
    ("Oslo", "Norway", "the Oslofjord"),
    ("Nairobi", "Kenya", "the Nairobi River"),
    ("Ottawa", "Canada", "the Ottawa River"),
    ("Canberra", "Australia", "Lake Burley Griffin"),
    ("Wellington", "New Zealand", "Wellington Harbour"),
    ("Bern", "Switzerland", "the Aare"),
    ("Vienna", "Austria", "the Danube"),
    ("Helsinki", "Finland", "the Gulf of Finland"),
    ("Reykjavik", "Iceland", "Faxafloi bay"),
    ("Brasilia", "Brazil", "the Paranoa basin"),
    ("Pretoria", "South Africa", "the Apies River"),
    ("Amsterdam", "the Netherlands", "the IJ"),
    ("Copenhagen", "Denmark", "the Oresund"),
    ("Stockholm", "Sweden", "Lake Malaren"),
    ("Warsaw", "Poland", "the Vistula"),
    ("Prague", "Czechia", "the Vltava"),
    ("Budapest", "Hungary", "the Danube"),
)
_CAPITAL_FACT = "{city} is the capital of {country}."
_QUESTION = "Which country is {city} the capital of?"


def verify_abstention(row: dict[str, Any]) -> bool:
    """Check the gold against whether the decisive sentence is actually present."""
    state = row["state"]
    match = re.search(r"Question: Which country is (.+?) the capital of\?$", state)
    if not match:
        return False
    city = match.group(1)
    lookup = {name: country for name, country, _ in CAPITALS}
    country = lookup.get(city)
    if country is None:
        return False
    decisive = _CAPITAL_FACT.format(city=city, country=country)
    present = decisive in state
    gold_option = row["options"][row["labels"]["gold"]]
    if set(row["options"]) != set(ABSTENTION_OPTIONS):
        return False
    return gold_option == ABSTENTION_OPTIONS[0] if present else gold_option == ABSTENTION_OPTIONS[1]


FILLERS: tuple[str, ...] = (
    "The city sits on {water} and has been continuously inhabited for centuries.",
    "Its historic centre is a protected heritage district.",
    "The metropolitan area is home to several universities and museums.",
    "Municipal records describe a period of rapid growth in the last century.",
    "The local economy mixes public administration, services and logistics.",
    "A tram network connects the older districts with the outer suburbs.",
    "The port handles both freight and a growing volume of regional tourism.",
    "Annual rainfall is concentrated in two distinct seasons.",
    "Several national institutions moved their headquarters there in the 1960s.",
    "The city hosts an international film festival every autumn.",
    "A ring road built in the 1970s still shapes commuting patterns.",
    "The central station was rebuilt after a fire in the nineteenth century.",
    "Local archives record a long history of shipbuilding and trade.",
    "A university hospital and three research institutes anchor the north side.",
    "The old market square hosts a weekly farmers' market.",
    "Regional rail electrification was completed in stages over two decades.",
)


def gen_abstention(rng: random.Random, count: int) -> list[Candidate]:
    def builder(sufficient: bool):
        def build(r: random.Random) -> dict[str, Any] | None:
            city, country, water = CAPITALS[r.randrange(len(CAPITALS))]
            sentences = [filler.format(water=water) for filler in r.sample(FILLERS, 2)]
            if sufficient:
                sentences.insert(
                    r.randrange(len(sentences) + 1),
                    _CAPITAL_FACT.format(city=city, country=country),
                )
            state = (
                "Context: " + " ".join(sentences)
                + "\n\nQuestion: " + _QUESTION.format(city=city)
            )
            options, gold = _shuffled(r, ABSTENTION_OPTIONS, 0 if sufficient else 1)
            return make_row(
                "abstention", state, options, {"gold": gold},
                generator="abstention_evidence", verified_by="rule:decisive_fact_present",
            )

        return build

    # Build the two branches separately and interleave them. Drawing 50/50 and
    # deduplicating afterwards drifts to 62/38 because the insufficient branch
    # has a smaller unique space, and a binary head trained on that is a prior.
    half = count // 2
    yes = _fill(rng, half, builder(True), verify_abstention)
    no = _fill(rng, count - half, builder(False), verify_abstention)
    out: list[Candidate] = []
    for index in range(max(len(yes), len(no))):
        if index < len(yes):
            out.append(yes[index])
        if index < len(no):
            out.append(no[index])
    return out[:count]


# ---------------------------------------------------------------------------
# choice: multi-step arithmetic with computed distractors
# ---------------------------------------------------------------------------

_CRATES = re.compile(
    r"^A warehouse ships (\d+) crates in the morning and (\d+) crates in the "
    r"afternoon, then returns (\d+) damaged crates\. How many crates remain\?$"
)
_BUDGET = re.compile(
    r"^A team has (\d+) dollars of budget\. It spends (\d+) dollars on hardware "
    r"and (\d+) dollars on software\. How many dollars are left\?$"
)
_PAGES = re.compile(
    r"^A student reads (\d+) pages on Monday, (\d+) pages on Tuesday and (\d+) "
    r"pages on Wednesday\. How many pages were read in total\?$"
)


def _answer_choice(state: str) -> int | None:
    match = _CRATES.match(state)
    if match:
        a, b, c = (int(value) for value in match.groups())
        return a + b - c
    match = _BUDGET.match(state)
    if match:
        a, b, c = (int(value) for value in match.groups())
        return a - b - c
    match = _PAGES.match(state)
    if match:
        a, b, c = (int(value) for value in match.groups())
        return a + b + c
    return None


def verify_choice(row: dict[str, Any]) -> bool:
    expected = _answer_choice(row["state"])
    if expected is None:
        return False
    options = row["options"]
    gold = row["labels"]["gold"]
    if not isinstance(gold, int) or not 0 <= gold < len(options):
        return False
    try:
        values = [int(option) for option in options]
    except ValueError:
        return False
    # Exactly one option may equal the computed answer, and it must be the gold.
    return values.count(expected) == 1 and values[gold] == expected


def _distractors(rng: random.Random, answer: int, candidates: Iterable[int]) -> list[int] | None:
    pool = [value for value in candidates if value != answer and value >= 0]
    rng.shuffle(pool)
    picked: list[int] = []
    for value in pool:
        if value not in picked:
            picked.append(value)
        if len(picked) == 3:
            return picked
    # Fall back to nearby integers that are still wrong.
    offset = 1
    while len(picked) < 3:
        for value in (answer - offset, answer + offset):
            if value != answer and value >= 0 and value not in picked:
                picked.append(value)
            if len(picked) == 3:
                break
        offset += 1
        if offset > 50:
            return None
    return picked[:3]


def gen_choice(rng: random.Random, count: int) -> list[Candidate]:
    def build(r: random.Random) -> dict[str, Any] | None:
        template = r.choice(("crates", "budget", "pages"))
        if template == "crates":
            a, b = r.randint(18, 92), r.randint(11, 79)
            c = r.randint(1, min(a + b - 1, 25))
            answer = a + b - c
            state = (
                f"A warehouse ships {a} crates in the morning and {b} crates in "
                f"the afternoon, then returns {c} damaged crates. "
                f"How many crates remain?"
            )
            candidates = [a + b, a - b - c, a + b - c - 1, a + b - c + 1, a + b + c]
            goal = "Select the number of crates that remain."
            slip = "forgot the returned crates"
        elif template == "budget":
            a = r.randint(400, 900)
            b = r.randint(80, a // 2)
            c = r.randint(60, max(61, a - b))
            answer = a - b - c
            state = (
                f"A team has {a} dollars of budget. It spends {b} dollars on "
                f"hardware and {c} dollars on software. How many dollars are left?"
            )
            candidates = [a - b, a + b - c, a - b + c, a - b - c - 1, a - b - c + 1]
            goal = "Select the remaining budget."
            slip = "wrong sign on a spend"
        else:
            a, b, c = r.randint(12, 60), r.randint(12, 60), r.randint(12, 60)
            answer = a + b + c
            state = (
                f"A student reads {a} pages on Monday, {b} pages on Tuesday and "
                f"{c} pages on Wednesday. How many pages were read in total?"
            )
            candidates = [a + b, max(0, a * b - c), a + b + c - 10, a + b + c + 10, a + b + c - 1]
            goal = "Select the total number of pages read."
            slip = "dropped one day"
        if answer < 0:
            return None
        wrong = _distractors(r, answer, candidates)
        if not wrong:
            return None
        options, gold = _shuffled(r, [str(value) for value in [answer, *wrong]], 0)
        return make_row(
            "choice", state, options, {"gold": gold}, goal=goal,
            generator=f"choice_{template}", verified_by="rule:recomputed_arithmetic",
            extra={"distractor_source": slip},
        )

    return _fill(rng, count, build, verify_choice)


# ---------------------------------------------------------------------------
# scoring: verified rubric coverage
# ---------------------------------------------------------------------------

RUBRIC_TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("a cloud migration plan", (
        "a rollback plan", "data residency review", "a cost ceiling",
        "a cutover window", "an owner per workload", "post-migration validation")),
    ("an incident postmortem", (
        "a timeline of events", "a root cause", "owned action items",
        "customer impact", "detection gaps", "a follow-up review date")),
    ("a vendor security review", (
        "encryption at rest", "audit logging", "key rotation",
        "an incident contact", "a data processing agreement", "a penetration test report")),
    ("a hiring loop", (
        "a written scorecard", "a structured interview", "a debrief owner",
        "a defined level", "a diverse panel", "a candidate feedback step")),
    ("a data retention policy", (
        "a retention period", "a deletion procedure", "an audit trail",
        "a legal hold rule", "a named owner", "a review cadence")),
    ("a release checklist", (
        "a rollback step", "a canary stage", "a sign-off",
        "a monitoring plan", "a change log entry", "a communication plan")),
    ("a customer escalation", (
        "an impact summary", "a workaround", "a named owner",
        "a resolution timeline", "a root cause hypothesis", "a follow-up commitment")),
    ("a quarterly plan", (
        "a measurable goal", "a budget", "a review date",
        "a named owner", "a dependency list", "a risk register")),
    ("a disaster recovery drill", (
        "a recovery time objective", "a failover runbook", "a communication tree",
        "a data integrity check", "a rollback path", "a lessons-learned review")),
    ("a procurement decision", (
        "evaluation criteria", "a total cost estimate", "a security assessment",
        "a reference check", "an exit clause", "an approval owner")),
    ("a board update", (
        "a revenue summary", "a hiring update", "a risk section",
        "a cash position", "a decision request", "a next-quarter outlook")),
    ("an accessibility review", (
        "keyboard navigation", "screen-reader labels", "colour contrast",
        "focus order", "an audit report", "a remediation owner")),
    ("a model evaluation report", (
        "a held-out set description", "a metric definition", "a baseline comparison",
        "an error analysis", "a limitations section", "a reproducibility note")),
    ("a data pipeline design", (
        "a schema contract", "an idempotency guarantee", "a backfill plan",
        "a monitoring alert", "a retention rule", "an ownership model")),
    ("a support macro", (
        "a greeting", "a verification step", "a resolution path",
        "an escalation rule", "a closing summary", "a tone guideline")),
    ("a sales proposal", (
        "a problem statement", "a scoped deliverable", "a price",
        "a timeline", "an acceptance criterion", "a renewal term")),
    ("a security incident response", (
        "a containment step", "an evidence log", "a notification list",
        "a recovery plan", "a legal review", "a post-incident report")),
    ("a training curriculum", (
        "a learning objective", "an assessment method", "a prerequisite",
        "a time budget", "a feedback loop", "a refresher cadence")),
    ("a contract review", (
        "a scope clause", "a liability cap", "a termination right",
        "a payment term", "a data ownership clause", "a dispute process")),
    ("a quality audit", (
        "a sampling method", "a defect taxonomy", "a severity scale",
        "a remediation owner", "a re-audit date", "a reporting format")),
)


def verify_scoring(row: dict[str, Any]) -> bool:
    """Recount the required points present in each option and compare to scores."""
    state = row["state"]
    points = re.findall(r"^- (.+)$", state, flags=re.MULTILINE)
    if len(points) != 3:
        return False
    scores = row["labels"]["scores"]
    options = row["options"]
    if len(scores) != len(options):
        return False
    for option, score in zip(options, scores):
        present = sum(1 for point in points if point.lower() in option.lower())
        if abs(float(score) - present / len(points)) > 1e-9:
            return False
    return True


_COVER_PHRASES: tuple[str, ...] = (
    "For {topic}, the response addresses {points}.",
    "The response covers {points} for {topic}.",
    "On {topic}, it addresses {points}.",
    "The answer mentions {points} for {topic}.",
)


def gen_scoring(rng: random.Random, count: int) -> list[Candidate]:
    def build(r: random.Random) -> dict[str, Any] | None:
        topic, pool = r.choice(RUBRIC_TOPICS)
        points = r.sample(list(pool), 3)
        r.shuffle(points)
        k_values = sorted(r.sample([0, 1, 2, 3], 3))
        options: list[str] = []
        scores: list[float] = []
        phrase = r.choice(_COVER_PHRASES)
        for k in k_values:
            if k == 0:
                text = f"The response does not address the requirements for {topic}."
            else:
                mentioned = list(points[:k])
                r.shuffle(mentioned)
                text = phrase.format(topic=topic, points=", ".join(mentioned))
            options.append(text)
            scores.append(k / 3.0)
        state = (
            f"Required points for {topic}:\n"
            + "\n".join(f"- {point}" for point in points)
        )
        order = list(range(len(options)))
        r.shuffle(order)
        options = [options[index] for index in order]
        scores = [scores[index] for index in order]
        return make_row(
            "scoring", state, options, {"scores": scores},
            goal=f"Rate how completely the response covers the required points for {topic}, from 0 to 1.",
            generator="scoring_rubric", verified_by="rule:rubric_coverage_count",
        )

    return _fill(rng, count, build, verify_scoring)


GENERATORS: dict[str, Callable[[random.Random, int], list[Candidate]]] = {
    "probability": gen_probability,
    "abstention": gen_abstention,
    "choice": gen_choice,
    "scoring": gen_scoring,
}


# ---------------------------------------------------------------------------
# Budgeting, dedup and decontamination
# ---------------------------------------------------------------------------


def plan_budget(
    real_counts: Mapping[str, int],
    *,
    max_share: float = 0.10,
    max_family_share: float = 0.20,
    weights: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """Decide how many synthetic rows each supported family may contribute.

    ``max_share`` is the fraction of the *final merged* training set, i.e.
    ``synthetic / (real + synthetic)``. That is how a data mix is normally
    quoted ("10% of the training data"), so it must not silently mean 10% of the
    real rows (which is 9.09% of the merged set).

    The overall cap binds first; the per-family cap stops one family from being
    flooded just because it is cheap to generate.
    """
    if not 0.0 <= max_share < 1.0:
        raise ValueError("max_share must be in [0, 1)")
    if not 0.0 <= max_family_share < 1.0:
        raise ValueError("max_family_share must be in [0, 1)")
    total_real = sum(real_counts.get(family, 0) for family in real_counts)
    budget = int(math.floor(total_real * max_share / (1.0 - max_share)))
    available = {
        family: int(
            math.floor(real_counts.get(family, 0) * max_family_share / (1.0 - max_family_share))
        )
        for family in SUPPORTED_FAMILIES
        if real_counts.get(family, 0) > 0
    }
    if not available or budget <= 0:
        return {}
    weight = {family: max(0.0, float((weights or {}).get(family, 1.0))) for family in available}
    if not any(weight.values()):
        raise ValueError("family weights must not all be zero")
    # Proportional to the real family size, scaled by the optional weight.
    shares = {family: real_counts[family] * weight[family] for family in available}
    scale = sum(shares.values())
    plan = {family: int(math.floor(budget * shares[family] / scale)) for family in available}
    for family in available:
        plan[family] = min(plan[family], available[family])
    # Distribute the remainder (if any) to families that still have room.
    remaining = min(budget, sum(available.values())) - sum(plan.values())
    order = sorted(available, key=lambda family: shares[family], reverse=True)
    while remaining > 0:
        progressed = False
        for family in order:
            if remaining <= 0:
                break
            if plan[family] < available[family]:
                plan[family] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return {family: count for family, count in plan.items() if count > 0}


def row_key(row: Mapping[str, Any]) -> tuple[str, str, str, tuple[str, ...]]:
    return (
        str(row.get("family")),
        str(row.get("goal")),
        str(row.get("state")),
        tuple(str(option) for option in row.get("options") or ()),
    )


_CARRIERS: frozenset[str] = frozenset(PROBABILITY_OPTIONS + ABSTENTION_OPTIONS)


def shingle_text(row: Mapping[str, Any]) -> str:
    """Text used for decontamination.

    The two listwise families share *fixed option carriers* across the whole
    corpus by design ("the claim is supported by the evidence"). Shingling those
    would flag every probability/abstention row as a duplicate of every other,
    which is noise, not contamination. Only content options are shingled.
    """
    parts = [str(row.get("state", ""))]
    for option in row.get("options") or ():
        text = str(option)
        if text in _CARRIERS:
            continue
        parts.append(text)
    return " ".join(parts)


def grams(text: str, size: int = 13) -> set[int]:
    """Hashed word n-grams (64-bit, collision-tolerant for decontamination)."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < size:
        return set()
    out: set[int] = set()
    for start in range(len(words) - size + 1):
        chunk = " ".join(words[start : start + size])
        out.add(int.from_bytes(hashlib.blake2b(chunk.encode(), digest_size=8).digest(), "big"))
    return out


def decontaminate(
    rows: Sequence[dict[str, Any]],
    reference_rows: Iterable[Mapping[str, Any]],
    *,
    size: int = 13,
    chunk: int = 1500,
) -> tuple[list[dict[str, Any]], int]:
    """Drop synthetic rows that share a word n-gram with a reference row.

    Reference rows are processed in chunks so memory stays bounded on a 12 GB
    CPU box. Every reference row is seen, so this is complete, not sampled.
    """
    if not rows:
        return [], 0
    alive = [True] * len(rows)
    row_grams = [grams(shingle_text(row), size) for row in rows]
    buffer: list[Mapping[str, Any]] = []
    dropped = 0

    def flush() -> None:
        nonlocal dropped
        if not buffer:
            return
        reference: set[int] = set()
        for item in buffer:
            reference |= grams(shingle_text(item), size)
        if reference:
            for index, gram_set in enumerate(row_grams):
                if alive[index] and not gram_set.isdisjoint(reference):
                    alive[index] = False
                    dropped += 1
        buffer.clear()

    for item in reference_rows:
        buffer.append(item)
        if len(buffer) >= chunk:
            flush()
    flush()
    kept = [row for row, keep in zip(rows, alive) if keep]
    return kept, dropped


# ---------------------------------------------------------------------------
# Teacher-ingested rows (real distillation, when a teacher transcript exists)
# ---------------------------------------------------------------------------


def ingest_teacher(
    records: Iterable[Mapping[str, Any]],
    *,
    require_agreement: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Validate teacher-labelled rows for the supported families.

    A record needs ``family``, ``goal``, ``state``, ``options`` and ``labels``.
    ``risk`` and ``preference`` are refused even when a teacher produced them:
    safety labels must be human, and preference needs a real human judgement.
    Optional ``teacher_probs`` are kept for a future soft-label loss but are not
    consumed by the current hard-label SFT objective.
    """
    from .data import validate_corpus_row

    kept: list[dict[str, Any]] = []
    stats = {"records": 0, "kept": 0, "forbidden_family": 0, "invalid": 0, "disagreement": 0}
    for record in records:
        stats["records"] += 1
        family = record.get("family")
        if family in FORBIDDEN_FAMILIES:
            stats["forbidden_family"] += 1
            continue
        if family not in SUPPORTED_FAMILIES:
            stats["invalid"] += 1
            continue
        row = make_row(
            str(family),
            str(record.get("state", "")),
            [str(option) for option in record.get("options") or ()],
            record.get("labels") or {},
            goal=str(record.get("goal") or "") or None,
            generator="teacher",
            verified_by="teacher:agreement",
            extra={
                "teacher_probs": record.get("teacher_probs"),
                "teacher_model": record.get("teacher_model"),
            },
        )
        if row is None:
            stats["invalid"] += 1
            continue
        try:
            validate_corpus_row(row)
        except Exception:
            stats["invalid"] += 1
            continue
        probs = record.get("teacher_probs")
        checked = False
        if require_agreement and isinstance(probs, list) and probs:
            try:
                values = [float(value) for value in probs]
            except (TypeError, ValueError):
                stats["invalid"] += 1
                continue
            if len(values) != len(row["options"]) or abs(sum(values) - 1.0) > 1e-2:
                stats["invalid"] += 1
                continue
            best = max(range(len(values)), key=values.__getitem__)
            if best != row["labels"].get("gold"):
                stats["disagreement"] += 1
                continue
            checked = True
        # Be explicit: a hard teacher label with no probabilities was not checked
        # against anything, so it must not claim "agreement".
        row["verified_by"] = "teacher:agreement" if checked else "teacher:label_only"
        row["provenance"] = "teacher"
        kept.append(row)
        stats["kept"] += 1
    return kept, stats


@dataclass
class GenerationReport:
    per_generator: dict[str, dict[str, int]] = field(default_factory=dict)
    plan: dict[str, int] = field(default_factory=dict)
    teacher: dict[str, int] = field(default_factory=dict)
    duplicate: int = 0
    decontaminated: int = 0
    final_counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan,
            "final_counts": self.final_counts,
            "per_generator": self.per_generator,
            "teacher": self.teacher,
            "duplicate": self.duplicate,
            "decontaminated": self.decontaminated,
        }


def generate(
    real_counts: Mapping[str, int],
    *,
    seed: int = 20261203,
    max_share: float = 0.10,
    max_family_share: float = 0.20,
    weights: Mapping[str, float] | None = None,
    teacher_rows: Sequence[dict[str, Any]] | None = None,
    reference_rows: Sequence[Mapping[str, Any]] | None = None,
    decontam_size: int = 13,
) -> tuple[list[dict[str, Any]], GenerationReport]:
    """Generate a capped, deduplicated, decontaminated synthetic training set."""
    report = GenerationReport()
    plan = plan_budget(
        real_counts,
        max_share=max_share,
        max_family_share=max_family_share,
        weights=weights,
    )
    report.plan = plan

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, tuple[str, ...]]] = set()

    teacher = list(teacher_rows or [])
    if teacher:
        accepted: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for row in teacher:
            family = row.get("family")
            if family not in plan:
                continue
            if counts.get(family, 0) >= plan[family]:
                continue
            counts[family] = counts.get(family, 0) + 1
            accepted.append(row)
        rows.extend(accepted)
        report.teacher = {"ingested": len(accepted), "offered": len(teacher)}

    for family, target in plan.items():
        remaining = target - sum(1 for row in rows if row["family"] == family)
        if remaining <= 0:
            continue
        candidates = GENERATORS[family](random.Random(f"{seed}:{family}"), remaining)
        stats = GenStats()
        for candidate in candidates:
            stats.generated += 1
            try:
                valid = candidate.verify(candidate.row)
            except Exception:
                valid = False
            if not valid:
                stats.rejected_verify += 1
                continue
            key = row_key(candidate.row)
            if key in seen:
                stats.rejected_duplicate += 1
                continue
            seen.add(key)
            rows.append(candidate.row)
            stats.kept += 1
        report.per_generator[family] = stats.as_dict()

    if reference_rows:
        rows, dropped = decontaminate(rows, reference_rows, size=decontam_size)
        report.decontaminated = dropped

    report.duplicate = sum(stats["rejected_duplicate"] for stats in report.per_generator.values())
    report.final_counts = {
        family: sum(1 for row in rows if row["family"] == family)
        for family in sorted({row["family"] for row in rows})
    }
    rows.sort(key=lambda row: row["id"])
    return rows, report
