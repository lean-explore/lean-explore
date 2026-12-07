"""Read grader answers and combine them into final verdicts.

The first pass grades every description once (or ``votes`` times) and flags
it when any vote is not faithful. The reviewer grades every flagged
description and an audit of unflagged ones, chosen at random, without seeing
the first pass's verdict. A review that is not faithful is escalated to
further reviewer votes, and the majority decides, ties going to the more
severe verdict and marked as disputed. An item whose review never yields a
usable answer is ``unresolved`` and is counted as wrong in conservative
figures.
"""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import sha256_text

VERDICTS = ("faithful", "incomplete", "wrong")
SEVERITY = {"faithful": 0, "incomplete": 1, "wrong": 2}
CATEGORIES = frozenset(
    {
        "dropped_hypothesis",
        "added_hypothesis",
        "structure",
        "quantifier",
        "direction",
        "object_or_formula",
        "definition_body",
        "generated_form",
        "added_claim",
        "missing_conclusion",
        "missing_definition",
        "vague",
        "other",
    }
)
PROMPTS = Path(__file__).parent / "prompts"


def render(template: str, packet: str, description: str) -> str:
    """Fill a grading prompt; placeholders are replaced, not formatted."""
    rubric = (PROMPTS / "rubric.txt").read_text(encoding="utf-8").strip()
    return (
        template.replace("<<RUBRIC>>", rubric)
        .replace("<<PACKET>>", packet)
        .replace("<<DESCRIPTION>>", description.strip())
    )


def template(name: str) -> str:
    """Read a grading prompt template."""
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")


def _json_object(text: str) -> dict[str, Any] | None:
    """The JSON object in an answer, allowing a code fence around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_verdict(text: str | None) -> dict[str, Any] | None:
    """Read one grader answer.

    Returns:
        ``verdict``, ``issues`` (each with a known category, or ``other``)
        and ``summary``; None when the answer has no valid verdict. Such an
        answer is retried within the stage's attempt limits (see
        ``is_verdict``); an item whose answers never parse stays unresolved.
    """
    if not text:
        return None
    value = _json_object(text)
    if value is None:
        return None
    verdict = str(value.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        return None
    issues = []
    for issue in value.get("issues") or []:
        if isinstance(issue, dict):
            category = str(issue.get("category", "other")).strip().lower()
            issues.append(
                {
                    "category": category if category in CATEGORIES else "other",
                    "location": str(issue.get("location", "")),
                    "explanation": str(issue.get("explanation", "")),
                }
            )
    return {
        "verdict": verdict,
        "issues": issues,
        "summary": str(value.get("summary", "")),
        "unexplained": verdict != "faithful" and not issues,
    }


def is_verdict(text: str) -> bool:
    """Whether a grader answer holds a valid verdict; others are retried."""
    return parse_verdict(text) is not None


def majority(verdicts: Sequence[str]) -> tuple[str, bool]:
    """Return the majority verdict and whether the vote was tied."""
    counts = Counter(verdicts)
    best = max(counts.values())
    tied = [verdict for verdict, count in counts.items() if count == best]
    return max(tied, key=lambda verdict: SEVERITY[verdict]), len(tied) > 1


def audited(item: str, fraction: float, seed: int) -> bool:
    """Whether an unflagged item is in the random audit.

    The draw depends only on the item and the seed, so a staged run that
    grades more items keeps every earlier audit decision.
    """
    uniform = int(sha256_text(f"{seed}:{item}")[:12], 16) / float(16**12)
    return uniform < fraction


@dataclass
class Outcome:
    """Everything decided about one graded description."""

    item: str
    first_pass: list[dict[str, Any]] = field(default_factory=list)
    review: list[dict[str, Any]] = field(default_factory=list)
    flagged: bool = False
    audited: bool = False
    final: str = "unresolved"
    disputed: bool = False

    def as_record(self) -> dict[str, Any]:
        """JSON form."""
        return {
            "item": self.item,
            "flagged": self.flagged,
            "audited": self.audited,
            "final": self.final,
            "disputed": self.disputed,
            "first_pass": self.first_pass,
            "review": self.review,
        }


def decide(outcome: Outcome, escalation_votes: int) -> Outcome:
    """Set the final verdict from the votes an outcome holds.

    Args:
        outcome: The item's first-pass and review votes.
        escalation_votes: Reviewer votes required once a review is not
            faithful.

    Returns:
        The same outcome with ``final`` and ``disputed`` set.
    """
    if not outcome.first_pass:
        outcome.final = "unresolved"
        return outcome
    outcome.flagged = any(v["verdict"] != "faithful" for v in outcome.first_pass)
    if not outcome.flagged and not outcome.audited:
        outcome.final = "faithful"
        return outcome
    votes = [vote["verdict"] for vote in outcome.review]
    if not votes:
        outcome.final = "unresolved"
    elif votes[0] == "faithful" and len(votes) == 1:
        outcome.final = "faithful"
    elif len(votes) < escalation_votes:
        outcome.final = "unresolved"
    else:
        outcome.final, outcome.disputed = majority(votes[:escalation_votes])
    return outcome


def needs_escalation(outcome: Outcome, escalation_votes: int) -> int:
    """Number of further reviewer votes an item needs."""
    if not outcome.review or outcome.review[0]["verdict"] == "faithful":
        return 0
    return max(0, escalation_votes - len(outcome.review))


def outcome_from_answers(
    item: str,
    answers: Mapping[str, str | None],
    first_votes: int,
    escalation_votes: int,
    audit: bool,
) -> Outcome:
    """Rebuild an item's outcome from journaled answers, by request key."""
    outcome = Outcome(item, audited=False)
    for vote in range(first_votes):
        parsed = parse_verdict(answers.get(f"first:{item}:{vote}"))
        if parsed is not None:
            outcome.first_pass.append(parsed)
    flagged = any(v["verdict"] != "faithful" for v in outcome.first_pass)
    outcome.audited = audit and bool(outcome.first_pass) and not flagged
    for vote in range(escalation_votes):
        parsed = parse_verdict(answers.get(f"review:{item}:{vote}"))
        if parsed is None:
            break
        outcome.review.append(parsed)
        if vote == 0 and parsed["verdict"] == "faithful":
            break
    return decide(outcome, escalation_votes)
