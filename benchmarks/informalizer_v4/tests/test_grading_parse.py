"""Grader answers parse strictly, and verdicts follow the escalation rules."""

import json

from benchmarks.informalizer_v4.verdicts import (
    Outcome,
    audited,
    decide,
    majority,
    needs_escalation,
    outcome_from_answers,
    parse_verdict,
)


def answer(verdict: str, category: str = "dropped_hypothesis") -> str:
    """A grader answer in the requested format."""
    issues = (
        []
        if verdict == "faithful"
        else [{"category": category, "location": "h", "explanation": "x"}]
    )
    return json.dumps({"verdict": verdict, "issues": issues, "summary": "s"})


def test_valid_answers_parse() -> None:
    """Verdict, issues and summary are read; a fenced answer is accepted."""
    parsed = parse_verdict(answer("wrong"))
    assert parsed is not None
    assert parsed["verdict"] == "wrong"
    assert parsed["issues"][0]["category"] == "dropped_hypothesis"
    assert not parsed["unexplained"]
    fenced = parse_verdict("```json\n" + answer("faithful") + "\n```")
    assert fenced is not None and fenced["verdict"] == "faithful"


def test_invalid_answers_are_rejected() -> None:
    """No JSON, an unknown verdict, or no answer gives no vote."""
    assert parse_verdict(None) is None
    assert parse_verdict("faithful") is None
    assert parse_verdict(json.dumps({"verdict": "mostly fine"})) is None


def test_unknown_category_and_missing_issues_are_marked() -> None:
    """An unknown category becomes ``other``; a bare non-faithful verdict is flagged."""
    parsed = parse_verdict(answer("incomplete", category="style"))
    assert parsed is not None and parsed["issues"][0]["category"] == "other"
    bare = parse_verdict(json.dumps({"verdict": "wrong"}))
    assert bare is not None and bare["unexplained"]


def test_majority_breaks_ties_towards_the_more_severe_verdict() -> None:
    """A tie is resolved to the more severe verdict and reported."""
    assert majority(["wrong", "faithful", "faithful"]) == ("faithful", False)
    assert majority(["wrong", "faithful"]) == ("wrong", True)
    assert majority(["incomplete", "faithful"]) == ("incomplete", True)


def vote(verdict: str) -> dict:
    """A parsed vote."""
    parsed = parse_verdict(answer(verdict))
    assert parsed is not None
    return parsed


def test_decision_rules() -> None:
    """Unflagged passes; a passed review clears; a failed review needs three votes."""
    assert decide(Outcome("a", first_pass=[vote("faithful")]), 3).final == "faithful"
    assert decide(Outcome("b"), 3).final == "unresolved"
    cleared = Outcome("c", first_pass=[vote("wrong")], review=[vote("faithful")])
    assert decide(cleared, 3).final == "faithful"
    pending = Outcome("d", first_pass=[vote("wrong")], review=[vote("wrong")])
    assert needs_escalation(pending, 3) == 2
    assert decide(pending, 3).final == "unresolved"
    pending.review += [vote("faithful"), vote("wrong")]
    assert decide(pending, 3).final == "wrong"
    audited_item = Outcome("e", first_pass=[vote("faithful")], audited=True)
    assert decide(audited_item, 3).final == "unresolved"


def test_audit_draw_is_stable_and_near_its_fraction() -> None:
    """The audit draw depends only on the item and the seed."""
    items = [f"item{i}" for i in range(4000)]
    chosen = [item for item in items if audited(item, 0.05, 7)]
    assert chosen == [item for item in items if audited(item, 0.05, 7)]
    assert 140 < len(chosen) < 260
    assert not any(audited(item, 0.0, 7) for item in items)


def test_outcome_rebuilt_from_answers() -> None:
    """Journaled answers rebuild the same decision as the live grading."""
    answers = {
        "first:x:0": answer("wrong"),
        "review:x:0": answer("wrong"),
        "review:x:1": answer("incomplete", "vague"),
        "review:x:2": answer("wrong"),
    }
    rebuilt = outcome_from_answers("x", answers, 1, 3, audit=False)
    assert rebuilt.flagged and rebuilt.final == "wrong"
    unflagged = outcome_from_answers(
        "y", {"first:y:0": answer("faithful")}, 1, 3, audit=True
    )
    assert unflagged.audited and unflagged.final == "unresolved"
    empty = outcome_from_answers("z", {}, 1, 3, audit=True)
    assert not empty.audited and empty.final == "unresolved"
