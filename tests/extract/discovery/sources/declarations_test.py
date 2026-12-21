"""Tests for the summary of parsed declarations."""

import dataclasses

from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import (
    MAX_KEPT_STATEMENTS,
    SUMMARY_LIMITS,
    SUMMARY_VERSION,
    DeclarationSummary,
    is_current_summary,
    refusal_limits,
)
from lean_explore.extract.discovery.sources.declarations import _spread


def _declaration(name, kind="theorem", text="theorem x : True := trivial", **extra):
    return {
        "name": name,
        "kind": kind,
        "file": extra.pop("file", "A.lean"),
        "generated": extra.pop("generated", False),
        "parent": extra.pop("parent", None),
        "signature_text": extra.pop("signature_text", f"{kind} {name} : True"),
        "text": text,
        "doc_text": extra.pop("doc_text", None),
        "modifiers": extra.pop("modifiers", []),
        "approximate": False,
    }


def _summarise(declarations, samples, sample_characters=50):
    summary = DeclarationSummary(samples, sample_characters)
    for declaration in declarations:
        summary.add(declaration)
    return summary.result()


def test_declaration_summary():
    """Authored declarations, sorries, documents and numbered names are counted."""
    declarations = [
        _declaration("A.one", doc_text="/-- doc -/"),
        _declaration("A.problem_12", text="theorem problem_12 : True := by sorry"),
        _declaration("A.two", kind="def", text="def two : Nat := 2"),
        _declaration("A.mk", kind="constructor", generated=True),
        _declaration("A.field", kind="field", parent=0, file="B.lean"),
        _declaration("A.hidden", modifiers=["private"], file="B.lean"),
        _declaration("A.notation", kind="notation"),
    ]
    summary = _summarise(declarations, samples=2)
    assert summary["declarations"] == 6
    assert summary["indexed_declarations"] == 4
    assert summary["theorems"] == 3
    assert summary["sorries"] == 1
    assert summary["documented"] == 1
    assert summary["numbered_name_share"] == round(1 / 6, 3)
    assert summary["samples"] == ["theorem A.one : True", "def A.two : True"]


def test_samples_are_truncated_and_skips_children():
    """Statements are one line, truncated, and never nested declarations."""
    declarations = [
        _declaration("A.long", signature_text="theorem long :\n  " + "a ∧ " * 40 + "b"),
        _declaration("A.child", parent=0),
    ]
    sample = _summarise(declarations, 5, 30)["samples"]
    assert len(sample) == 1
    assert len(sample[0]) == 30 and sample[0].endswith("...")
    assert "\n" not in sample[0]
    assert _summarise([], 3)["samples"] == []


def test_statements_lose_control_characters():
    """A statement cannot carry escape sequences or hidden characters into a prompt."""
    hostile = _declaration("A.x", signature_text="theorem x\x1b[2J :\u202e True\x00")
    assert _summarise([hostile], 1, 100)["samples"] == ["theorem x[2J : True"]


def test_no_samples_requested():
    """Asking for no statements returns none instead of dividing by zero."""
    assert _spread(["a", "b"], 0) == []
    summary = _summarise([_declaration("A.one")], 0)
    assert summary["samples"] == []


def test_statements_in_memory_are_bounded_and_stay_spread():
    """Many statements are thinned out evenly instead of being kept."""
    summary = DeclarationSummary(samples=4, sample_characters=50)
    total = 4 * MAX_KEPT_STATEMENTS
    most = 0
    for index in range(total):
        summary.add(_declaration(f"d{index}", signature_text=f"d{index}"))
        most = max(most, len(summary.statements))
    assert most <= MAX_KEPT_STATEMENTS + 1
    positions = [int(sample[1:]) for sample in summary.result()["samples"]]
    steps = [later - earlier for earlier, later in zip(positions, positions[1:])]
    assert positions[0] == 0 and all(abs(step - total / 4) < 20 for step in steps)


def test_a_refusal_stands_until_a_limit_is_raised():
    """A refused commit is due again under a higher limit, and only then."""
    settings = DiscoverySettings()
    parsed = {"summary_version": SUMMARY_VERSION}
    refused = {
        **parsed,
        "refused": "too-many-files",
        "limits": refusal_limits(settings),
    }
    assert is_current_summary(("c1", refused), "c1", settings)
    assert not is_current_summary(("c1", refused), "c2", settings)
    for name in SUMMARY_LIMITS:
        value = getattr(settings, name)
        higher = dataclasses.replace(settings, **{name: value + 1})
        assert not is_current_summary(("c1", refused), "c1", higher)
        assert is_current_summary(("c1", parsed), "c1", higher)
        lower = dataclasses.replace(settings, **{name: value - 1})
        assert is_current_summary(("c1", refused), "c1", lower)
