"""Tests for the summary of parsed declarations."""

from lean_explore.extract.discovery.sources import (
    sample_statements,
    summarise_declarations,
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


def test_summarise_declarations():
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
    summary = summarise_declarations(declarations, samples=2, sample_characters=50)
    assert summary["declarations"] == 6
    assert summary["indexed_declarations"] == 4
    assert summary["generated_declarations"] == 1
    assert summary["theorems"] == 3
    assert summary["sorries"] == 1
    assert summary["documented"] == 1
    assert summary["numbered_name_share"] == round(1 / 6, 3)
    assert summary["max_file_declarations"] == 4
    assert summary["samples"] == ["theorem A.one : True", "def A.two : True"]


def test_sample_statements_truncates_and_skips_children():
    """Statements are one line, truncated, and never nested declarations."""
    declarations = [
        _declaration("A.long", signature_text="theorem long :\n  " + "a ∧ " * 40 + "b"),
        _declaration("A.child", parent=0),
    ]
    sample = sample_statements(declarations, count=5, limit=30)
    assert len(sample) == 1
    assert len(sample[0]) == 30 and sample[0].endswith("...")
    assert "\n" not in sample[0]
    assert sample_statements([], 3, 30) == []


def test_statements_lose_control_characters():
    """A statement cannot carry escape sequences or hidden characters into a prompt."""
    hostile = _declaration("A.x", signature_text="theorem x\x1b[2J :\u202e True\x00")
    assert sample_statements([hostile], 1, 100) == ["theorem x[2J : True"]


def test_no_samples_requested():
    """Asking for no statements returns none instead of dividing by zero."""
    assert _spread(["a", "b"], 0) == []
    summary = summarise_declarations([_declaration("A.one")], 0, 50)
    assert summary["samples"] == []
