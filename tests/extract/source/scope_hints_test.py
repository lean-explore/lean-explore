"""Tests for the comments that point out what a statement relies on."""

import tempfile
from pathlib import Path

import pytest

from lean_explore.extract.informalize.substance import code_of, substance_digest
from lean_explore.extract.informalize.terms import TermIndex
from lean_explore.extract.source.scope_hints import (
    ALSO_IN_SCOPE,
    SHORTHAND,
    without_hints,
)

THEOREM = "theorem t (f : F) (a : α) : f a = f a ∧ m = m"


def _statement(scope: str) -> str:
    """What the parser writes for a theorem that follows some scope commands."""
    parser = pytest.importorskip("lean_source_parser")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "A.lean"
        path.write_text(f"{scope}\n{THEOREM} := by simp\n", encoding="utf-8")
        [declarations] = parser.parse_files([str(path)], statements=True)
    return declarations[-1]["statement"]


class TestHintsAreComments:
    """Hints inform the model and change nothing else."""

    SCOPE = (
        "namespace Set\nopen Function\nvariable {F α β : Type*} [FunLike F α β]\n"
        'local notation "m" => 1'
    )

    def test_existing_descriptions_stay_valid(self):
        """The code that a description depends on is the same without hints."""
        statement = _statement(self.SCOPE)

        assert ALSO_IN_SCOPE in statement and SHORTHAND in statement
        assert statement.endswith(THEOREM)
        assert code_of(statement) == code_of(without_hints(statement))
        assert without_hints(statement).count("\n") == statement.count("\n") - 2

    @pytest.mark.parametrize(
        "variables",
        [
            "{F α β : Type*} [FunLike F α β] (c : Char) (h : c = '\"')",
            '{F α β : Type*} [Tag β "x\ny" F]',
        ],
    )
    def test_strings_do_not_let_a_hint_out_of_its_comment(self, variables):
        """A quote character or a line break in a string is no exception."""
        statement = _statement(f"variable {variables}\ninclude h")
        plain = without_hints(statement)

        def digest(text: str) -> bytes:
            return substance_digest((1, "t", "M", "", None, None), {"t": (text, None)})

        assert plain.count("\n") == statement.count("\n") - 1
        assert digest(statement) == digest(plain)

    def test_quoted_definitions_have_no_hints(self):
        """A definition quoted for another declaration keeps its space."""
        statement = _statement(self.SCOPE)
        index = TermIndex({"Set.t": ""}, {}, {"Set.t": (statement, None)})

        (term,) = index.define(["Set.t"])
        assert term.definition == without_hints(statement)
