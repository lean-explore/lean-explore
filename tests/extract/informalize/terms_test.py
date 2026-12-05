"""Tests for looking up the definitions of the terms a statement uses."""

import pytest

from lean_explore.extract.informalize import terms
from lean_explore.extract.informalize.terms import (
    COMMON_USE_COUNT,
    MAX_TERM_CHARACTERS,
    MAX_TERMS,
    Term,
    TermIndex,
    common_dependencies,
    parse_dependencies,
)


@pytest.fixture(autouse=True)
def whole_source(monkeypatch):
    """Use each source as its own statement, without the parser."""
    monkeypatch.setattr(terms, "statement_text", lambda source: source)


class TestParseDependencies:
    """Tests for parse_dependencies."""

    @pytest.mark.parametrize("value", [None, "", []])
    def test_nothing(self, value):
        """An empty field has no dependencies."""
        assert parse_dependencies(value) == []

    def test_json_string_and_list(self):
        """Both stored forms give the list of names."""
        assert parse_dependencies('["A", "B"]') == ["A", "B"]
        assert parse_dependencies(["A", "B"]) == ["A", "B"]


def test_common_dependencies_skip_comments_and_blank_lines():
    """The list holds names only."""
    names = common_dependencies()

    assert {"Eq", "HAdd.hAdd"} <= names
    assert not any(name.startswith("#") or not name for name in names)


class TestTermIndex:
    """Tests for TermIndex."""

    def test_from_rows_counts_each_user_once(self):
        """A declaration that lists a dependency twice counts as one user."""
        index = TermIndex.from_rows(
            [
                ("Rare", "def Rare := 0", None),
                ("Used", "def Used := 0", None),
                ("A", "def A := 0", '["Used", "Used", "Rare"]'),
                ("B", "def B := 0", ["Used"]),
            ]
        )

        assert index.terms_for([["Used", "Rare"]]) == [
            Term("Rare", "def Rare := 0"),
            Term("Used", "def Used := 0"),
        ]

    def test_leaves_out_unknown_and_common_terms(self):
        """Terms without stored source, listed as common or widely used go."""
        index = TermIndex(
            {"Mine": "def Mine := 0", "Eq": "inductive Eq", "Hub": "class Hub"},
            {"Hub": COMMON_USE_COUNT},
        )

        assert index.terms_for([["Mine", "Eq", "Hub", "Unknown"]]) == [
            Term("Mine", "def Mine := 0")
        ]

    def test_shared_term_appears_once(self):
        """A term two declarations of a request use is defined once."""
        index = TermIndex({"T": "def T := 0", "U": "def U := 1"}, {})

        assert [term.name for term in index.terms_for([["T"], ["T", "U"]])] == [
            "T",
            "U",
        ]

    def test_limit_applies_to_each_declaration(self):
        """Each declaration keeps its rarest terms up to the limit."""
        names = [f"T{i}" for i in range(MAX_TERMS + 3)]
        index = TermIndex(
            {name: f"def {name} := 0" for name in names},
            {name: i for i, name in enumerate(names)},
        )

        chosen = index.terms_for([reversed(names)])

        assert [term.name for term in chosen] == names[:MAX_TERMS]

    def test_statement_context_is_the_definition_when_recorded(self):
        """A term with a context is quoted with its scope and its note."""
        index = TermIndex(
            {"Plain": "def Plain := 0", "Add.x": "to_additive x", "Scoped": "def s"},
            {},
            {
                "Add.x": ("def Mul.x := 1", "`Add.x` is the additive version."),
                "Scoped": ("variable (a : Nat)\ndef s := a", None),
            },
        )

        assert index.terms_for([["Plain", "Add.x", "Scoped"]]) == [
            Term("Plain", "def Plain := 0"),
            Term("Add.x", "-- `Add.x` is the additive version.\ndef Mul.x := 1"),
            Term("Scoped", "variable (a : Nat)\ndef s := a"),
        ]

    def test_from_rows_takes_contexts(self):
        """Contexts given with the rows are used for definitions."""
        index = TermIndex.from_rows(
            [("T", "def T := 0", None)], {"T": ("namespace N\ndef T := 0", None)}
        )

        assert index.terms_for([["T"]]) == [Term("T", "namespace N\ndef T := 0")]

    def test_long_definition_is_cut(self):
        """A long definition ends with an ellipsis at the limit."""
        index = TermIndex({"Long": "def Long := " + "x" * 2000}, {})

        definition = index.terms_for([["Long"]])[0].definition

        assert definition.endswith(" …")
        assert len(definition) == MAX_TERM_CHARACTERS + 2

    def test_definition_is_the_statement_without_the_proof(self, monkeypatch):
        """Definitions go through statement_text, once per term."""
        calls = []

        def cut(source):
            calls.append(source)
            return source.split(" :=")[0]

        monkeypatch.setattr(terms, "statement_text", cut)
        index = TermIndex({"T": "theorem T : True := trivial"}, {})

        assert index.terms_for([["T"]]) == [Term("T", "theorem T : True")]
        assert index.terms_for([["T"]]) == [Term("T", "theorem T : True")]
        assert calls == ["theorem T : True := trivial"]
