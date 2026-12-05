"""Tests for writing a declaration's statement with the scope it uses."""

import pytest

from lean_explore.extract.source.scope import ScopeSnapshot, parse_binders
from lean_explore.extract.source.statement_context import (
    StatementContext,
    mentioned_names,
    resolved_statement,
    statement_contexts,
    used_binders,
)


def _scope(variables: str, *, included=(), omitted=(), namespace="", opens=()):
    return ScopeSnapshot(
        namespace=namespace,
        opens=list(opens),
        binders=parse_binders(variables),
        included=frozenset(included),
        omitted=frozenset(omitted),
    )


def _used(variables: str, signature: str, body: str = "", proved=True, **scope) -> str:
    binders = used_binders(_scope(variables, **scope), signature, body, proved)
    return " ".join(binder.render() for binder in binders)


def test_mentioned_names_include_the_variable_a_field_is_read_from():
    """`e.symm x` mentions `e`, and unicode names are identifiers."""
    assert mentioned_names("e.symm x₁ = 𝕜 + α'") >= {"e.symm", "e", "x₁", "𝕜", "α'"}
    assert "2" not in mentioned_names("x + 2")


class TestUsedBinders:
    """Tests for choosing the section variables a declaration uses."""

    def test_only_mentioned_variables_are_used(self):
        """An unmentioned variable and its instances are left out."""
        used = _used(
            "{α β : Type*} [Group α] [Group β] (a : α) (b : β)",
            "theorem t : a = a",
        )

        assert used == "{α : Type*} [Group α] (a : α)"

    def test_instance_needs_all_of_its_variables(self):
        """`[Module R M]` applies only when both R and M are used."""
        variables = "{R M : Type*} [Ring R] [AddCommGroup M] [Module R M] (r : R)"

        assert _used(variables, "theorem t : r = r") == "{R : Type*} [Ring R] (r : R)"
        assert _used(variables, "theorem t (m : M) : r • m = r • m") == variables

    def test_own_binder_hides_a_section_variable(self):
        """A name the declaration binds itself is not the section's."""
        used = _used("{α : Type*} (a : α) (n : Nat)", "theorem t (a : Nat) : a = n")

        assert used == "(n : Nat)"

    def test_parenthesised_term_does_not_hide_a_variable(self):
        """`(f α)` in a statement is a term, not a binder of `f` and `α`."""
        used = _used("{α : Type*} [Field α]", "theorem t (b : α) : g (f α) b = b")

        assert used == "{α : Type*} [Field α]"

    def test_named_instance_mentioned_by_name(self):
        """Mentioning `val` pulls in what its type needs."""
        used = _used(
            "(L : Type*) [Field L] [val : Valued L] [Fintype L]",
            "theorem t : val.v = val.v",
        )

        assert used == "(L : Type*) [Field L] [val : Valued L] [Fintype L]"

    def test_include_adds_and_omit_removes(self):
        """`include h` adds a hypothesis; `omit` takes a variable out."""
        variables = "{α : Type*} (a b : α) (h : a = b)"

        assert _used(variables, "theorem t : True", included={"h"}) == variables
        assert (
            _used(variables, "theorem t : a = b", included={"h"}, omitted={"h"})
            == "{α : Type*} (a b : α)"
        )

    def test_definition_body_counts(self):
        """A definition uses what its body mentions; a proof does not."""
        variables = "(n m : Nat)"
        signature = "def f : Nat"
        body = "def f : Nat := n + m"

        assert _used(variables, signature, body, proved=False) == variables
        assert _used(variables, signature, body, proved=True) == ""

    def test_typeless_variable(self):
        """`variable {M} [Monoid M]` is used like any other."""
        assert _used("{M} [Monoid M]", "theorem t (m : M) : m = m") == "{M} [Monoid M]"


class TestResolvedStatement:
    """Tests for the text written for one declaration."""

    def test_scope_lines_precede_the_statement(self):
        """Namespace, opens and used variables come first; the proof goes."""
        declaration = {
            "kind": "theorem",
            "text": "/-- Doc. -/\ntheorem t : a = a := rfl",
            "signature_text": "theorem t : a = a",
            "doc_text": "/-- Doc. -/",
        }
        scope = _scope("(a b : Nat)", namespace="Foo", opens=["open Set"])

        assert resolved_statement(declaration, scope) == (
            "namespace Foo\nopen Set\nvariable (a : Nat)\n"
            "/-- Doc. -/\ntheorem t : a = a"
        )

    def test_definition_keeps_its_body(self):
        """A definition is shown whole, without scope lines it does not need."""
        declaration = {"kind": "def", "text": "def f := 1", "signature_text": "def f"}

        assert resolved_statement(declaration, _scope("(a : Nat)")) == "def f := 1"

    def test_long_definition_is_cut(self):
        """A very long body ends with an ellipsis."""
        declaration = {"kind": "def", "text": "def f := " + "x" * 7000}

        statement = resolved_statement(declaration, _scope(""))

        assert statement.endswith(" …")
        assert len(statement) == 6002


class FakeParser:
    """Stands in for the bindings with a fixed command list per file."""

    def __init__(self, commands: dict[str, list[dict]]):
        """Remember the commands of each source text."""
        self._commands = commands

    def commands(self, source: str) -> list[dict]:
        """Return the commands of a source text."""
        return self._commands[source]


def _declaration(index, name, kind, text, start, **fields):
    return {
        "index": index,
        "name": name,
        "kind": kind,
        "text": text,
        "signature_text": text.split(" :=")[0],
        "doc_text": None,
        "range": [start, 0, 0, start + len(text), 0, 0],
        "generated": False,
        "origin": None,
        "parent": None,
        **fields,
    }


class TestStatementContexts:
    """Tests for the contexts of a whole package, with a fake parser."""

    def _contexts(self, tmp_path, declarations, source=None):
        source = source or "variable (a : Nat)\n" + "\n".join(
            d["text"] for d in declarations if not d["generated"]
        )
        path = tmp_path / "A.lean"
        path.write_text(source, encoding="utf-8")
        commands = [
            {"kind": "variable", "range": [0, 0, 0, 18, 0, 0], "namespace": "Ns"}
        ] + [
            {"kind": "declaration", "range": d["range"], "namespace": "Ns"}
            for d in declarations
            if not d["generated"]
        ]
        return statement_contexts(
            FakeParser({source: commands}), [path], [declarations]
        )

    def test_plain_declaration(self, tmp_path):
        """A written declaration gets its statement and no note."""
        contexts = self._contexts(
            tmp_path,
            [_declaration(0, "Ns.t", "theorem", "theorem t : a = a := rfl", 19)],
        )

        assert contexts == {
            "Ns.t": StatementContext(
                "namespace Ns\nvariable (a : Nat)\ntheorem t : a = a"
            )
        }

    def _generated(self, index, name, origin, parent=0):
        return _declaration(
            index,
            name,
            "theorem",
            "x",
            21,
            generated=True,
            origin=origin,
            parent=parent,
        )

    def test_generated_declaration_shows_its_parent(self, tmp_path):
        """A generated constant gets the parent's statement and a note."""
        parent = _declaration(0, "Ns.mul", "theorem", "theorem mul : a = a := rfl", 19)
        additive = self._generated(1, "Ns.add", "to_additive")

        contexts = self._contexts(tmp_path, [parent, additive])

        assert contexts["Ns.add"].statement == contexts["Ns.mul"].statement
        assert contexts["Ns.add"].note.startswith(
            "`Ns.add` is not written in the source. It is generated from `Ns.mul`, "
            "the declaration shown, by the attribute `to_additive`: its additive"
        )

    def test_generated_notes_by_origin(self, tmp_path):
        """The note names the attribute and explains it when it is known."""
        parent = _declaration(0, "Ns.mul", "theorem", "theorem mul : a = a := rfl", 19)
        generated = [
            self._generated(1, "Ns.other", "simps!"),
            self._generated(2, "Ns.odd", "odd_attr"),
            self._generated(3, "Ns.bare", None),
            self._generated(4, "Ns.lost", "simps", parent=9),
        ]

        contexts = self._contexts(tmp_path, [parent, *generated])

        assert "by the attribute `simps!`: a simp lemma" in contexts["Ns.other"].note
        assert contexts["Ns.odd"].note.endswith("by the attribute `odd_attr`.")
        assert contexts["Ns.bare"].note.endswith("`Ns.mul`, the declaration shown.")
        assert "Ns.lost" not in contexts

    def test_alias_shows_its_target(self, tmp_path):
        """An alias gets the statement of what it points to."""
        target = _declaration(0, "Ns.t", "theorem", "theorem t : a = a := rfl", 19)
        alias = _declaration(1, "Ns.u", "alias", "alias u := t", 44)
        pair = _declaration(2, "Ns.fwd", "alias", "alias ⟨fwd, bwd⟩ := t", 57)
        dangling = _declaration(3, "Ns.v", "alias", "alias v := missing", 80)
        odd = _declaration(4, "Ns.w", "alias", "alias", 99)

        contexts = self._contexts(tmp_path, [target, alias, pair, dangling, odd])

        assert contexts["Ns.u"] == StatementContext(
            contexts["Ns.t"].statement,
            "`Ns.u` is another name for `Ns.t`, the declaration shown.",
        )
        assert "one direction of the equivalence `Ns.t`" in contexts["Ns.fwd"].note
        assert contexts["Ns.v"] == StatementContext("namespace Ns\nalias v := missing")
        assert contexts["Ns.w"].note is None

    def test_first_declaration_of_a_name_wins_and_unnamed_is_skipped(self, tmp_path):
        """Duplicates keep the first statement; unnamed instances get none."""
        first = _declaration(0, "Ns.t", "def", "def t := 1", 19)
        second = _declaration(1, "Ns.t", "def", "def t := 2", 30)
        unnamed = _declaration(
            2, None, "instance", "instance : Inhabited Nat := ⟨0⟩", 41
        )

        contexts = self._contexts(tmp_path, [first, second, unnamed])

        assert contexts == {"Ns.t": StatementContext("namespace Ns\ndef t := 1")}

    def test_declaration_before_any_command_has_an_empty_scope(self, tmp_path):
        """A declaration the command list does not cover still gets a statement."""
        declaration = _declaration(0, "t", "def", "def t := 1", 0)
        path = tmp_path / "A.lean"
        path.write_text("def t := 1", encoding="utf-8")
        parser = FakeParser({"def t := 1": []})

        contexts = statement_contexts(parser, [path], [[declaration]])

        assert contexts == {"t": StatementContext("def t := 1")}


SOURCE = """namespace Demo

variable {α : Type*} [Mul α] (a b : α) (h : a = b)

/-- Multiplication commutes here. -/
@[to_additive]
theorem mul_comm' : a * b = b * a := sorry

include h in
theorem uses_h : b = a := h.symm

alias other := uses_h

instance : Inhabited Nat := ⟨0⟩

end Demo
"""


def test_real_parser_resolves_scope(tmp_path):
    """With the bindings, variables, include, generated names and aliases work."""
    parser = pytest.importorskip("lean_source_parser")
    path = tmp_path / "Demo.lean"
    path.write_text(SOURCE, encoding="utf-8")
    parsed = parser.parse_files([str(path)], root=str(tmp_path), text=True)

    contexts = statement_contexts(parser, [path], parsed)

    assert contexts["Demo.mul_comm'"].statement == (
        "namespace Demo\nvariable {α : Type*} [Mul α] (a b : α)\n"
        "/-- Multiplication commutes here. -/\n"
        "theorem mul_comm' : a * b = b * a"
    )
    assert contexts["Demo.uses_h"].statement == (
        "namespace Demo\nvariable {α : Type*} [Mul α] (a b : α) (h : a = b)\n"
        "theorem uses_h : b = a"
    )
    assert contexts["Demo.other"].statement == contexts["Demo.uses_h"].statement
    assert "another name for `Demo.uses_h`" in contexts["Demo.other"].note
    generated = [
        name
        for name, context in contexts.items()
        if "to_additive" in (context.note or "")
    ]
    assert len(generated) == 1
    assert contexts[generated[0]].statement == contexts["Demo.mul_comm'"].statement
