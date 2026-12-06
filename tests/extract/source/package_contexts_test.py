"""Tests for the statement contexts of a whole package, through the bindings."""

import pytest

from lean_explore.extract.source.statement_context import (
    StatementContext,
    statement_contexts,
)

SOURCE = """namespace Demo

variable {α : Type*} [Mul α] (a b : α) (h : a = b) [i : Inhabited α]

/-- Multiplication commutes here. -/
@[to_additive]
theorem mul_comm' : a * b = b * a := sorry

include h in
set_option maxHeartbeats 100 in
theorem uses_h : b = a := h.symm

omit [Mul α] i in
theorem bare : (a : α) = a := rfl

theorem both : a = b ↔ b = a := eq_comm

open Nat in
alias other := uses_h

alias ⟨Pair.fwd, Pair.rev⟩ := both

alias again := Pair.rev

@[to_additive addInst]
instance : Inhabited Nat := ⟨0⟩

end Demo
"""


ALIASES = """theorem t : a ↔ b := sorry
namespace N
alias ⟨rev, Fwd.rev⟩ := t
alias w := Fwd.rev
alias ⟨_, _root_.RC.rev⟩ := t
private theorem p : True := trivial
alias q := p
@[to_additive] theorem m_one : (1 : M) = 1 := rfl
alias zero := m_zero
alias fromRoot := _root_.m_zero
@[deprecated (since := "2026-01-01")] alias old := p
structure S where
  x : Nat
alias injective := S.mk.injEq
/-- Like `alias ⟨x, y⟩ := t`. -/
alias /- both -/ ⟨going, back⟩ := t
alias ⟨/- outer /- inner -/ , -/ f, r⟩ := t
theorem «a b» : True := trivial
alias copy := «a b»
alias ⟨
  -- The forward direction uses `/-` openers.
  ahead,
  -- The reverse direction uses `-/` closers.
  behind⟩ := t
theorem lt : a < b := sorry
@[to_dual gt'] alias lt' := lt
@[to_additive my_add] theorem m_two : (2 : M) = 2 := rfl
alias named := my_add
alias c1 := p
alias c2 := c1
alias c3 := c2
alias c4 := c3
alias c5 := c4
alias c6 := c5
alias c7 := c6
alias c8 := c7
alias c9 := c8
end N
section
variable (m : Nat)
include m
namespace /- note -/ A.B
end A.B
set_option maxHeartbeats 100 in
open Nat
theorem keeps : True := trivial
end
"""


def test_real_parser_resolves_aliases(tmp_path):
    """With the bindings: alias directions, targets and chains."""
    parser = pytest.importorskip("lean_source_parser")
    path = tmp_path / "Aliases.lean"
    path.write_text(ALIASES, encoding="utf-8")
    parsed = parser.parse_files(
        [str(path)], root=str(tmp_path), text=True, references=True
    )

    [contexts] = statement_contexts(parser, [path], parsed)
    by_name = {
        d["name"]: contexts[d["index"]] for d in parsed[0] if d["index"] in contexts
    }

    # A name that ends like both members is told apart by where it stands.
    assert "forward implication" in by_name["N.rev"].note
    assert "reverse implication" in by_name["N.Fwd.rev"].note
    assert "reverse implication" in by_name["N.w"].note
    assert "reverse implication" in by_name["RC.rev"].note
    # A private target in the same file, and a long chain down to it.
    assert by_name["N.q"].statement == "namespace N\ntheorem p : True"
    assert by_name["N.c9"] == StatementContext(
        "namespace N\ntheorem p : True",
        "`N.c9` is another name for `N.p`, the declaration shown.",
    )
    # An alias of a generated constant shows the written statement and
    # says both steps.
    assert by_name["N.zero"].statement == by_name["N.m_one"].statement
    # `_root_.m_zero` is not the `N.m_zero` of this namespace, and a
    # constructor is not the theorem derived from it.
    assert by_name["N.fromRoot"].note is None
    assert "another name for `N.p`" in by_name["N.old"].note
    assert by_name["N.injective"].note is None
    assert "forward implication" in by_name["N.going"].note
    assert "reverse implication" in by_name["N.back"].note
    assert "forward implication" in by_name["N.f"].note
    assert "forward implication" in by_name["N.ahead"].note
    assert "reverse implication" in by_name["N.behind"].note
    assert "another name for `N.«a b»`" in by_name["N.copy"].note
    # A constant generated from an alias shows what the alias stands for.
    assert by_name["N.gt'"].statement == by_name["N.lt"].statement
    assert by_name["N.gt'"].note.endswith(
        "`N.lt'` is another name for `N.lt`, the declaration shown."
    )
    assert by_name["N.named"].statement == by_name["N.m_two"].statement
    assert "another name for `N.my_add`" in by_name["N.named"].note
    assert by_name["N.zero"].note.startswith(
        "`N.zero` is another name for `N.m_zero`, the declaration shown. "
        "`N.m_zero` is not written in the source."
    )
    # A comment in `namespace … A.B` and an `open` wrapped by `set_option … in`.
    assert by_name["keeps"].statement == ("variable (m : Nat)\ntheorem keeps : True")


def test_real_parser_resolves_scope(tmp_path):
    """With the bindings: variables, include, omit, generated names, aliases."""
    parser = pytest.importorskip("lean_source_parser")
    path = tmp_path / "Demo.lean"
    path.write_text(SOURCE, encoding="utf-8")
    parsed = parser.parse_files(
        [str(path)], root=str(tmp_path), text=True, references=True
    )

    [contexts] = statement_contexts(parser, [path], parsed)
    by_name = {
        d["name"]: contexts[d["index"]] for d in parsed[0] if d["index"] in contexts
    }

    assert by_name["Demo.mul_comm'"].statement == (
        "namespace Demo\nvariable {α : Type*} [Mul α] (a b : α) [i : Inhabited α]\n"
        "/-- Multiplication commutes here. -/\n"
        "theorem mul_comm' : a * b = b * a"
    )
    assert by_name["Demo.uses_h"].statement == (
        "namespace Demo\n"
        "variable {α : Type*} [Mul α] (a b : α) (h : a = b) [i : Inhabited α]\n"
        "theorem uses_h : b = a"
    )
    assert by_name["Demo.bare"].statement == (
        "namespace Demo\nvariable {α : Type*} (a : α)\ntheorem bare : (a : α) = a"
    )
    assert by_name["Demo.other"].statement == by_name["Demo.uses_h"].statement
    assert "another name for `Demo.uses_h`" in by_name["Demo.other"].note
    assert "forward implication" in by_name["Demo.Pair.fwd"].note
    assert "reverse implication" in by_name["Demo.Pair.rev"].note
    assert by_name["Demo.again"].statement == by_name["Demo.both"].statement
    assert (
        "`Demo.both`, the declaration shown: the reverse" in by_name["Demo.again"].note
    )
    assert by_name["Demo.addInst"].statement == (
        "namespace Demo\n@[to_additive addInst]\ninstance : Inhabited Nat := ⟨0⟩"
    )
    assert "generated from the declaration shown" in by_name["Demo.addInst"].note
