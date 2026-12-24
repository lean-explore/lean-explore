"""Where a declaration's statement ends."""

import pytest

from lean_explore.search.statements import statement_text


@pytest.mark.parametrize(
    "statement",
    [
        "theorem a : 1 = 1",
        "@[to_additive (attr := simp)]\ntheorem a : 1 = 1",
        "@[simp, to_additive (attr := simp) b]\nprotected theorem a (n : Nat := 0) : T",
        "/-- Uses `x := 1`. -/\ntheorem a : 1 = 1",
        "/- outer /- x := 1 -/ y := 2 -/ theorem a : 1 = 1",
        "theorem a -- where b := c\n    : 1 = 1",
        'theorem a : f "x := (" = 1',
        "theorem a : f '(' = 1",
        "theorem «a := b» : 1 = 1",
        'theorem a : r#"a" := b"# = r"\\"',
        'theorem a : r#""--"# = b',
        "theorem a (h : let c := f' ')'; let d := c; c = d) : True",
        "theorem a (h : let c := f!' ')'; let d := c; c = d) : True",
        "theorem a (h : let c := f?' ')'; let d := c; c = d) : True",
        "theorem a ⦃h : let T := True; T⦄ : True",
        "theorem a : f ⟨x := 1⟩ {y := 2} [z := 3]",
    ],
)
def test_statement_ends_at_the_body(statement):
    """Only a ``:=`` outside brackets, comments and strings starts the body."""
    assert statement_text(f"{statement} := by simp") == statement
    assert statement_text(statement) == statement


@pytest.mark.parametrize(
    ("source", "statement"),
    [
        (None, ""),
        ("", ""),
        ("attribute [reassoc (attr := simp)] a b", None),
        ("@[to_dual (attr := simps!)\n/-- cut short", None),
        ("/-- never closed, x := 1", None),
        ('theorem a : f "cut := short', None),
        ('theorem a : f "cut := short\\', None),
        ("theorem «cut := short", None),
        ("structure S where\n  a : Nat", None),
        ("def broken (x : Nat := 0 : Nat", "def broken (x : Nat"),
        (
            "@[a (attr := simp)] def b (x : Nat := 0 : N",
            "@[a (attr := simp)] def b (x : Nat",
        ),
        ("def a) : Nat := 1", "def a) : Nat"),
    ],
)
def test_source_without_a_clear_body(source, statement):
    """Source without a body is kept; open brackets fall back to the first one."""
    assert statement_text(source) == (source if statement is None else statement)


@pytest.mark.parametrize(
    ("start", "end"), [('r#"', "#).length = 0"), ('"', ":= cut\\")]
)
def test_many_quotes_are_scanned_in_linear_time(start, end):
    """Escaped quotes do not make the scanner start over at each of them."""
    source = f"axiom a : ({start}" + '\\"' * 200_000 + end
    assert statement_text(source) == source
