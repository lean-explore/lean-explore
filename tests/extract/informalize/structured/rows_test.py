"""Tests for the numbered rows of a declaration and the checks by rule."""

from lean_explore.extract.informalize.structured.entry import read_entry
from lean_explore.extract.informalize.structured.findings import (
    check_by_rule,
    lost_qualifiers,
)
from lean_explore.extract.informalize.structured.material import Material
from lean_explore.extract.informalize.structured.rows import (
    named_rows,
    render_sheet,
    split_rows,
    without_comments,
)
from tests.extract.informalize.structured.helpers import DESCRIPTION, DRAFT

CODE = """variable {X : Type*} [MetricSpace X] -- a comment (with : brackets)
-- Also in scope: [CompleteSpace X]
/-- Every orbit is dense. -/
@[simp] theorem Orbit.dense {T : X → X} [CompactSpace X] (h : ∀ x, P (T x)) :
    Dense (orbit T) ↔ Minimal T"""


def test_every_assumption_is_a_row():
    """Variables, binders and the conclusion each get a number."""
    assert render_sheet(split_rows(CODE)) == (
        "R1 (variable): {X : Type*}\n"
        "R2 (variable): [MetricSpace X]\n"
        "R3 (in scope, counts only if the statement needs it): [CompleteSpace X]\n"
        "R4 (assumption): {T : X → X}\n"
        "R5 (assumption): [CompactSpace X]\n"
        "R6 (assumption): (h : ∀ x, P (T x))\n"
        "R7 (conclusion): Dense (orbit T) ↔ Minimal T"
    )


def test_each_field_of_a_structure_is_a_row():
    """A structure is split at its fields."""
    code = "structure Pair (α : Type) where\n  first : α\n  second : α"
    assert [row.text for row in split_rows(code)] == [
        "(α : Type)",
        "where",
        "first : α",
        "second : α",
    ]


def test_row_numbers_and_ranges_are_read():
    """Numbers beyond the last row are left out."""
    assert named_rows("R1, R3-R5; 9", 6) == {1, 3, 4, 5}


def test_rules_find_what_is_not_said():
    """An assumption without its word, a row without a place, a lost iff."""
    entry = read_entry(DRAFT, DESCRIPTION)
    material = Material("Orbit.dense", DESCRIPTION, CODE, CODE, split_rows(CODE), "")
    text = entry.as_text().replace("compact", "")
    found = check_by_rule(entry, text, material, is_first=True)
    assert found[0] == ('Row R5 ([CompactSpace X]): the entry nowhere says "compact".')
    assert "each is said: R4, R5, R6, R7" in found[1]
    assert 'does not say "if and only if"' in found[2]
    assert check_by_rule(entry, text, material, is_first=False) == found[:1]


def test_lost_qualifiers_are_reported():
    """A word that carries a condition must stay, or be said otherwise."""
    before = "Let $U$ be a relatively open set and $f$ a nonnegative function."
    assert lost_qualifiers(before, "$U$ is relatively open and $f \\ge 0$.") == []
    (found,) = lost_qualifiers(before, "Let $U$ be an open set and $f\\ge 0$.")
    assert 'The word "relatively" is gone' in found


def test_comments_are_removed_in_linear_time():
    """A found package can hold any number of openings that nothing closes."""
    assert without_comments("a /- b /- c -/ d -/ e -- f\ng") == "a  d -/ e \ng"
    assert without_comments("a /-/ b -/ c") == "a  c"
    # Looking for the end again at each opening would take minutes.
    hostile = 'def a := "' + "/-a" * 300_000 + '"'
    assert without_comments(hostile) == hostile
