"""Tests for counting how much an index version holds."""

import json

import pytest

from lean_explore.extract.daily.versions.size import count_lines, write_size
from tests.extract.builders import make_declaration, write_database


@pytest.mark.parametrize(
    ("text", "lines"),
    [("", 0), ("a\n", 1), ("a\nb", 2), ("-- A comment.\n\ndef a := 1\n", 3)],
)
def test_counts_every_line(tmp_path, text, lines):
    """Comments, blank lines and a last line without a newline all count."""
    path = tmp_path / "A.lean"
    path.write_text(text)

    assert count_lines([path, path]) == 2 * lines


def test_groups_the_kinds_and_keeps_them_beside_the_database(tmp_path):
    """Lemmas are theorems, types are definitions, and the rest is other."""
    sources = [
        "theorem t : True",
        "@[simp] lemma t : True",
        "def a := 1",
        "abbrev a := 1",
        "structure S where",
        "class C where",
        "inductive I",
        "opaque a : Nat",
        "instance : Inhabited Nat := ⟨0⟩",
        "axiom a : True",
        "/-- A theorem. -/\nalias a := b",
    ]
    rows = [make_declaration(f"d{i}", source_text=s) for i, s in enumerate(sources)]
    database = write_database(tmp_path / "lean_explore.db", rows)

    write_size(tmp_path, database, [])

    assert json.loads((tmp_path / "index_size.json").read_text()) == {
        "lines": 0,
        "kinds": {"theorems": 2, "definitions": 6, "instances": 1, "other": 2},
    }
