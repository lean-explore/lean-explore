"""Tests for counting how much an index version holds."""

import json

import pytest

from lean_explore.extract.daily.versions.size import count_size, write_size
from tests.extract.builders import make_declaration, write_database

BASE = "https://example.com/a-Lean/blob/1"


def database_of(directory, rows):
    """Write a database of declarations with these links and sources."""
    declarations = []
    for number, (link, source) in enumerate(rows):
        declaration = make_declaration(f"d{number}", source_text=source)
        declaration.source_link = BASE + link
        declarations.append(declaration)
    return write_database(directory / "lean_explore.db", declarations)


@pytest.mark.parametrize(
    ("links", "lines"),
    [
        (["/A.lean#L10-L20"], 11),
        (["/A.lean#L30"], 1),
        # Within another, across its end, and the same lines twice.
        (["/A.lean#L10-L20", "/A.lean#L12-L13"], 11),
        (["/A.lean#L10-L20", "/A.lean#L19-L22", "/A.lean#L19-L22"], 13),
        (["/A.lean#L1-L2", "/A.lean#L5-L6"], 4),
        # The same lines of another file are other lines.
        (["/A.lean#L10-L20", "/B.lean#L10-L20"], 22),
        # No lines, and lines that cannot be read.
        (["/A.lean", "/A.lean#Lx-L900"], 0),
        ([], 0),
    ],
)
def test_counts_each_line_of_a_file_once(tmp_path, links, lines):
    """Lines that declarations share are not counted again."""
    database = database_of(tmp_path, [(link, "def a := 1") for link in links])

    assert count_size(database)["lines"] == lines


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
    database = database_of(tmp_path, [("/A.lean#L1", source) for source in sources])

    write_size(tmp_path, database)

    assert json.loads((tmp_path / "index_size.json").read_text()) == {
        "lines": 1,
        "kinds": {"theorems": 2, "definitions": 6, "instances": 1, "other": 2},
    }
