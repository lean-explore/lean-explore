"""Tests for reading the kind and position of a declaration."""

import pytest

from lean_explore.library import declaration_keyword, starting_line
from lean_explore.library.paths import split_path


@pytest.mark.parametrize(
    ("source", "keyword"),
    [
        ("theorem a : True", "theorem"),
        ("/-- a def /- nested -/ -/\n@[simp] protected lemma a", "lemma"),
        ("-- def\nnoncomputable def a", "def"),
        ("-- only a comment", None),
        ('@[deprecated "use ] def"] private theorem a', "theorem"),
        ("@[to_additive /-- An [additive] -/] instance : A", "instance"),
        ("open Classical in\ntheorem a", "theorem"),
        ("open «in» in structure A", "structure"),
        ("variable (n : Nat)\n@[simp] theorem a", "theorem"),
        ("set_option x 1\nprivate axiom a", "axiom"),
        ('open "never closed', None),
        ("@[never closed", None),
        ("/- never closed", None),
        ("defs a", None),
        ("", None),
        (None, None),
    ],
)
def test_declaration_keyword(source, keyword):
    """Only the keyword of the declaration itself counts."""
    assert declaration_keyword(source) == keyword


@pytest.mark.parametrize(
    ("link", "line"), [("x#L12-L20", 12), ("x", 10**9), (None, 10**9)]
)
def test_starting_line(link, line):
    """A link without a line sorts last."""
    assert starting_line(link) == line


@pytest.mark.parametrize(
    ("path", "parts"),
    [
        ("Arxiv.«0911.2077».A", ("Arxiv", "«0911.2077»", "A")),
        ("Arxiv/«0911.2077»/A.lean", ("Arxiv", "«0911.2077»", "A")),
        ("Arxiv.0911.2077", ("Arxiv", "0911", "2077")),
        ("A.«unclosed", ("A", "«unclosed")),
    ],
)
def test_split_path(path, parts):
    """Quoted parts stay whole."""
    assert split_path(path) == parts
