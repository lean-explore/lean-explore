"""Tests for limiting how many declarations are taken from a package."""

from lean_explore.extract.source.declaration_cap import limit_declarations
from lean_explore.extract.types import Declaration


def _declarations(*names: str) -> list[Declaration]:
    return [
        Declaration(
            name=name,
            module="M",
            docstring=None,
            source_text="",
            source_link="",
            dependencies=None,
        )
        for name in names
    ]


def _names(declarations) -> list[str]:
    return [declaration.name for declaration in declarations]


def test_package_within_its_cap_is_taken_whole():
    """So is one without a cap."""
    rows = _declarations("b", "a")
    assert limit_declarations(rows, 2) == (rows, 0)
    assert limit_declarations(rows, None) == (rows, 0)


def test_choice_does_not_depend_on_the_order():
    """The same names are kept wherever they are written, in file order."""
    names = [f"n{i}" for i in range(50)]
    kept, left_out = limit_declarations(_declarations(*names), 20)
    again, _ = limit_declarations(_declarations(*reversed(names)), 20)

    assert (len(kept), left_out) == (20, 30)
    assert _names(kept) == [name for name in names if name in _names(kept)]
    assert _names(again) == list(reversed(_names(kept)))


def test_new_declaration_displaces_at_most_one():
    """A package that grows does not have its rows exchanged."""
    names = [f"n{i}" for i in range(50)]
    before = set(_names(limit_declarations(_declarations(*names), 20)[0]))
    for new in ("first", "second", "third"):
        names.insert(0, new)
        after = set(_names(limit_declarations(_declarations(*names), 20)[0]))
        assert len(before - after) <= 1
        before = after


def test_name_left_out_is_no_dependency():
    """Nothing refers to a row that is not there."""
    rows = _declarations(*(f"n{i}" for i in range(10)))
    for row in rows:
        row.dependencies = _names(rows)
    kept, _ = limit_declarations(rows, 4)
    assert all(row.dependencies == _names(kept) for row in kept)


def test_total_size_is_limited_by_the_same_choice():
    """Long declarations fill a package's allowance sooner."""
    names = [f"n{i}" for i in range(50)]
    rows = _declarations(*names)
    for row in rows:
        row.source_text = "x" * 10

    kept, left_out = limit_declarations(rows, None, max_characters=205)

    assert (len(kept), left_out) == (20, 30)
    assert _names(kept) == _names(limit_declarations(rows, 20)[0])
    assert limit_declarations(rows, 50, max_characters=500) == (rows, 0)
