"""Tests for the rows of anonymous instances and their confidences."""

from dataclasses import replace
from pathlib import Path

import pytest

from lean_explore.extract.environment.export import StatementExport
from lean_explore.extract.environment.reconcile import environment_rows
from tests.extract.environment.reconcile_test import (
    CONSTANTS,
    DECLARATIONS,
    SOURCE,
    _declaration,
    _parser_rows,
    _reconcile,
    _span,
)

DERIVED = _declaration(
    1,
    "M.instInhabitedNat_derived",
    5,
    kind="instance",
    generated=True,
    type=_span(5, 11, 24),
    body=_span(5, 25, 31),
)
"""The unnamed instance as the parser reports it with derived names, under a
derived name that is not Lean's."""

TRANSLATION = _declaration(
    4,
    "M.instAddInhabitedNat",
    5,
    kind="instance",
    generated=True,
    origin="to_additive",
    parent=1,
    range=_span(5, 0, 8),
)
"""A translation of that instance, which the export does not have."""


@pytest.fixture
def source_file(tmp_path) -> Path:
    """The source of module M on disk."""
    path = tmp_path / "M.lean"
    path.write_text(SOURCE, encoding="utf-8")
    return path


def test_rows_from_the_export_are_exact(source_file):
    """A row from the export has an exact statement and an exact name."""
    rows, _ = _reconcile(source_file, CONSTANTS)

    assert {(row.statement_confidence, row.name_confidence) for row, _ in rows} == {
        ("exact", "exact")
    }


def test_unresolved_signature_is_ambiguous(source_file):
    """A signature whose parts still print alike has an ambiguous statement."""
    unresolved = replace(
        CONSTANTS[0],
        signature_plain="M.a : True",
        ambiguity=("sides",),
        disambiguation="unresolved",
    )
    rows, report = _reconcile(source_file, [unresolved, *CONSTANTS[1:]])

    confidences = {row.name: row.statement_confidence for row, _ in rows}
    assert confidences["M.a"] == "ambiguous"
    assert confidences["M.b"] == "exact"
    assert {row.name_confidence for row, _ in rows} == {"exact"}
    assert report.disambiguated["unresolved"] == 1


@pytest.mark.parametrize("derived", [False, True])
def test_unnamed_instance_with_or_without_a_derived_name(source_file, derived):
    """The export names an unnamed instance whether or not the parser named it.

    The derived name only stands for the instance until its range finds the
    exported constant, so both settings give the same rows.
    """
    declarations = list(DECLARATIONS)
    if derived:
        declarations[1] = DERIVED
        declarations.append(TRANSLATION)
    export = StatementExport("4.32.0", frozenset({"M"}), CONSTANTS)

    rows, report = environment_rows(
        [source_file], ["M"], [declarations], [{}], export, "h/", _parser_rows
    )

    assert report.inconsistent_modules == {}
    assert [row.name for row, _ in rows] == [
        "M.a",
        "M.instInhabitedNat",
        "M.b",
        "M.b_real",
    ]
    instance = {row.name: row for row, _ in rows}["M.instInhabitedNat"]
    assert instance.statement_context == (
        "instance M.instInhabitedNat : Inhabited Nat := ⟨0⟩"
    )
    assert report.matched_by_range == 1
    dropped = {"not in Lean: gen": 1}
    if derived:
        dropped["not in Lean: to_additive"] = 1
    assert report.dropped == dropped


def test_derived_instance_elsewhere_in_the_export(source_file):
    """A derived instance whose range no constant has marks a stale build."""
    declarations = [DECLARATIONS[0], DERIVED, *DECLARATIONS[2:]]
    export = StatementExport("4.32.0", frozenset({"M"}), [CONSTANTS[0], *CONSTANTS[2:]])

    _, report = environment_rows(
        [source_file], ["M"], [declarations], [{}], export, "h/", _parser_rows
    )

    assert report.inconsistent_modules == {
        "M": "no exported constant has the range (5, 0, 5, 31)"
    }
