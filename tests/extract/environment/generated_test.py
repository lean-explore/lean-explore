"""Tests for showing a generated constant with the declaration it comes from."""

from pathlib import Path

import pytest

from lean_explore.extract.environment.export import StatementExport
from lean_explore.extract.environment.reconcile import environment_rows
from tests.extract.environment.fixtures import constant
from tests.extract.environment.reconcile_test import (
    CONSTANTS,
    DECLARATIONS,
    SOURCE,
    _declaration,
    _parser_rows,
    _reconcile,
    _span,
)


@pytest.fixture
def source_file(tmp_path) -> Path:
    """The source of module M on disk."""
    path = tmp_path / "M.lean"
    path.write_text(SOURCE, encoding="utf-8")
    return path


def test_constant_outside_every_declaration_has_no_note(source_file):
    """A constant outside every declaration keeps Lean's range and gets no note."""
    lone = constant("M.lone", range=(1, 0, 1, 11), type_constants=("M.a",))

    rows, _ = _reconcile(source_file, CONSTANTS + [lone])

    row = {row.name: row for row, _ in rows}["M.lone"]
    assert row.source_text == "namespace M\n"
    assert row.statement_note is None


def test_generated_constant_names_the_declaration_it_is_in(source_file):
    """A constant recorded at an attribute is shown with the declaration."""
    rows, report = _reconcile(source_file, CONSTANTS)
    by_name = {row.name: (row, references) for row, references in rows}

    row, references = by_name["M.b_real"]
    assert row.source_text == "@[gen] theorem b : True := trivial"
    assert row.source_link.endswith("#L7-L7")
    assert references == ["M.b", "M.a"]
    assert row.statement_note == (
        "`M.b_real` is generated from `M.b` by `gen`, "
        "and the statement shown is that of `M.b_real`."
    )
    assert report.with_parent == {"position": 1}


def test_generated_name_the_parser_predicts(source_file):
    """A generated name the parser predicts takes the parser's parent and attribute."""
    declarations = DECLARATIONS[:3] + [
        _declaration(
            3,
            "M.b_twin",
            7,
            generated=True,
            origin="to_twin",
            parent=2,
            range=_span(7, 2, 5),
        )
    ]
    twin = constant("M.b_twin", range=(7, 2, 7, 5), selection=(7, 2, 7, 5))
    export = StatementExport("4.32.0", frozenset({"M"}), CONSTANTS[:3] + [twin])

    rows, report = environment_rows(
        [source_file], ["M"], [declarations], [{}], export, "h/", _parser_rows
    )

    by_name = {row.name: row for row, _ in rows}
    assert by_name["M.b_twin"].statement_note == (
        "`M.b_twin` is generated from `M.b` by `to_twin`, "
        "and the statement shown is that of `M.b_twin`."
    )
    assert report.with_parent == {"parser": 1}


def test_predicted_name_takes_the_clause_at_its_range(tmp_path):
    """A name predicted without an attribute takes the clause Lean records."""
    path = tmp_path / "M.lean"
    path.write_text("structure P where\n  x : Nat\nderiving Repr\n", encoding="utf-8")
    written = _declaration(0, "P", 1, kind="structure", range=[0, 1, 0, 41, 3, 13])
    clause = _declaration(
        1,
        "instReprP",
        3,
        kind="instance",
        generated=True,
        parent=0,
        range=[37, 3, 9, 41, 3, 13],
    )
    p = constant("P", kind="structure", info="inductive", range=(1, 0, 3, 13))
    instance = constant("instReprP", kind="instance", range=(3, 9, 3, 13))
    export = StatementExport("4.32.0", frozenset({"M"}), [p, instance])

    rows, report = environment_rows(
        [path], ["M"], [[written, clause]], [{}], export, "h/", _parser_rows
    )

    assert {row.name: row for row, _ in rows}["instReprP"].statement_note == (
        "`instReprP` is generated from `P` by `deriving Repr`, "
        "and the statement shown is that of `instReprP`."
    )
    assert report.with_parent == {"parser": 1}


def test_attribute_command_names_the_declaration(tmp_path):
    """A constant made by an ``attribute`` command shows the declaration it names."""
    path = tmp_path / "M.lean"
    path.write_text("def f : Nat := 0\n\nattribute [simps] f\n", encoding="utf-8")
    written = _declaration(0, "M.f", 1, kind="def", range=[0, 1, 0, 16, 1, 16])
    f = constant("M.f", kind="def", info="definition", range=(1, 0, 1, 16))
    lemma = constant("M.f_def", range=(3, 11, 3, 16), selection=(3, 11, 3, 16))
    export = StatementExport("4.32.0", frozenset({"M"}), [f, lemma])

    rows, report = environment_rows(
        [path], ["M"], [[written]], [{}], export, "h/", _parser_rows
    )

    row, references = {row.name: (row, refs) for row, refs in rows}["M.f_def"]
    assert references == ["M.f"]
    assert row.source_text == "attribute [simps] f\n"
    assert row.statement_note == (
        "`M.f_def` is generated from `M.f` by `simps`, "
        "and the statement shown is that of `M.f_def`."
    )
    assert report.with_parent == {"attribute": 1}
