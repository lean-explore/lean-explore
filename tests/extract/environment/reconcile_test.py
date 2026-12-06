"""Tests for combining parser declarations with exported constants.

The parser's declarations are written out here as the dicts it reports, so
these tests need neither Lean nor the parser's bindings.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from lean_explore.extract.environment.export import StatementExport
from lean_explore.extract.environment.reconcile import environment_rows
from lean_explore.extract.source.statement_context import StatementContext
from lean_explore.extract.types import Declaration
from tests.extract.environment.fixtures import constant

SOURCE = """namespace M

theorem a : True := trivial

instance : Inhabited Nat := ⟨0⟩

@[gen] theorem b : True := trivial

end M
"""


def _span(line: int, start: int, end: int) -> list[int]:
    """Span of columns ``start`` to ``end`` of a line of ``SOURCE``."""
    lines = SOURCE.split("\n")
    offset = sum(len(text.encode()) + 1 for text in lines[: line - 1])
    text = lines[line - 1]
    first = offset + len(text[:start].encode())
    last = offset + len(text[:end].encode())
    return [first, line, start, last, line, end]


def _declaration(index: int, name: str | None, line: int, **fields: Any) -> dict:
    """A parser declaration spanning a whole line of ``SOURCE``."""
    width = len(SOURCE.split("\n")[line - 1])
    declaration = {
        "file": "M.lean",
        "module": "M",
        "index": index,
        "kind": "theorem",
        "name": name,
        "generated": False,
        "approximate": False,
        "origin": None,
        "modifiers": [],
        "range": _span(line, 0, width),
        "body": None,
        "doc_text": None,
        "references": [],
    }
    declaration.update(fields)
    return declaration


DECLARATIONS = [
    _declaration(0, "M.a", 3, body=_span(3, 17, 27), references=["True"]),
    _declaration(1, None, 5, kind="instance", body=_span(5, 25, 31)),
    _declaration(2, "M.b", 7, references=["True"]),
    _declaration(3, "M.b_guess", 7, generated=True, origin="gen", range=_span(7, 2, 5)),
]

CONSTANTS = [
    constant("M.a", range=(3, 0, 3, 27), selection=(3, 8, 3, 9)),
    constant(
        "M.instInhabitedNat",
        kind="instance",
        info="definition",
        flags=frozenset({"instance"}),
        range=(5, 0, 5, 31),
        selection=(5, 0, 5, 8),
        signature="M.instInhabitedNat : Inhabited Nat",
    ),
    constant("M.b", range=(7, 0, 7, 34), selection=(7, 15, 7, 16)),
    constant(
        "M.b_real",
        range=(7, 2, 7, 5),
        selection=(7, 2, 7, 5),
        type_constants=("M.a",),
    ),
    constant("M.a.proof_1", flags=frozenset({"internal_detail"})),
]


@pytest.fixture
def source_file(tmp_path) -> Path:
    """The source of module M on disk."""
    path = tmp_path / "M.lean"
    path.write_text(SOURCE, encoding="utf-8")
    return path


def _parser_rows(path, declarations, contexts) -> list:
    """Stand-in for the parser route, marking the rows it builds."""
    return [
        (
            Declaration(
                name=d["name"],
                module="M",
                docstring=None,
                source_text="",
                source_link="",
                dependencies=None,
                statement_route="source",
            ),
            [],
        )
        for d in declarations
        if d["name"] and not d["generated"]
    ]


def _reconcile(source_file, constants, modules=frozenset({"M"})):
    contexts = {0: StatementContext("theorem a : True", None, "M", ("open X",))}
    export = StatementExport("4.32.0", frozenset(modules), list(constants))
    return environment_rows(
        [source_file],
        ["M"],
        [DECLARATIONS],
        [contexts],
        export,
        "https://host/blob/c/",
        _parser_rows,
    )


def test_rows_come_from_the_indexed_constants(source_file):
    """Each indexed constant is a row, in source order."""
    rows, report = _reconcile(source_file, CONSTANTS)

    assert [row.name for row, _ in rows] == [
        "M.a",
        "M.instInhabitedNat",
        "M.b",
        "M.b_real",
    ]
    assert {row.statement_route for row, _ in rows} == {"environment"}
    assert (report.matched_by_name, report.matched_by_range) == (2, 1)
    assert report.export_only == {"theorem": 1}


def test_matched_rows_keep_the_parser_source_and_references(source_file):
    """A matched row takes source text, link and references from the parser."""
    rows, _ = _reconcile(source_file, CONSTANTS)
    by_name = {row.name: (row, references) for row, references in rows}

    row, references = by_name["M.a"]
    assert row.source_text == "theorem a : True := trivial\n"
    assert row.source_link == "https://host/blob/c/M.lean#L3-L3"
    assert references == ["True"]
    assert row.statement_context == "theorem M.a : True"


def test_unnamed_instance_is_matched_by_range(source_file):
    """An instance without a written name gets Lean's name and its source body."""
    rows, _ = _reconcile(source_file, CONSTANTS)
    by_name = {row.name: row for row, _ in rows}

    instance = by_name["M.instInhabitedNat"]
    assert instance.statement_context == (
        "instance M.instInhabitedNat : Inhabited Nat := ⟨0⟩"
    )
    assert instance.source_link.endswith("#L5-L5")


def test_generated_constant_takes_lean_range_and_type_constants(source_file):
    """A constant the parser does not have is built from the export alone."""
    rows, _ = _reconcile(source_file, CONSTANTS)
    by_name = {row.name: (row, references) for row, references in rows}

    row, references = by_name["M.b_real"]
    assert row.source_text == "@[gen] theorem b : True := trivial"
    assert row.source_link.endswith("#L7-L7")
    assert references == ["M.a"]


def test_repeated_name_keeps_the_first_constant(source_file, caplog):
    """A name listed by two modules has one row, from the first of them."""
    again = constant("M.a", module="N", range=(3, 0, 3, 27), signature="M.a : False")
    export = StatementExport(
        "4.32.0", frozenset({"M", "N"}), CONSTANTS + [again], duplicates_dropped=2
    )

    rows, report = environment_rows(
        [source_file], ["M"], [DECLARATIONS], [{}], export, "h/", _parser_rows
    )
    with caplog.at_level("INFO"):
        report.log()

    assert [row.statement_context for row, _ in rows if row.name == "M.a"] == [
        "theorem M.a : True"
    ]
    assert (report.repeated_names, report.missing_files) == (1, 0)
    assert "1 repeated rows left out here, 2 by the exporter" in caplog.text


def test_one_row_per_name_prefers_the_module_lean_assigns(source_file, tmp_path):
    """A row the parser builds elsewhere does not take a name the export assigns."""
    other = tmp_path / "N.lean"
    other.write_text(SOURCE, encoding="utf-8")
    export = StatementExport("4.32.0", frozenset({"M"}), CONSTANTS)

    rows, report = environment_rows(
        [other, source_file],
        ["N", "M"],
        [DECLARATIONS, DECLARATIONS],
        [{}, {}],
        export,
        "h/",
        _parser_rows,
    )

    names = [row.name for row, _ in rows]
    assert names.count("M.a") == 1
    assert {row.module for row, _ in rows if row.name == "M.a"} == {"M"}
    assert report.repeated_names == 2


@pytest.mark.parametrize("listed_twice", [False, True])
def test_instance_declared_again_in_another_module(source_file, tmp_path, listed_twice):
    """A module that declares another module's instance again matches the export.

    The export names that module in ``also_in`` or, as an older export does,
    lists the constant a second time under it.
    """
    other = tmp_path / "N.lean"
    other.write_text(SOURCE, encoding="utf-8")
    instance = CONSTANTS[1]
    if listed_twice:
        constants = [*CONSTANTS, replace(instance, module="N")]
    else:
        constants = [
            replace(c, also_in=("N",)) if c is instance else c for c in CONSTANTS
        ]
    export = StatementExport("4.32.0", frozenset({"M", "N"}), constants)

    rows, report = environment_rows(
        [source_file, other],
        ["M", "N"],
        [DECLARATIONS, [DECLARATIONS[1]]],
        [{}, {}],
        export,
        "h/",
        _parser_rows,
    )

    assert report.inconsistent_modules == {}
    assert [(row.module, row.name) for row, _ in rows] == [
        ("M", "M.a"),
        ("M", "M.instInhabitedNat"),
        ("M", "M.b"),
        ("M", "M.b_real"),
    ]


def test_guessed_name_that_lean_lacks_is_dropped(source_file):
    """A generated name of the parser that is not a constant is no row."""
    rows, report = _reconcile(source_file, CONSTANTS)

    assert "M.b_guess" not in {row.name for row, _ in rows}
    assert report.dropped == {"not in Lean: gen": 1}


def test_module_outside_the_export_falls_back_to_the_parser(source_file):
    """Without the module in the export, the parser's rows are used and marked."""
    rows, report = _reconcile(source_file, CONSTANTS, modules=frozenset())

    assert [row.name for row, _ in rows] == ["M.a", "M.b"]
    assert [row.statement_route for row, _ in rows] == ["fallback", "fallback"]
    assert report.uncovered_modules == ["M"]
    assert report.fallback_rows == 2


@pytest.mark.parametrize(
    "changed",
    [
        constant("M.a", range=(4, 0, 4, 27)),
        constant("M.a", module="Other", range=(3, 0, 3, 27)),
    ],
)
def test_mismatched_build_falls_back_to_the_parser(source_file, changed):
    """A written declaration elsewhere in the export marks a stale build."""
    constants = [changed] + CONSTANTS[1:]

    rows, report = _reconcile(source_file, constants)

    assert [row.name for row, _ in rows] == ["M.a", "M.b"]
    assert [row.statement_route for row, _ in rows] == ["fallback", "fallback"]
    assert "M.a has range" in report.inconsistent_modules["M"]
    assert (report.fallback_rows, report.covered_files) == (2, 0)


def test_written_declaration_missing_from_the_export(source_file):
    """A declaration the build does not have marks the module as stale."""
    rows, report = _reconcile(source_file, CONSTANTS[1:])

    assert {row.statement_route for row, _ in rows} == {"fallback"}
    assert report.inconsistent_modules == {"M": "M.a is not in the export"}


def test_fallback_is_counted_in_the_log(source_file, caplog):
    """The log summary states how many rows and modules fell back."""
    _, report = _reconcile(source_file, CONSTANTS[1:])

    with caplog.at_level("INFO"):
        report.log()

    assert (
        "Fallback to reconstructed statements: 2 rows from 1 modules "
        "(0 not in the export, 1 not matching it)"
    ) in caplog.text


def test_consistent_module_has_no_fallback(source_file, caplog):
    """A package whose modules all match logs a fallback of zero."""
    _, report = _reconcile(source_file, CONSTANTS)

    with caplog.at_level("INFO"):
        report.log()

    assert report.fallback_rows == 0
    assert "Fallback to reconstructed statements: 0 rows from 0 modules" in (
        caplog.text
    )


def test_constants_without_a_source_file_are_counted(source_file):
    """Constants of a covered module that has no file are reported."""
    lost = constant("N.x", module="N")

    _, report = _reconcile(source_file, CONSTANTS + [lost], frozenset({"M", "N"}))

    assert report.missing_files == 1


def test_unnamed_instance_elsewhere_in_the_export(source_file):
    """An unnamed instance whose range no exported constant has marks a stale build."""
    moved = constant(
        "M.instInhabitedNat",
        kind="instance",
        range=(6, 0, 6, 31),
        selection=(6, 0, 6, 8),
    )
    constants = [CONSTANTS[0], moved] + CONSTANTS[2:]

    rows, report = _reconcile(source_file, constants)

    assert {row.statement_route for row, _ in rows} == {"fallback"}
    assert report.inconsistent_modules == {
        "M": "no exported constant has the range (5, 0, 5, 31)"
    }


def test_local_instance_is_shown_as_an_instance(source_file):
    """An instance Lean does not register, such as a local one, keeps its keyword."""
    local = constant(
        "M.instInhabitedNat",
        kind="def",
        info="definition",
        range=(5, 0, 5, 31),
        selection=(5, 0, 5, 8),
        signature="M.instInhabitedNat : Inhabited Nat",
    )
    constants = [CONSTANTS[0], local] + CONSTANTS[2:]

    rows, report = _reconcile(source_file, constants)

    by_name = {row.name: row for row, _ in rows}
    assert report.matched_by_range == 1
    assert by_name["M.instInhabitedNat"].statement_context == (
        "instance M.instInhabitedNat : Inhabited Nat := ⟨0⟩"
    )


def test_declaration_private_in_lean_only(source_file):
    """A written name that Lean keeps private is consistent and left out."""
    hidden = constant(
        "_private.M.0.M.a",
        range=(3, 0, 3, 27),
        selection=(3, 8, 3, 9),
        flags=frozenset({"private"}),
    )

    rows, report = _reconcile(source_file, [hidden] + CONSTANTS[1:])

    assert report.inconsistent_modules == {}
    assert [row.name for row, _ in rows] == ["M.instInhabitedNat", "M.b", "M.b_real"]
    assert report.dropped == {"not indexed: private": 1, "not in Lean: gen": 1}


def test_private_constant_elsewhere_marks_a_stale_build(source_file):
    """A private constant with another range than the source is a mismatch."""
    hidden = constant(
        "_private.M.0.M.a", range=(4, 0, 4, 27), flags=frozenset({"private"})
    )

    _, report = _reconcile(source_file, [hidden] + CONSTANTS[1:])

    assert report.inconsistent_modules == {
        "M": "M.a has range (4, 0, 4, 27) in the export"
    }


def test_unnamed_instance_that_lean_keeps_private(source_file):
    """An unnamed instance may match a constant that is not indexed."""
    hidden = constant(
        "_private.M.0.M.instInhabitedNat",
        kind="instance",
        range=(5, 0, 5, 31),
        flags=frozenset({"private", "instance"}),
    )
    constants = [CONSTANTS[0], hidden] + CONSTANTS[2:]

    rows, report = _reconcile(source_file, constants)

    assert report.inconsistent_modules == {}
    assert [row.name for row, _ in rows] == ["M.a", "M.b", "M.b_real"]


def test_constant_past_the_end_of_the_file(source_file):
    """A constant recorded after the last line marks a stale build."""
    late = constant("M.late", range=(40, 0, 41, 10), selection=(40, 8, 40, 12))

    rows, report = _reconcile(source_file, CONSTANTS + [late])

    assert {row.statement_route for row, _ in rows} == {"fallback"}
    assert report.inconsistent_modules == {"M": "M.late ends past the end of the file"}


def test_constructors_keep_their_indentation(tmp_path):
    """A body that starts its own line keeps the indentation it is written with."""
    path = tmp_path / "M.lean"
    path.write_text("inductive T : Type\n  | a\n  | b\n", encoding="utf-8")
    written = _declaration(
        0,
        "T",
        1,
        kind="inductive",
        range=[0, 1, 0, 30, 3, 5],
        body=[21, 2, 2, 30, 3, 5],
    )
    inductive = constant(
        "T",
        kind="inductive",
        info="inductive",
        range=(1, 0, 3, 5),
        selection=(1, 10, 1, 11),
        signature="T : Type",
    )
    export = StatementExport("4.32.0", frozenset({"M"}), [inductive])

    rows, _ = environment_rows(
        [path], ["M"], [[written]], [{}], export, "https://host/", _parser_rows
    )

    assert [row.statement_context for row, _ in rows] == [
        "inductive T : Type\n  | a\n  | b"
    ]
