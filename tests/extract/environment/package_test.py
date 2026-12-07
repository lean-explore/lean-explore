"""The fixture package read with its export and the parser's bindings."""

import pytest

from lean_explore.extract.environment.export import read_statement_export
from lean_explore.extract.packages.config import ExtractionMethod, PackageConfig
from lean_explore.extract.settings import ParseSettings
from lean_explore.extract.source.reader import (
    extract_source_package,
    parse_package_sources,
)
from tests.extract.environment.export_test import INDEXED
from tests.extract.environment.fixtures import EXPORT, PACKAGE, include_pkg
from tests.extract.source.fixtures import make_repository

LINK_BASE = "https://github.com/owner/pkg/blob/abc123/"


@pytest.fixture(params=[True, False], ids=["derived names", "written names"])
def derive_names(request) -> bool:
    """Whether the parser derives the names of anonymous instances."""
    return request.param


@pytest.fixture
def rows(derive_names):
    """The package's rows with its export, by name."""
    pytest.importorskip("lean_source_parser")
    export = read_statement_export(EXPORT, include_pkg)
    declarations = parse_package_sources(
        PACKAGE,
        LINK_BASE,
        include_pkg,
        ParseSettings(derive_names=derive_names),
        statement_export=export,
    )
    return {row.name: row for row in declarations}


def _instance(derive_names: bool, short: str, rest: str) -> str:
    """The statement of an anonymous instance of the package.

    With derived names the parser gives the instance a statement context, so
    its body is shown under the namespace it is written in.
    """
    if derive_names:
        return f"namespace Pkg\ninstance {short}{rest}"
    return f"instance Pkg.{short}{rest}"


def test_every_indexed_constant_is_a_row(rows):
    """Rows are exactly the indexed constants, all with exact statements."""
    assert set(rows) == INDEXED
    assert {row.statement_route for row in rows.values()} == {"environment"}
    assert {
        (row.statement_confidence, row.name_confidence) for row in rows.values()
    } == {("exact", "exact")}


def test_section_variables_are_in_the_signature(rows):
    """The section variables a definition uses are binders of its signature."""
    assert rows["Pkg.sq_def"].statement_context == (
        "theorem Pkg.sq_def {α : Type} [Mul α] (a : α) : Pkg.sq a = a * a"
    )
    assert rows["Pkg.sq"].statement_context == (
        "namespace Pkg\n"
        "/-- The square of an element. -/\n"
        "def sq {α : Type} [Mul α] (a : α) : α := a * a"
    )


def test_structure_shows_parents_and_fields(rows):
    """A structure shows what it extends and its fields as written."""
    assert rows["Pkg.Point3"].statement_context == (
        "namespace Pkg\nstructure Point3 : Type\n  extends Pkg.Point\nwhere\n  z : Nat"
    )


def test_constants_the_parser_cannot_name(rows, derive_names):
    """Unnamed and derived instances and ext lemmas get Lean's names."""
    assert rows["Pkg.instInhabitedPoint"].statement_context == _instance(
        derive_names, "instInhabitedPoint", " : Inhabited Pkg.Point := ⟨⟨0, 0⟩⟩"
    )
    assert rows["Pkg.instInhabitedPoint"].source_text.startswith("instance : Inhabited")
    assert rows["Pkg.Point.ext_iff"].statement_context == (
        "theorem Pkg.Point.ext_iff {x y : Pkg.Point} : x = y ↔ x.x = y.x ∧ x.y = y.y"
    )


def test_generated_constants_name_the_declaration_they_come_from(rows):
    """A constant an attribute or clause generates is shown with its declaration."""
    ext_iff = rows["Pkg.Point.ext_iff"]
    derived = rows["Pkg.instReprPoint"]

    assert ext_iff.source_link == f"{LINK_BASE}Pkg/Basic.lean#L10-L15"
    assert ext_iff.source_text.startswith("/-- A point of the plane")
    assert ext_iff.dependencies == ["Pkg.Point"]
    assert ext_iff.statement_note == (
        "`Pkg.Point.ext_iff` is generated from `Pkg.Point` by `ext`, "
        "and the statement shown is that of `Pkg.Point.ext_iff`."
    )
    assert derived.statement_note == (
        "`Pkg.instReprPoint` is generated from `Pkg.Point` by `deriving Repr`, "
        "and the statement shown is that of `Pkg.instReprPoint`."
    )
    assert rows["Pkg.Point"].statement_note is None


def test_ambiguous_statement_is_shown_disambiguated(rows):
    """The row shows the signature printed again, not the ambiguous one."""
    assert rows["Pkg.add_wrap"].statement_context == (
        "theorem Pkg.add_wrap (a b : Nat) : (a + b : Pkg.Wrap) = (a + b : Nat)"
    )


def test_scoped_and_local_instances_are_instances(rows, derive_names):
    """Scoped and local instances are rows under Lean's names, as instances."""
    assert rows["Pkg.instNonemptyPoint"].statement_context == (
        "instance Pkg.instNonemptyPoint : Nonempty Pkg.Point"
    )
    assert rows["Pkg.instInhabitedPoint3"].statement_context == _instance(
        derive_names,
        "instInhabitedPoint3",
        " : Inhabited Pkg.Point3 := ⟨{ x := 1, y := 1, z := 1 }⟩",
    )


def test_package_checkout_with_an_export_file(tmp_path):
    """A source package given an export file reads it for its own modules."""
    pytest.importorskip("lean_source_parser")
    source = (PACKAGE / "Pkg" / "Basic.lean").read_text(encoding="utf-8")
    make_repository(tmp_path / "pkg" / "source", {"Pkg/Basic.lean": source})
    config = PackageConfig(
        name="pkg",
        git_url="https://github.com/owner/pkg",
        module_prefixes=["Pkg"],
        extraction=ExtractionMethod.SOURCE,
    )

    declarations = extract_source_package(tmp_path, config, statement_export=EXPORT)

    assert {row.name for row in declarations} == INDEXED


def test_without_an_export_the_parser_route_is_unchanged():
    """No export means the reconstructed statements, as before."""
    pytest.importorskip("lean_source_parser")

    declarations = parse_package_sources(
        PACKAGE, LINK_BASE, include_pkg, ParseSettings(derive_names=False)
    )

    by_name = {row.name: row for row in declarations}
    assert "Pkg.instInhabitedPoint" not in by_name
    # A row without a statement context, such as a syntax declaration's, has
    # no route either.
    routes = {row.statement_route for row in declarations if row.statement_context}
    assert routes == {"source"}
    assert by_name["Pkg.sq_def"].statement_context.startswith("namespace Pkg\n")
