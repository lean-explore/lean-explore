"""Tests for the doc_parser extraction orchestration.

Covers doc-gen4 output format detection and the end-to-end
``extract_declarations`` pipeline over synthetic package workspaces.
"""

import json
import logging
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.docgen import parser
from lean_explore.extract.docgen.parser import (
    _detect_docgen_format,
    extract_declarations,
)
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.source.parse_worker import ParsedPackage
from lean_explore.extract.types import Declaration
from lean_explore.models import Declaration as DBDeclaration
from tests.extract.docgen.fixtures import (
    MATHLIB_URL,
    DocgenRow,
    bmp_entry,
    const_node,
    create_docgen_db,
    create_minimal_docgen_db,
    mathlib_package_dir,
    write_bmp,
    write_file,
)

REQUIRED_TABLES = ["modules", "name_info", "declaration_ranges"]
FLT_URL = "https://github.com/ImperialCollegeLondon/FLT/blob/main/"


@pytest.fixture
def build_dir(temp_directory):
    """The ``.lake/build`` directory of a workspace named ``pkg``."""
    return temp_directory / "pkg" / ".lake" / "build"


def _write_placeholder_bmp(build_dir):
    write_file(build_dir / "doc-data" / "nested" / "Foo.bmp", "{}")


class TestDetectDocgenFormat:
    """Tests for doc-gen4 output format detection."""

    def test_valid_sqlite(self, build_dir):
        """Test detection returns 'sqlite' for a valid api-docs.db."""
        create_minimal_docgen_db(build_dir / "api-docs.db", REQUIRED_TABLES)
        _write_placeholder_bmp(build_dir)

        assert _detect_docgen_format(build_dir.parent.parent) == "sqlite"

    def test_bmp(self, build_dir):
        """Test detection returns 'bmp' when only BMP files exist."""
        _write_placeholder_bmp(build_dir)

        assert _detect_docgen_format(build_dir.parent.parent) == "bmp"

    def test_none_when_empty(self, build_dir):
        """Test detection returns 'none' without output or with an empty doc-data."""
        (build_dir / "doc-data").mkdir(parents=True)

        assert _detect_docgen_format(build_dir.parent.parent) == "none"

    @pytest.mark.parametrize(
        "database_bytes", [b"", b"this is not a sqlite database", None]
    )
    @pytest.mark.parametrize(("has_bmp", "expected"), [(True, "bmp"), (False, "none")])
    def test_invalid_sqlite_falls_back(
        self, build_dir, caplog, database_bytes, has_bmp, expected
    ):
        """Test empty, corrupt, or incomplete databases fall back to BMP."""
        database = build_dir / "api-docs.db"
        if database_bytes is None:
            create_minimal_docgen_db(database, ["modules"])
        else:
            write_file(database, database_bytes.decode())
        if has_bmp:
            _write_placeholder_bmp(build_dir)

        assert _detect_docgen_format(build_dir.parent.parent) == expected
        assert "checking for BMP fallback" in caplog.text


def _build_mathlib_sqlite_workspace(lean_root):
    """Create a mathlib workspace with SQLite output, including a projection."""
    write_file(
        mathlib_package_dir(lean_root) / "Mathlib/Foo.lean",
        "structure Foo extends Bar where\n  x : Nat\n@[simp]\ntheorem foo : True\n",
    )
    url = MATHLIB_URL + "Mathlib/Foo.lean"
    create_docgen_db(
        lean_root / "mathlib" / ".lake" / "build" / "api-docs.db",
        {"Mathlib.Foo": url, "Aesop.Y": url},
        [
            DocgenRow("Mathlib.Foo", "Foo", 1, 2, const_node("Bar"), docstring="Doc"),
            DocgenRow("Mathlib.Foo", "Foo.toBar", 1, 2),
            DocgenRow("Mathlib.Foo", "Foo.mk", 1, 2),
            DocgenRow("Mathlib.Foo", "foo", 3, 3),
            DocgenRow("Aesop.Y", "Aesop.y", 1, 1),
        ],
    )


def _build_flt_bmp_workspace(lean_root):
    """Create an flt workspace with legacy BMP output."""
    write_file(
        lean_root / "flt" / ".lake" / "packages" / "flt" / "FLT" / "B.lean",
        "def FLT.b := 1\n",
    )
    header = '<a href="#Nat">Nat</a><a href="#Foo">Foo</a>'
    write_bmp(
        lean_root / "flt" / ".lake" / "build" / "doc-data" / "FLT.B.bmp",
        "FLT.B",
        [
            bmp_entry("FLT.b", FLT_URL + "FLT/B.lean#L1-L1", "b doc", header),
            # Same name as a mathlib declaration: skipped on insert.
            bmp_entry("Foo", FLT_URL + "FLT/B.lean#L1-L1"),
        ],
    )


async def _stored_rows(engine):
    async with AsyncSession(engine) as session:
        result = await session.execute(select(DBDeclaration).order_by(DBDeclaration.id))
        return [
            (row.name, row.module, row.docstring, row.source_text, row.dependencies)
            for row in result.scalars()
        ]


class TestExtractDeclarations:
    """End-to-end tests for declaration extraction."""

    async def test_extracts_sqlite_and_bmp_workspaces(
        self, async_db_engine, temp_directory, monkeypatch, caplog
    ):
        """Test the full pipeline across SQLite and BMP workspaces."""
        lean_root = temp_directory / "lean"
        _build_mathlib_sqlite_workspace(lean_root)
        _build_flt_bmp_workspace(lean_root)
        monkeypatch.chdir(temp_directory)

        with caplog.at_level(logging.INFO, logger="lean_explore.extract"):
            await extract_declarations(async_db_engine, batch_size=2)

        assert await _stored_rows(async_db_engine) == [
            (
                "Foo",
                "Mathlib.Foo",
                "Doc",
                "structure Foo extends Bar where\n  x : Nat\n",
                json.dumps(["Bar"]),
            ),
            ("foo", "Mathlib.Foo", None, "@[simp]\ntheorem foo : True", None),
            ("FLT.b", "FLT.B", "b doc", "def FLT.b := 1\n", json.dumps(["Nat", "Foo"])),
        ]
        for message in [
            "[mathlib] Using SQLite format (api-docs.db)",
            "[flt] Using BMP format (1 files)",
            "No doc-gen4 output found for physlean",
            "Total declarations extracted: 4",
            "Filtered 1 auto-generated 'to*' projections",
            "Inserted 3 new declarations into database (skipped 1 duplicates)",
        ]:
            assert message in caplog.text

    async def test_raises_when_nothing_extracted(
        self, async_db_engine, temp_directory, monkeypatch
    ):
        """Test that a lean root without doc-gen4 output is an error."""
        (temp_directory / "lean").mkdir()
        monkeypatch.chdir(temp_directory)

        with pytest.raises(FileNotFoundError, match="No declarations extracted"):
            await extract_declarations(async_db_engine)

        assert await _stored_rows(async_db_engine) == []


def test_names_another_package_already_has_are_counted(monkeypatch, caplog, registry):
    """The log says how many declarations of each package are skipped."""

    def declaration(name: str, module: str) -> Declaration:
        return Declaration(
            name=name,
            module=module,
            docstring=None,
            source_text=f"def {name} := 0",
            source_link=f"https://example.com/{module}",
            dependencies=None,
        )

    extracted = {
        "lean": [declaration("Nat.add", "Init")],
        "batteries": [declaration("Nat.add", "Batteries"), declaration("b", "B")],
        "mathlib": [declaration("b", "Mathlib"), declaration("Nat.add", "Mathlib")],
    }
    registry.clear()
    for name in extracted:
        registry[name] = PackageConfig(name=name, git_url="u", module_prefixes=[])
    monkeypatch.setattr(
        parser, "_extract_package", lambda root, name, known: extracted[name]
    )

    with caplog.at_level(logging.WARNING, logger="lean_explore.extract"):
        declarations = parser.extract_all_packages(Path("lean")).declarations

    assert len(declarations) == 5
    assert "[batteries] 1 declarations skipped" in caplog.text
    assert "[mathlib] 2 declarations skipped" in caplog.text
    assert "(for example b, Nat.add)" in caplog.text
    assert "[lean]" not in caplog.text


def test_found_package_is_given_the_names_of_its_dependencies_alone(
    monkeypatch, registry, tmp_path
):
    """A curated package sees the curated names; a found one what it imports."""

    def declaration(name: str) -> Declaration:
        return Declaration(
            name=name,
            module="M",
            docstring=None,
            source_text="",
            source_link="",
            dependencies=None,
        )

    def package(name: str, depends_on=(), curated=True) -> PackageConfig:
        needed = list(depends_on)
        return PackageConfig(name, "u", [], depends_on=needed, curated=curated)

    registry.clear()
    registry["base"] = package("base")
    registry["library"] = package("library", ["base"])
    registry["other"] = package("other")
    registry["alone"] = package("alone", curated=False)
    registry["last"] = package("last", ["alone"])
    registry["user"] = package("user", ["library", "unregistered"], curated=False)
    given: dict[str, set[str]] = {}

    def extract(root, name, known):
        given[name] = set(known)
        return [declaration(f"{name}.x")]

    def extract_in_child(root, configuration, known):
        return ParsedPackage(extract(root, configuration.name, known))

    monkeypatch.setattr(parser, "_extract_package", extract)
    monkeypatch.setattr(parser, "parse_in_child", extract_in_child)
    for name in ("alone", "user"):
        (tmp_path / name / "source" / ".git").mkdir(parents=True)

    declarations = parser.extract_all_packages(tmp_path).declarations

    assert given["other"] == {"base.x", "library.x"}
    assert given["alone"] == set()
    assert given["user"] == {"base.x", "library.x"}
    assert given["last"] == {"base.x", "library.x", "other.x"}
    curated_first = ["base", "library", "other", "last", "alone", "user"]
    assert [row.package for row in declarations] == curated_first
    only = parser.extract_all_packages(tmp_path, ["base", "alone"]).declarations
    assert [row.package for row in only] == ["base", "alone"]
