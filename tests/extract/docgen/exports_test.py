"""Tests for statement exports in the extraction of every package."""

import logging
from pathlib import Path

from lean_explore.extract.docgen import parser
from lean_explore.extract.packages import registry, workspace
from lean_explore.extract.packages.config import ExtractionMethod, PackageConfig
from lean_explore.extract.settings import ParseSettings
from lean_explore.extract.types import Declaration


def _row(
    name: str, module: str, route: str | None, confidence: str | None
) -> Declaration:
    """A row of ``module`` with the given statement route and name confidence."""
    return Declaration(
        name=name,
        module=module,
        docstring=None,
        source_text="",
        source_link="",
        dependencies=None,
        statement_context="s" if route else None,
        statement_route=route,
        name_confidence=confidence,
    )


def _registry(monkeypatch, *configs: PackageConfig) -> None:
    """Register only the given packages, extracted in the order given."""
    monkeypatch.setattr(
        registry, "PACKAGE_REGISTRY", {config.name: config for config in configs}
    )
    monkeypatch.setattr(
        workspace, "get_extraction_order", lambda: [c.name for c in configs]
    )


def _package(name: str, extraction: ExtractionMethod) -> PackageConfig:
    """A package configuration of the given extraction method."""
    return PackageConfig(
        name=name,
        git_url=f"https://github.com/owner/{name}",
        module_prefixes=[name.capitalize()],
        extraction=extraction,
    )


def test_source_package_gets_its_export(monkeypatch, tmp_path):
    """Each source package is given its own export from the parse settings."""
    calls = []

    def extract(lean_root, config, known_names, settings, statement_export):
        calls.append((config.name, settings, statement_export))
        return []

    monkeypatch.setattr(parser, "extract_source_package", extract)
    _registry(monkeypatch, _package("mathlib", ExtractionMethod.SOURCE))
    export = tmp_path / "mathlib.jsonl"
    settings = ParseSettings(derive_names=False, statement_exports={"mathlib": export})

    assert parser._extract_package(tmp_path, "mathlib", (), settings) == []

    assert calls == [("mathlib", settings, export)]


def test_docgen_package_ignores_an_export(monkeypatch, tmp_path, caplog):
    """A package read from doc-gen4 output warns that its export is not used."""
    monkeypatch.setattr(parser, "_extract_docgen_package", lambda *args: [])
    _registry(monkeypatch, _package("flt", ExtractionMethod.DOCGEN))
    settings = ParseSettings(statement_exports={"flt": tmp_path / "flt.jsonl"})

    with caplog.at_level(logging.WARNING):
        assert parser._extract_package(tmp_path, "flt", (), settings) == []

    assert "[flt] Ignoring the statement export" in caplog.text


def test_exported_name_replaces_a_parser_row_of_an_earlier_package(monkeypatch, caplog):
    """A name a later package's export has is not kept from the parser.

    Core declares ``List.orderedInsert`` privately in a ``module`` file, which
    the parser does not see, and Mathlib declares a public constant of that
    name. The rows of other names, and doc-gen4 rows, are kept.
    """
    rows = {
        "core": [
            _row("List.orderedInsert", "Lean.Sort", "source", "exact"),
            _row("List.length", "Init.List", "source", "exact"),
            _row("Nat.add", "Init.Nat", None, None),
        ],
        "mathlib": [
            _row("List.orderedInsert", "Mathlib.Sort", "environment", "exact"),
            _row("Nat.add", "Mathlib.Nat", "environment", "exact"),
        ],
    }
    monkeypatch.setattr(
        parser, "_extract_package", lambda root, name, known, settings: rows[name]
    )
    monkeypatch.setattr(workspace, "get_extraction_order", lambda: list(rows))

    with caplog.at_level(logging.INFO):
        kept = parser._extract_all_packages(Path("lean"))

    assert [(row.name, row.module) for row in kept] == [
        ("List.length", "Init.List"),
        ("Nat.add", "Init.Nat"),
        ("List.orderedInsert", "Mathlib.Sort"),
        ("Nat.add", "Mathlib.Nat"),
    ]
    assert "Left out 1 parser rows" in caplog.text
