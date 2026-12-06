"""Turn a package's Lean sources into declaration rows without building it.

The build-free parser in ``src/lean_explore/parser/`` (Python module
``lean_source_parser``) reads every source file of the package and reports
each declaration with the ranges Lean records for it. The rows match what the
doc-gen4 path stores for the same declaration: the same line range, source
text, docstring and source link format.

The parser does not elaborate, so dependencies are what each signature refers
to as far as it is written down (the parser's ``refs`` module finds them): the
identifiers that resolve to a known declaration by Lean's lookup rules, the
constants that a notation declared in source stands for, and the fields
accessed on a term whose type is written. With ``ParseSettings.derive_names``
the parser also names anonymous instances, and adds the default lemmas of
``simps`` attributes, from types it elaborates from source. Each name has a
confidence (``name_confidence``): ``exact`` when the source settles it,
``approximate`` when a naming rule such as that of ``to_additive`` guessed it,
``low`` when the guess is often wrong. ``ParseSettings.min_name_confidence``
decides which are stored; by default only exact names are.
Install the parser with ``pip install ./src/lean_explore/parser/crates/lean-source-py``.
"""

import importlib
import logging
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from lean_explore.extract.docgen.lean_source import select_source_lines
from lean_explore.extract.environment.export import (
    StatementExport,
    read_statement_export,
)
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.settings import ParseSettings
from lean_explore.extract.source.context import context_source_files
from lean_explore.extract.source.fetch import read_commit, source_directory
from lean_explore.extract.source.statement_context import (
    StatementContext,
    statement_contexts,
)
from lean_explore.extract.types import Declaration

logger = logging.getLogger(__name__)

_UNSTORED_KINDS = {
    "example",
    "field",
    "let_rec",
    "parent_projection",
    "proof_wanted",
    "where_decl",
}
"""Parser kinds that doc-gen4 extraction does not store as declarations."""

_IGNORED_DIRECTORIES = {".git", ".lake", "lake-packages"}

SOURCE_ROUTE = "source"
"""Route of a statement context that the parser reconstructs from source."""


def load_parser() -> ModuleType:
    """Import the build-free parser's Python bindings.

    Returns:
        The ``lean_source_parser`` module.

    Raises:
        RuntimeError: If the bindings are not installed.
    """
    try:
        return importlib.import_module("lean_source_parser")
    except ImportError as error:
        raise RuntimeError(
            "Source extraction needs the lean_source_parser module; install it "
            "with `pip install ./src/lean_explore/parser/crates/lean-source-py`"
        ) from error


def _leading_spaces_size(text: str) -> int:
    """Count the indentation that Lean removes from a docstring.

    Ports ``findLeadingSpacesSize`` from Lean's ``Init/Data/String/Extra.lean``:
    the smallest indentation of the lines after the first, where the line that
    follows a blank line is not counted.
    """
    newline = text.find("\n")
    if newline < 0:
        return 0
    minimum = len(text.encode("utf-8"))
    current = 0
    counting = True
    for character in text[newline + 1 :]:
        if counting:
            if character in " \t":
                current += 1
                continue
            if character != "\n":
                minimum = min(current, minimum)
            counting = False
        elif character == "\n":
            counting = True
            current = 0
    return minimum


def lean_docstring(doc_comment: str) -> str:
    """Return the docstring Lean and doc-gen4 store for a doc comment.

    Args:
        doc_comment: The doc comment as written, ``/-- ... -/``.

    Returns:
        The text between the delimiters, de-indented the way Lean's
        ``String.removeLeadingSpaces`` does it, without leading whitespace.
    """
    text = doc_comment.removeprefix("/--").removesuffix("-/")
    size = _leading_spaces_size(text)
    if size:
        lines = []
        for line in text.split("\n"):
            indent = len(line) - len(line.lstrip(" \t"))
            lines.append(line[min(indent, size) :])
        text = "\n".join(lines)
    return text.lstrip()


def source_link_base(git_url: str, commit: str) -> str:
    """Return the GitHub URL prefix of the package's files at a commit.

    Args:
        git_url: Repository URL from the package configuration.
        commit: Commit the sources are checked out at.

    Returns:
        A prefix that a repository-relative path completes to a file URL.
    """
    return f"{git_url.rstrip('/').removesuffix('.git')}/blob/{commit}/"


def _module_name(path: Path, root: Path) -> str:
    """Return the Lean module name of a source file below ``root``."""
    return ".".join(path.relative_to(root).with_suffix("").parts)


def package_files(
    source_root: Path, include_module: Callable[[str], bool]
) -> list[Path]:
    """List the package's Lean files whose modules the package includes.

    Args:
        source_root: Root of the package's repository checkout.
        include_module: Predicate selecting the package's modules.

    Returns:
        The matching ``.lean`` files, sorted by path.
    """
    return sorted(
        path
        for path in source_root.rglob("*.lean")
        if not _IGNORED_DIRECTORIES & set(path.relative_to(source_root).parts)
        and include_module(_module_name(path, source_root))
    )


def name_confidence(declaration: dict[str, Any]) -> str:
    """Say how far the name of a parsed declaration can be trusted.

    Args:
        declaration: A declaration as ``lean_source_parser`` reports it.

    Returns:
        ``low`` when the parser marks the name ``low_confidence``,
        ``approximate`` when it marks it ``approximate``, ``exact`` otherwise.
    """
    if declaration.get("low_confidence"):
        return "low"
    return "approximate" if declaration["approximate"] else "exact"


def is_stored(
    declaration: dict[str, Any],
    include_approximate: bool = False,
    include_low_confidence: bool = False,
) -> bool:
    """Decide whether doc-gen4 extraction would store a parsed declaration.

    Args:
        declaration: A declaration as ``lean_source_parser`` reports it.
        include_approximate: Keep names that a naming rule derived.
        include_low_confidence: With ``include_approximate``, also keep the
            derived names whose guess is often wrong.

    Returns:
        False for unnamed, private and auxiliary declarations, generated
        ``.mk`` constructors and, unless requested, rule-derived names.
    """
    name = declaration["name"]
    confidence = name_confidence(declaration)
    return not (
        name is None
        or name.endswith(".mk")
        or declaration["kind"] in _UNSTORED_KINDS
        or "private" in declaration["modifiers"]
        or (confidence != "exact" and not include_approximate)
        or (confidence == "low" and not include_low_confidence)
    )


def _to_declaration(
    declaration: dict[str, Any], lines: list[str], path: str, link_base: str
) -> Declaration:
    """Build the stored row for one parsed declaration."""
    _, start_line, _, _, end_line, _ = declaration["range"]
    doc_comment = declaration.get("doc_text")
    return Declaration(
        name=declaration["name"],
        module=declaration["module"],
        docstring=lean_docstring(doc_comment) if doc_comment else None,
        source_text=select_source_lines(lines, start_line, end_line, path),
        source_link=f"{link_base}{declaration['file']}#L{start_line}-L{end_line}",
        dependencies=None,
        name_confidence=name_confidence(declaration),
    )


def _stored_rows(
    path: Path,
    file_declarations: list[dict[str, Any]],
    link_base: str,
    settings: ParseSettings,
    contexts: dict[int, StatementContext],
) -> list[tuple[Declaration, list[str]]]:
    """Build one file's stored rows, each with the names it refers to.

    Each row takes the statement context recorded for its own position in the
    file, so a name declared twice cannot take the other one's statement.
    """
    stored = [
        declaration
        for declaration in file_declarations
        if is_stored(
            declaration, settings.include_approximate, settings.include_low_confidence
        )
    ]
    if not stored:
        return []
    with open(path, encoding="utf-8", errors="replace") as source_file:
        lines = source_file.readlines()
    rows = []
    for declaration in stored:
        row = _to_declaration(declaration, lines, str(path), link_base)
        context = contexts.get(declaration["index"])
        if context is not None:
            row.statement_context = context.statement
            row.statement_note = context.note
            row.statement_confidence = context.confidence
            row.statement_route = SOURCE_ROUTE
        rows.append((row, declaration["references"]))
    return rows


def _read_rows(
    paths: list[Path],
    source_root: Path,
    link_base: str,
    settings: ParseSettings,
    known_names: Collection[str],
    context_paths: Sequence[Path],
    statement_export: StatementExport | None = None,
) -> dict[str, tuple[Declaration, list[str]]]:
    """Parse the files and build the stored rows by name, in file order.

    Each row comes with the names the parser resolved in its signature and
    carries its statement context. With a statement export, the export
    decides the rows and their statements wherever it covers the sources (see
    ``environment.reconcile``). The parser's output is released on return,
    before the rows are worked on.
    """
    parser = load_parser()
    parsed = parser.parse_files(
        [str(path) for path in paths],
        root=str(source_root),
        text=True,
        context_paths=[str(path) for path in context_paths],
        references=True,
        known_names=list(known_names),
        include_approximate=settings.include_approximate,
        derive_names=settings.derive_names,
    )
    contexts = statement_contexts(parser, paths, parsed, context_paths)

    def parser_rows(
        path: Path,
        declarations: list[dict[str, Any]],
        file_contexts: dict[int, StatementContext],
    ) -> list[tuple[Declaration, list[str]]]:
        return _stored_rows(path, declarations, link_base, settings, file_contexts)

    if statement_export is None:
        ordered = [
            row
            for path, declarations, file_contexts in zip(
                paths, parsed, contexts, strict=True
            )
            for row in parser_rows(path, declarations, file_contexts)
        ]
    else:
        from lean_explore.extract.environment.reconcile import environment_rows

        modules = [_module_name(path, source_root) for path in paths]
        ordered, report = environment_rows(
            paths, modules, parsed, contexts, statement_export, link_base, parser_rows
        )
        report.log()
    rows: dict[str, tuple[Declaration, list[str]]] = {}
    for row in ordered:
        # A name declared twice keeps its first declaration.
        rows.setdefault(row[0].name, row)
    return rows


def _set_dependencies(
    rows: dict[str, tuple[Declaration, list[str]]], known_names: Collection[str]
) -> None:
    """Keep, as each row's dependencies, the references that are stored.

    The parser resolves an identifier to whatever Lean would, including
    private declarations, structure fields and other names that are not
    stored. Such a name shadows the other candidates, so the identifier is
    not a reference to any of them, and it is dropped here. The same holds
    for what a notation or a field access stands for: ``a + b`` refers to
    the class method ``HAdd.hAdd``, which is not a row.
    """
    stored = frozenset(known_names).union(rows)
    for name, (declaration, references) in rows.items():
        kept = [
            reference
            for reference in references
            if reference in stored and reference != name
        ]
        declaration.dependencies = kept or None


def parse_package_sources(
    source_root: Path,
    link_base: str,
    include_module: Callable[[str], bool],
    settings: ParseSettings | None = None,
    known_names: Collection[str] = (),
    context_paths: Sequence[Path] = (),
    statement_export: StatementExport | None = None,
) -> list[Declaration]:
    """Parse a package checkout into declaration rows.

    Args:
        source_root: Root of the package's repository checkout.
        link_base: URL prefix for source links, from ``source_link_base``.
        include_module: Predicate selecting the package's modules.
        settings: Whether to derive names, and the least trusted names to
            keep. Names below ``exact``, such as ``to_additive`` translations
            without a written name, are guesses and can name declarations
            that do not exist. Defaults to ``ParseSettings()``.
        known_names: Names of declarations outside the package, such as those
            of its dependencies, that its signatures can refer to.
        context_paths: Lean source files outside the package: those of Lean
            itself and of the package's dependencies. The parser reads the
            notations they declare (without them ``a + b`` refers to
            nothing) and the declarations that fields are looked up in. A
            file takes part in the modules that import it, so its path must
            end with its module name, as ``.../Init/Core.lean`` does.
        statement_export: The package's constants as a build of it exported
            them. Where it covers the sources, it decides which declarations
            are rows and what statement each is shown with.

    Returns:
        One row per stored declaration name, in file order.
    """
    settings = settings or ParseSettings()
    paths = package_files(source_root, include_module)
    known_names = frozenset(known_names)
    rows = _read_rows(
        paths,
        source_root,
        link_base,
        settings,
        known_names,
        context_paths,
        statement_export,
    )
    _set_dependencies(rows, known_names)
    confidences = Counter(row.name_confidence for row, _ in rows.values())
    logger.info(
        "Parsed %d source files into %d declarations; names by confidence: %s",
        len(paths),
        len(rows),
        ", ".join(f"{count} {level}" for level, count in sorted(confidences.items())),
    )
    return [declaration for declaration, _ in rows.values()]


def extract_source_package(
    lean_root: Path,
    package_config: PackageConfig,
    known_names: Collection[str] = (),
    settings: ParseSettings | None = None,
    statement_export: Path | None = None,
) -> list[Declaration]:
    """Extract a source package from its checkout under ``lean_root``.

    Args:
        lean_root: Root directory containing the package workspaces.
        package_config: Configuration of the package.
        known_names: Names of declarations extracted from other packages,
            which this package's signatures can refer to.
        settings: Whether to derive names, and the least trusted names to
            keep; see ``parse_package_sources``.
        statement_export: File written by ``lean/ExportStatements.lean`` from
            a build of the package at the same commit, if one is available.

    Returns:
        The package's declarations, or an empty list if it was not fetched.
    """
    directory = source_directory(lean_root, package_config.name)
    if not (directory / ".git").exists():
        logger.warning("No sources found for %s at %s", package_config.name, directory)
        return []
    link_base = source_link_base(package_config.git_url, read_commit(directory))
    context_paths = context_source_files(lean_root, package_config)
    subdirectory = package_config.source_subdirectory.strip("/")
    if subdirectory:
        # Modules are named from the subdirectory, links from the repository.
        directory = directory / subdirectory
        link_base = f"{link_base}{subdirectory}/"
    logger.info(
        "[%s] Parsing sources (no build) with %d context files",
        package_config.name,
        len(context_paths),
    )
    export = None
    if statement_export is not None:
        export = read_statement_export(
            statement_export, package_config.should_include_module
        )
        logger.info(
            "[%s] Read %d constants of %d modules from %s (Lean %s)",
            package_config.name,
            len(export.constants),
            len(export.modules),
            statement_export,
            export.lean_version,
        )
    return parse_package_sources(
        directory,
        link_base,
        package_config.should_include_module,
        settings,
        known_names=known_names,
        context_paths=context_paths,
        statement_export=export,
    )
