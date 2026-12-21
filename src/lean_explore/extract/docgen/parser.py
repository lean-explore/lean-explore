"""Extract Lean declarations from doc-gen4 output into the search database.

This module orchestrates extraction: for every package workspace it detects
the doc-gen4 output format, parses declarations (reading their Lean source
text), filters auto-generated projections, and inserts the result.

Packages configured with ``ExtractionMethod.SOURCE`` are read from their
unbuilt sources instead (see :mod:`lean_explore.extract.source.reader`), and
those that a discovery tool found each in a process of its own (see
:mod:`lean_explore.extract.source.parse_worker`).

Supports two doc-gen4 output formats:
- SQLite database (api-docs.db): Used by doc-gen4 >= v4.29.0-rc2
  (see :mod:`lean_explore.extract.docgen.sqlite_reader`)
- BMP JSON files (.bmp): Used by doc-gen4 < v4.29.0-rc2
  (see :mod:`lean_explore.extract.docgen.bmp_reader`)
"""

import logging
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract.docgen.bmp_reader import parse_declarations_from_files
from lean_explore.extract.docgen.lean_source import (
    build_package_cache,
    read_lean_toolchain_version,
)
from lean_explore.extract.docgen.projection_filter import (
    filter_auto_generated_projections,
)
from lean_explore.extract.docgen.sqlite_reader import (
    parse_declarations_from_sqlite,
    validate_docgen_sqlite,
)
from lean_explore.extract.docgen.writer import insert_declarations_batch
from lean_explore.extract.packages.config import ExtractionMethod
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.source.declaration_cap import limit_declarations
from lean_explore.extract.source.fetch import source_directory
from lean_explore.extract.source.parse_worker import (
    ParsedPackage,
    ParseFailure,
    parse_in_child,
)
from lean_explore.extract.source.reader import extract_source_package
from lean_explore.extract.types import Declaration

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Extraction:
    """What was read from the packages.

    Attributes:
        declarations: The declarations of every package, each with the
            package it was read from, those of curated packages first.
        refused: Why each package that was not read, or not to the end, was
            left out, by name. None of its declarations are in the list.
        limited: Of which packages declarations were left out, and how many.
    """

    declarations: list[Declaration]
    refused: dict[str, str] = field(default_factory=dict)
    limited: dict[str, str] = field(default_factory=dict)


def _api_docs_path(workspace_path: Path) -> Path:
    """Return the location of a workspace's doc-gen4 SQLite database."""
    return workspace_path / ".lake" / "build" / "api-docs.db"


def _doc_data_dir(workspace_path: Path) -> Path:
    """Return the directory holding a workspace's legacy BMP files."""
    return workspace_path / ".lake" / "build" / "doc-data"


def _detect_docgen_format(workspace_path: Path) -> str:
    """Detect which doc-gen4 output format a workspace uses.

    Doc-gen4 >= v4.29.0-rc2 writes to a SQLite database (api-docs.db).
    Earlier versions write individual BMP JSON files to doc-data/.

    The SQLite file is validated before returning "sqlite" to guard against
    zero-byte, corrupt, or incompatible databases left by crashed builds.

    Args:
        workspace_path: Path to the package workspace (e.g., lean/mathlib).

    Returns:
        "sqlite" if a valid api-docs.db exists, "bmp" if BMP files exist,
        "none" otherwise.
    """
    api_docs_db = _api_docs_path(workspace_path)
    if api_docs_db.exists():
        if validate_docgen_sqlite(api_docs_db):
            return "sqlite"
        logger.warning(
            "Invalid api-docs.db at %s, checking for BMP fallback",
            api_docs_db,
        )

    doc_data_dir = _doc_data_dir(workspace_path)
    if doc_data_dir.exists():
        bmp_files = list(doc_data_dir.glob("**/*.bmp"))
        if bmp_files:
            return "bmp"

    return "none"


def _extract_package(
    lean_root: Path, package_name: str, known_names: Collection[str] = ()
) -> list[Declaration]:
    """Extract the declarations of one curated package workspace.

    Args:
        lean_root: Root directory containing the package workspaces.
        package_name: Registry name of the package (and its workspace).
        known_names: Names extracted from earlier packages, which a source
            package's signatures can refer to.

    Returns:
        The package's declarations, or an empty list if the workspace has no
        doc-gen4 output (or, for a source package, no fetched sources).
    """
    package_config = PACKAGE_REGISTRY[package_name]
    if package_config.extraction is ExtractionMethod.SOURCE:
        return extract_source_package(lean_root, package_config, known_names)
    workspace_path = lean_root / package_name
    docgen_format = _detect_docgen_format(workspace_path)

    if docgen_format == "none":
        logger.warning("No doc-gen4 output found for %s", package_name)
        return []

    # Build workspace-specific package cache to avoid version mismatches
    package_cache = build_package_cache(lean_root, package_name)
    logger.info(
        "Built package cache for %s with %d packages",
        package_name,
        len(package_cache),
    )

    if docgen_format == "sqlite":
        lean_version = read_lean_toolchain_version(workspace_path)
        logger.info("[%s] Using SQLite format (api-docs.db)", package_name)
        declarations = parse_declarations_from_sqlite(
            _api_docs_path(workspace_path),
            lean_root,
            package_cache,
            package_config.should_include_module,
            lean_version=lean_version,
        )
    else:
        bmp_files = sorted(_doc_data_dir(workspace_path).glob("**/*.bmp"))
        logger.info("[%s] Using BMP format (%d files)", package_name, len(bmp_files))
        declarations = parse_declarations_from_files(
            bmp_files, lean_root, package_cache, package_config.should_include_module
        )

    logger.info(
        "Extracted %d declarations from %s (prefixes: %s)",
        len(declarations),
        package_name,
        package_config.module_prefixes,
    )
    return declarations


def _log_names_taken(
    package_name: str, declarations: list[Declaration], known_names: Collection[str]
) -> None:
    """Log how many of a package's declarations an earlier package has.

    A declaration name is stored once. When two packages declare one name,
    one of them has it and the other's declaration is skipped where the rows
    are written (see ``lean_explore.extract.ownership``).

    Args:
        package_name: Registry name of the package just extracted.
        declarations: Its declarations.
        known_names: Names extracted from the packages before it.
    """
    taken = [row.name for row in declarations if row.name in known_names]
    if taken:
        logger.warning(
            "[%s] %d declarations skipped: another package already has the "
            "name (for example %s)",
            package_name,
            len(taken),
            ", ".join(taken[:3]),
        )


def _dependency_names(
    package_name: str, names_of: dict[str, list[str]]
) -> frozenset[str]:
    """Collect the names extracted from the packages a package depends on.

    Args:
        package_name: Registry name of the package.
        names_of: The names extracted from each package so far.

    Returns:
        The names of every package it depends on, directly or through
        another package.
    """
    found: set[str] = set()
    waiting = list(PACKAGE_REGISTRY[package_name].depends_on)
    names: set[str] = set()
    while waiting:
        name = waiting.pop()
        if name in found or name not in PACKAGE_REGISTRY:
            continue
        found.add(name)
        names.update(names_of.get(name, ()))
        waiting.extend(PACKAGE_REGISTRY[name].depends_on)
    return frozenset(names)


def _read_curated(
    lean_root: Path, package_names: Iterable[str]
) -> tuple[Extraction, dict[str, list[str]]]:
    """Read the curated packages, each with the names of those before it.

    Returns:
        What was read, and the names each package declares.
    """
    declarations: list[Declaration] = []
    limited: dict[str, str] = {}
    known_names: set[str] = set()
    names_of: dict[str, list[str]] = {}
    for package_name in package_names:
        read = _extract_package(lean_root, package_name, known_names)
        read, over_cap = limit_declarations(
            read, PACKAGE_REGISTRY[package_name].max_declarations
        )
        _note_limited(limited, package_name, ParsedPackage(read, over_cap))
        _log_names_taken(package_name, read, known_names)
        for declaration in read:
            declaration.package = package_name
        names_of[package_name] = [declaration.name for declaration in read]
        _warn_if_empty(lean_root, package_name, names_of[package_name])
        known_names.update(names_of[package_name])
        declarations.extend(read)

    # Filter out auto-generated 'to*' projections that share source with parent
    declarations, projection_count = filter_auto_generated_projections(declarations)
    if projection_count > 0:
        logger.info("Filtered %d auto-generated 'to*' projections", projection_count)
    return Extraction(declarations, limited=limited), names_of


def _warn_if_empty(lean_root: Path, package_name: str, names: Collection[str]) -> None:
    """Log that nothing was read from a package whose sources are there."""
    if not names and (source_directory(lean_root, package_name) / ".git").exists():
        logger.warning(
            "[%s] No declarations were read from its sources; check its include "
            "globs, module root and module prefixes",
            package_name,
        )


def _note_limited(
    limited: dict[str, str], package_name: str, read: ParsedPackage
) -> None:
    """Log and record that not every declaration of a package was taken."""
    parts = []
    if read.over_cap:
        parts.append(f"{read.over_cap} declarations over its cap")
    if read.too_long:
        parts.append(f"{read.too_long} declarations that are too long")
    if parts:
        limited[package_name] = " and ".join(parts)
        logger.warning("[%s] Left out %s", package_name, limited[package_name])


def _read_found(
    lean_root: Path,
    package_names: Iterable[str],
    extraction: Extraction,
    names_of: dict[str, list[str]],
) -> None:
    """Read the packages that a discovery tool found, each on its own.

    Nothing in one of them can end the run or change what is read from a
    package that does not depend on it.

    Args:
        lean_root: Root directory containing the package workspaces.
        package_names: The packages to read, dependencies first.
        extraction: What was read from the curated packages; added to.
        names_of: The names each curated package declares; added to.
    """
    taken = {declaration.name for declaration in extraction.declarations}
    for package_name in package_names:
        configuration = PACKAGE_REGISTRY[package_name]
        if not (source_directory(lean_root, package_name) / ".git").exists():
            logger.warning("No sources found for %s", package_name)
            continue
        missing = [n for n in configuration.depends_on if n in extraction.refused]
        try:
            if missing:
                raise ParseFailure(
                    "dependency-refused",
                    f"{', '.join(missing)}, which it depends on, was left out",
                )
            visible = _dependency_names(package_name, names_of)
            read = parse_in_child(lean_root, configuration, visible)
        except ParseFailure as error:
            logger.error("[%s] Left out: %s", package_name, error)
            extraction.refused[package_name] = str(error)
            continue
        _note_limited(extraction.limited, package_name, read)
        _log_names_taken(package_name, read.declarations, taken)
        for declaration in read.declarations:
            declaration.package = package_name
        names_of[package_name] = [row.name for row in read.declarations]
        _warn_if_empty(lean_root, package_name, names_of[package_name])
        taken.update(names_of[package_name])
        extraction.declarations.extend(read.declarations)


def extract_all_packages(
    lean_root: Path, packages: Collection[str] | None = None
) -> Extraction:
    """Extract declarations from every package workspace in dependency order.

    The curated packages are read first. The signatures of one can refer to
    the names of every curated package read before it, and to no other. A
    package that a discovery tool found can refer to the names of the
    packages it depends on alone, which are the ones it can import; a
    package without dependencies is then read without the names of the whole
    index being handed to the parser for it.

    Auto-generated projections are removed, by comparing the declarations of
    the curated packages with each other and those of a found package with
    its own: a copy of a file elsewhere does not make a definition a
    generated one.

    Args:
        lean_root: Root directory containing the package workspaces.
        packages: Registry names of the packages to extract; None for every
            registered package.

    Returns:
        What was extracted, and which found packages could not be read.

    Raises:
        FileNotFoundError: If no declarations were extracted from any package.
    """
    order = [
        name for name in get_extraction_order() if packages is None or name in packages
    ]
    curated = [name for name in order if PACKAGE_REGISTRY[name].curated]
    extraction, names_of = _read_curated(lean_root, curated)
    found = [name for name in order if not PACKAGE_REGISTRY[name].curated]
    _read_found(lean_root, found, extraction, names_of)
    if not extraction.declarations:
        raise FileNotFoundError("No declarations extracted from any package workspace")
    logger.info("Total declarations extracted: %d", len(extraction.declarations))
    return extraction


async def extract_declarations(engine: AsyncEngine, batch_size: int = 1000) -> None:
    """Extract all declarations from doc-gen4 data and load into database.

    Automatically detects whether each package uses the newer SQLite format
    (api-docs.db from doc-gen4 >= v4.29.0-rc2) or the legacy BMP JSON format.
    Package workspaces are read from ``lean/`` relative to the current
    working directory.

    Args:
        engine: SQLAlchemy async engine for database connection.
        batch_size: Number of declarations to insert per database transaction.

    Raises:
        FileNotFoundError: If no declarations were extracted from any package.
    """
    all_declarations = extract_all_packages(Path("lean")).declarations

    async with AsyncSession(engine) as session:
        inserted_count = await insert_declarations_batch(
            session, all_declarations, batch_size
        )

    skipped = len(all_declarations) - inserted_count
    logger.info(
        "Inserted %d new declarations into database (skipped %d duplicates)",
        inserted_count,
        skipped,
    )
