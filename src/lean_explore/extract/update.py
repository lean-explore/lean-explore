"""Update an extraction database in place from newly fetched sources.

Parsing normally starts a new extraction and leaves the earlier ones alone.
An update instead brings the latest extraction up to date: the packages are
parsed again and the stored rows are made to match, by declaration name.

- A declaration that is still there keeps its row, and so its id. Its source,
  link, docstring and dependencies are replaced when they differ.
- A new declaration is inserted and one that is gone is deleted, but only
  from packages that were parsed: a package whose sources are missing keeps
  its rows.
- A description stays when the fingerprint of what the model would be shown
  now is the one stored with it. Otherwise the description and its embedding
  are cleared, so the following steps make them again.

The commit of each package is recorded, and an update whose packages are all
at their recorded commits does nothing.
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from sqlalchemy import bindparam, delete, insert, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract._cache import chunked
from lean_explore.extract.docgen.parser import extract_all_packages
from lean_explore.extract.docgen.writer import declaration_values
from lean_explore.extract.informalize.prompt import PROMPT_VERSION
from lean_explore.extract.informalize.targets import (
    DECLARATION_COLUMNS,
    load_targets,
)
from lean_explore.extract.packages.config import ExtractionMethod
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    package_of_module,
)
from lean_explore.extract.source.fetch import read_commit, source_directory
from lean_explore.extract.types import Declaration
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import (
    InformalizationInput,
    PackageVersion,
    StatementContext,
)

logger = logging.getLogger(__name__)

PROMPT_ENTRY = "(informalization prompt)"
"""Key under which the prompt version is recorded beside the package commits.

A new prompt version changes every fingerprint, so it has to bring about an
update even when no package has moved. No package can have this name.
"""

_DECLARATIONS = DBDeclaration.__table__
_CONTEXTS = StatementContext.__table__
_FINGERPRINTS = InformalizationInput.__table__
_VERSIONS = PackageVersion.__table__
"""The tables, for statements that run once per row of a list.

Such a statement is written against the table: the ORM would try to keep
loaded objects in step with it, which it cannot do for these.
"""

_EXTRACTED_COLUMNS = (
    DBDeclaration.module,
    DBDeclaration.docstring,
    DBDeclaration.source_text,
    DBDeclaration.source_link,
    DBDeclaration.dependencies,
)


@dataclass(frozen=True)
class UpdateSummary:
    """What an update changed.

    Attributes:
        skipped: Nothing was parsed, as every package is at its recorded commit.
        added: Declarations inserted.
        changed: Declarations whose extracted columns were replaced.
        removed: Declarations deleted.
        stale: Descriptions cleared because their inputs changed.
    """

    skipped: bool = False
    added: int = 0
    changed: int = 0
    removed: int = 0
    stale: int = 0


@dataclass
class _Changes:
    """The writes that make the stored rows match the parsed declarations."""

    added: list[Declaration]
    changed: list[dict[str, Any]]
    removed: list[str]
    kept_as_stored: set[str]
    """Names whose stored row belongs to a package that was not parsed."""


def current_versions(lean_root: Path) -> dict[str, str]:
    """Read what the next update would be made from.

    Args:
        lean_root: Root directory containing the package workspaces.

    Returns:
        The commit of every source package whose sources are fetched, by
        registry name, and the prompt version under ``PROMPT_ENTRY``.
    """
    versions = {PROMPT_ENTRY: PROMPT_VERSION}
    for name, configuration in PACKAGE_REGISTRY.items():
        directory = source_directory(lean_root, name)
        if (
            configuration.extraction is ExtractionMethod.SOURCE
            and (directory / ".git").exists()
        ):
            versions[name] = read_commit(directory)
    return versions


def _all_versioned(versions: dict[str, str]) -> bool:
    """Whether a commit is known for every package that could be extracted.

    A package read from doc-gen4 output has no recorded commit, so with one
    in the registry an update can never be skipped.
    """
    return all(
        configuration.extraction is ExtractionMethod.SOURCE
        for configuration in PACKAGE_REGISTRY.values()
    ) and any(name != PROMPT_ENTRY for name in versions)


async def _stored_versions(session: AsyncSession) -> dict[str, str]:
    """Load the versions the last update recorded."""
    result = await session.execute(
        select(PackageVersion.package, PackageVersion.commit)
    )
    return {package: commit for package, commit in result}


def _first_by_name(declarations: Iterable[Declaration]) -> dict[str, Declaration]:
    """Key the declarations by name; a name declared twice keeps the first."""
    by_name: dict[str, Declaration] = {}
    for declaration in declarations:
        by_name.setdefault(declaration.name, declaration)
    return by_name


async def _compare(session: AsyncSession, parsed: dict[str, Declaration]) -> _Changes:
    """Compare the stored rows with the parsed declarations.

    The stored rows are read one at a time, so their sources are never all
    in memory.
    """
    package = cache(package_of_module)
    present = {package(declaration.module) for declaration in parsed.values()}
    changes = _Changes([], [], [], set())
    seen: set[str] = set()
    rows = await session.stream(
        select(DBDeclaration.id, DBDeclaration.name, *_EXTRACTED_COLUMNS)
    )
    async for identifier, name, *stored in rows:
        seen.add(name)
        if package(stored[0]) not in present:
            changes.kept_as_stored.add(name)
        elif name not in parsed:
            changes.removed.append(name)
        else:
            values = declaration_values(parsed[name])
            if [values[column.key] for column in _EXTRACTED_COLUMNS] != stored:
                changes.changed.append({"row_id": identifier, **values})
    changes.added = [
        declaration for name, declaration in parsed.items() if name not in seen
    ]
    return changes


async def _execute_many(
    session: AsyncSession, statement: Any, rows: Sequence[dict[str, Any]]
) -> None:
    """Run a statement once per row, a batch at a time."""
    for batch in chunked(rows, 1000):
        await session.execute(statement, list(batch))


async def _write_rows(session: AsyncSession, changes: _Changes) -> None:
    """Insert, replace and delete the declaration rows."""
    await _execute_many(
        session,
        insert(_DECLARATIONS),
        [declaration_values(declaration) for declaration in changes.added],
    )
    replace = update(_DECLARATIONS).where(_DECLARATIONS.c.id == bindparam("row_id"))
    await _execute_many(
        session,
        replace.values(
            {column.key: bindparam(column.key) for column in _EXTRACTED_COLUMNS}
        ),
        [{k: v for k, v in row.items() if k != "name"} for row in changes.changed],
    )
    gone = [{"gone": name} for name in changes.removed]
    for table in (_DECLARATIONS, _CONTEXTS, _FINGERPRINTS):
        await _execute_many(
            session, delete(table).where(table.c.name == bindparam("gone")), gone
        )


async def _write_contexts(
    session: AsyncSession, parsed: dict[str, Declaration], kept_as_stored: set[str]
) -> None:
    """Make the stored statement contexts match the parsed declarations."""
    result = await session.execute(
        select(StatementContext.name, StatementContext.context, StatementContext.note)
    )
    stored = {name: (context, note) for name, context, note in result}
    replaced, gone = [], []
    for name, declaration in parsed.items():
        if name in kept_as_stored:
            continue
        wanted = (declaration.statement_context, declaration.statement_note)
        if not declaration.statement_context:
            if name in stored:
                gone.append({"gone": name})
        elif stored.get(name) != wanted:
            replaced.append({"name": name, "context": wanted[0], "note": wanted[1]})
    upsert = sqlite_insert(_CONTEXTS)
    await _execute_many(
        session,
        upsert.on_conflict_do_update(
            index_elements=["name"],
            set_={"context": upsert.excluded.context, "note": upsert.excluded.note},
        ),
        replaced,
    )
    await _execute_many(
        session,
        delete(_CONTEXTS).where(_CONTEXTS.c.name == bindparam("gone")),
        gone,
    )


async def _clear_stale_descriptions(session: AsyncSession) -> int:
    """Clear each description whose inputs are not the ones it was made from.

    A description without a stored fingerprint was made before fingerprints
    were recorded; what it was made from is unknown, so it is cleared too.

    Returns:
        Number of descriptions cleared.
    """
    result = await session.execute(
        select(*DECLARATION_COLUMNS).where(DBDeclaration.informalization.isnot(None))
    )
    targets = await load_targets(session, [tuple(row) for row in result])  # type: ignore[misc]
    result = await session.execute(
        select(InformalizationInput.name, InformalizationInput.fingerprint)
    )
    fingerprints = {name: fingerprint for name, fingerprint in result}
    stale = [
        target
        for target in targets
        if fingerprints.get(target.name) != target.fingerprint
    ]
    await _execute_many(
        session,
        update(_DECLARATIONS)
        .where(_DECLARATIONS.c.id == bindparam("row_id"))
        .values(informalization=None, informalization_embedding=None),
        [{"row_id": target.id} for target in stale],
    )
    await _execute_many(
        session,
        delete(_FINGERPRINTS).where(_FINGERPRINTS.c.name == bindparam("gone")),
        [{"gone": target.name} for target in stale],
    )
    return len(stale)


async def _record_versions(session: AsyncSession, versions: dict[str, str]) -> None:
    """Replace the recorded versions with those just extracted."""
    await session.execute(delete(_VERSIONS))
    await session.execute(
        insert(_VERSIONS),
        [{"package": name, "commit": commit} for name, commit in versions.items()],
    )


async def update_declarations(
    engine: AsyncEngine, lean_root: Path = Path("lean")
) -> UpdateSummary:
    """Bring the database's declarations up to date with the fetched sources.

    Everything is written in one transaction, so an update that fails leaves
    the database as it was.

    Args:
        engine: SQLAlchemy async engine of the extraction database.
        lean_root: Root directory containing the package workspaces.

    Returns:
        What the update changed.

    Raises:
        FileNotFoundError: If no declarations were extracted from any package.
    """
    versions = current_versions(lean_root)
    async with AsyncSession(engine) as session:
        recorded = await _stored_versions(session)
    if recorded == versions and _all_versioned(versions):
        logger.info("Every package is at its recorded commit; nothing to update")
        return UpdateSummary(skipped=True)

    parsed = _first_by_name(extract_all_packages(lean_root))
    async with AsyncSession(engine) as session, session.begin():
        changes = await _compare(session, parsed)
        await _write_rows(session, changes)
        await _write_contexts(session, parsed, changes.kept_as_stored)
        stale = await _clear_stale_descriptions(session)
        await _record_versions(session, versions)
    summary = UpdateSummary(
        added=len(changes.added),
        changed=len(changes.changed),
        removed=len(changes.removed),
        stale=stale,
    )
    logger.info(
        "Update: %d added, %d changed, %d removed, %d descriptions cleared",
        summary.added,
        summary.changed,
        summary.removed,
        summary.stale,
    )
    return summary
