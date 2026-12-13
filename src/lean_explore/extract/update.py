"""Update an extraction database in place from newly fetched sources.

Parsing normally starts a new extraction and leaves the earlier ones alone.
An update instead brings the latest extraction up to date: the packages are
parsed again and the stored rows are made to match, by declaration name.

- A declaration that is still there keeps its row, and so its id. Its source,
  link, docstring and dependencies are replaced when they differ.
- A new declaration is inserted with an id that no declaration has had, and
  one that is gone is deleted, but only from packages that were parsed: a
  package whose sources are missing keeps its rows.
- A description stays while the statement it was made from, the definitions
  that were quoted for it and the declarations its statement refers to are
  unchanged. Otherwise the description and its embedding are cleared, so the
  following steps make them again.
- When declarations or descriptions came or went, the extraction's search
  indices no longer match the database and are removed.

The commit of each package is recorded, and an update whose packages are all
at their recorded commits parses nothing. If the prompt version is new, the
stored descriptions are still checked against it.
"""

import json
import logging
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, cast

from sqlalchemy import Table, bindparam, delete, func, insert, select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract._cache import chunked
from lean_explore.extract.docgen.parser import extract_all_packages
from lean_explore.extract.docgen.writer import declaration_values
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    package_of_module,
)
from lean_explore.extract.staleness import clear_stale_descriptions, pages
from lean_explore.extract.types import Declaration
from lean_explore.extract.versions import (
    PROMPT_KEY,
    all_versioned,
    commits,
    current_versions,
    incomplete_checkouts,
)
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import (
    ExtractionState,
    InformalizationInput,
    StatementContext,
)

logger = logging.getLogger(__name__)

NEXT_ID_KEY = "(next declaration id)"
"""State key of the smallest id that no declaration has had.

SQLite gives a new row the largest id in the table plus one, which is the id
of the last row again once that row has been deleted. An id identifies a
declaration to everything outside the database, so it must not come back
for another one.
"""

INDEX_FILES = (
    "informalization_faiss.index",
    "informalization_faiss_ids_map.json",
    "bm25_ids_map.json",
    "bm25_name_raw",
    "bm25_name_spaced",
    "text_index",
    "embedding_view",
)
"""The search indices of an extraction, which refer to declarations by id."""

TEXT_INDEX = "text_index"
"""The index that also reads sources, docstrings, modules and dependencies."""

EMBEDDING_VIEW = "embedding_view"
"""The optional additional embedding view, outdated whenever the text index is."""

_DECLARATIONS = cast(Table, DBDeclaration.__table__)
_CONTEXTS = cast(Table, StatementContext.__table__)
_FINGERPRINTS = cast(Table, InformalizationInput.__table__)
_STATE = cast(Table, ExtractionState.__table__)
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
        reindexed: Those of them whose module, docstring, source or
            dependencies changed, which the text index reads.
        removed: Declarations deleted.
        stale: Descriptions cleared because their inputs changed.
    """

    skipped: bool = False
    added: int = 0
    changed: int = 0
    reindexed: int = 0
    removed: int = 0
    stale: int = 0

    @property
    def outdates_indices(self) -> bool:
        """Whether the search indices no longer match the database."""
        return bool(self.added or self.removed or self.stale)

    @property
    def outdates_text_index(self) -> bool:
        """Whether the text index no longer matches the database.

        It reads each declaration's source, docstring, module and
        dependencies, so it is outdated by a change that leaves the other
        indices valid, such as a new proof under an unchanged statement.
        """
        return self.outdates_indices or bool(self.reindexed)


@dataclass
class _Changes:
    """The writes that make the stored rows match the parsed declarations."""

    added: list[Declaration] = field(default_factory=list)
    changed: list[dict[str, Any]] = field(default_factory=list)
    reindexed: int = 0
    """Changed rows that differ in more than their source link."""
    removed: list[str] = field(default_factory=list)
    rebound: set[str] = field(default_factory=set)
    """Names whose statement now refers to other declarations than before."""


async def _stored_state(session: AsyncSession) -> dict[str, str]:
    """Load what the last update recorded."""
    result = await session.execute(select(ExtractionState.key, ExtractionState.value))
    return {key: value for key, value in result}


def _first_by_name(declarations: Iterable[Declaration]) -> dict[str, Declaration]:
    """Key the declarations by name; a name declared twice keeps the first."""
    by_name: dict[str, Declaration] = {}
    for declaration in declarations:
        by_name.setdefault(declaration.name, declaration)
    return by_name


def _references(dependencies: str | None) -> list[str]:
    """Return the declarations a stored dependency list names, in its order.

    The order is that of first use in the statement, so it tells two
    notations that swapped meanings from two that did not.
    """
    return json.loads(dependencies) if dependencies else []


async def _compare(
    session: AsyncSession, parsed: dict[str, Declaration], present: set[str]
) -> _Changes:
    """Compare the stored rows with the parsed declarations.

    A stored row is matched by name wherever the name is now declared. A row
    that matches nothing is deleted if its package was parsed and kept if it
    was not. The stored rows are read a page at a time, so their sources are
    never all in memory.

    Args:
        session: Async database session.
        parsed: The parsed declarations, by name.
        present: Registry names of the packages that were parsed.
    """
    package = cache(package_of_module)
    changes = _Changes()
    seen: set[str] = set()
    rows = select(DBDeclaration.id, DBDeclaration.name, *_EXTRACTED_COLUMNS)
    async for identifier, name, *stored in pages(session, rows):
        seen.add(name)
        if name not in parsed:
            if package(stored[0]) in present:
                changes.removed.append(name)
            continue
        values = declaration_values(parsed[name])
        new = [values[column.key] for column in _EXTRACTED_COLUMNS]
        if new != stored:
            changes.changed.append({"row_id": identifier, **values})
            changes.reindexed += any(
                column is not DBDeclaration.source_link and value != old
                for column, value, old in zip(_EXTRACTED_COLUMNS, new, stored)
            )
            if _references(values["dependencies"]) != _references(stored[-1]):
                changes.rebound.add(name)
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


async def _next_id(session: AsyncSession, state: dict[str, str]) -> int:
    """Return the smallest id that no declaration has had.

    It is read before anything is deleted: the recorded value covers the
    rows that earlier updates deleted, and the largest id in the table
    covers those this update is about to.
    """
    largest = (await session.execute(select(func.max(DBDeclaration.id)))).scalar()
    return max(int(state.get(NEXT_ID_KEY, 0)), (largest or 0) + 1)


async def _insert_rows(
    session: AsyncSession, added: list[Declaration], next_id: int
) -> None:
    """Insert the new declarations with the ids from ``next_id`` on."""
    await _execute_many(
        session,
        insert(_DECLARATIONS),
        [
            {"id": next_id + offset, **declaration_values(declaration)}
            for offset, declaration in enumerate(added)
        ],
    )


async def _write_rows(session: AsyncSession, changes: _Changes) -> None:
    """Replace the changed declaration rows and delete those that are gone."""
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
    session: AsyncSession, parsed: dict[str, Declaration]
) -> None:
    """Make the stored statement contexts match the parsed declarations."""
    result = await session.execute(
        select(StatementContext.name, StatementContext.context, StatementContext.note)
    )
    stored = {name: (context, note) for name, context, note in result}
    replaced, gone = [], []
    for name, declaration in parsed.items():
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


async def _record_state(session: AsyncSession, state: dict[str, str]) -> None:
    """Replace the recorded state with that of this update."""
    await session.execute(delete(_STATE))
    await session.execute(
        insert(_STATE),
        [{"key": key, "value": value} for key, value in state.items()],
    )


def remove_search_indices(directory: Path) -> None:
    """Remove an extraction's search indices.

    Search only uses an extraction that has all of them, so until they are
    built again it falls back to an earlier extraction instead of looking up
    ids that the database no longer has.

    Args:
        directory: Directory of the extraction.
    """
    for name in INDEX_FILES:
        path = directory / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    logger.info("Removed the search indices of %s; run --index to rebuild", directory)


def remove_text_index(directory: Path) -> None:
    """Remove an extraction's text index, leaving its other indices.

    The tree search styles then fall back until it is built again.

    Args:
        directory: Directory of the extraction.
    """
    for name in (TEXT_INDEX, EMBEDDING_VIEW):
        path = directory / name
        if path.is_dir():
            shutil.rmtree(path)
            logger.info("Removed the %s of %s; run --index to rebuild", name, directory)


class UpdateRefusedError(RuntimeError):
    """The fetched sources cannot be what the database should be made to match."""


def _present_packages(
    versions: dict[str, str], parsed: dict[str, Declaration]
) -> set[str]:
    """Return the packages whose stored rows the parse speaks for.

    Those are the packages with fetched sources and any other package that
    declarations were extracted from.
    """
    package = cache(package_of_module)
    present = {name for name in versions if name != PROMPT_KEY}
    present.update(
        name for declaration in parsed.values() if (name := package(declaration.module))
    )
    return present


async def _check_sources(
    session: AsyncSession, present: set[str], parsed: dict[str, Declaration]
) -> None:
    """Refuse an update from sources that are plainly incomplete.

    Raises:
        UpdateRefusedError: If a package was read without one that it
            depends on, so that its references to that package could not be
            resolved; or if a package that has stored declarations was read
            to none at all, as a checkout with its source directory missing
            is. Deleting a package's every row is not something to do on
            that evidence.
    """
    for name in sorted(present):
        missing = [
            dependency
            for dependency in PACKAGE_REGISTRY[name].depends_on
            if dependency in PACKAGE_REGISTRY and dependency not in present
        ]
        if missing:
            raise UpdateRefusedError(
                f"The sources of {', '.join(missing)}, which {name} depends on, "
                "are not fetched; fetch them before updating"
            )
    package = cache(package_of_module)
    parsed_from = {package(declaration.module) for declaration in parsed.values()}
    modules = await session.execute(select(DBDeclaration.module).distinct())
    stored_in = {package(module) for (module,) in modules}
    empty = sorted((present & stored_in) - parsed_from)
    if empty:
        raise UpdateRefusedError(
            f"No declarations were read from {', '.join(empty)}, which the "
            "database has declarations of; check that the checkout is complete"
        )


async def _apply(
    session: AsyncSession,
    parsed: dict[str, Declaration],
    versions: dict[str, str],
    state: dict[str, str],
) -> UpdateSummary:
    """Write an update inside the caller's transaction."""
    present = _present_packages(versions, parsed)
    await _check_sources(session, present, parsed)
    next_id = await _next_id(session, state)
    changes = await _compare(session, parsed, present)
    await _write_rows(session, changes)
    await _insert_rows(session, changes.added, next_id)
    await _write_contexts(session, parsed)
    stale = await clear_stale_descriptions(session, changes.rebound)
    unused = next_id + len(changes.added)
    await _record_state(session, versions | {NEXT_ID_KEY: str(unused)})
    return UpdateSummary(
        added=len(changes.added),
        changed=len(changes.changed),
        reindexed=changes.reindexed,
        removed=len(changes.removed),
        stale=stale,
    )


async def _apply_prompt_change(
    session: AsyncSession, versions: dict[str, str], state: dict[str, str]
) -> UpdateSummary:
    """Check the stored descriptions against a new prompt version.

    Nothing is parsed: the declarations are at the commits they were read
    at, and only what a description is made from has changed.
    """
    stale = await clear_stale_descriptions(session)
    kept = {NEXT_ID_KEY: state[NEXT_ID_KEY]} if NEXT_ID_KEY in state else {}
    await _record_state(session, versions | kept)
    return UpdateSummary(stale=stale)


async def update_declarations(
    engine: AsyncEngine,
    lean_root: Path = Path("lean"),
    index_directory: Path | None = None,
) -> UpdateSummary:
    """Bring the database's declarations up to date with the fetched sources.

    Everything is written in one transaction, so an update that fails leaves
    the database as it was. The caller holds the sources against other runs
    (see ``lean_explore.extract.lock``), so that the commits read here are
    the ones that are parsed.

    Args:
        engine: SQLAlchemy async engine of the extraction database.
        lean_root: Root directory containing the package workspaces.
        index_directory: Directory of the extraction's search indices, which
            are removed when the update leaves them out of date. They are
            removed before the update is committed: an update that then
            fails leaves no indices, never indices for another database.

    Returns:
        What the update changed.

    Raises:
        FileNotFoundError: If no declarations were extracted from any package.
        UpdateRefusedError: If the fetched sources are plainly incomplete.
    """
    versions = current_versions(lean_root)
    incomplete = incomplete_checkouts(lean_root, commits(versions))
    if incomplete:
        raise UpdateRefusedError(
            f"The checkout of {', '.join(incomplete)} is sparse or has missing "
            "or modified files, so it is not what its commit holds; fetch it again"
        )
    async with AsyncSession(engine) as session:
        state = await _stored_state(session)
    recorded = {key: value for key, value in state.items() if key != NEXT_ID_KEY}
    unmoved = all_versioned(versions) and commits(recorded) == commits(versions)
    if unmoved and recorded == versions:
        logger.info("Every package is at its recorded commit; nothing to update")
        return UpdateSummary(skipped=True)

    parsed = {} if unmoved else _first_by_name(extract_all_packages(lean_root))
    async with AsyncSession(engine) as session, session.begin():
        if unmoved:
            logger.info("Only the prompt version is new; checking the descriptions")
            summary = await _apply_prompt_change(session, versions, state)
        else:
            summary = await _apply(session, parsed, versions, state)
        if index_directory is not None:
            if summary.outdates_indices:
                remove_search_indices(index_directory)
            elif summary.outdates_text_index:
                remove_text_index(index_directory)
    logger.info(
        "Update: %d added, %d changed, %d removed, %d descriptions cleared",
        summary.added,
        summary.changed,
        summary.removed,
        summary.stale,
    )
    return summary
