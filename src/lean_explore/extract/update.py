"""Update an extraction database in place from newly fetched sources.

Parsing normally starts a new extraction and leaves the earlier ones alone.
An update instead brings the latest extraction up to date: the packages are
parsed again and the stored rows are made to match, by declaration name.

- A declaration that is still there keeps its row, and so its id. Its source,
  link, docstring and dependencies are replaced when they differ.
- A new declaration is inserted with an id that no declaration has had, and
  one that is gone is deleted, but only from packages that were parsed: a
  package whose sources are missing keeps its rows. Which package a row
  belongs to is recorded with it (see ``lean_explore.extract.ownership``).
- A package whose checkout cannot be trusted stops the update if somebody
  curated it, and is left out on its own if a discovery tool found it (see
  ``lean_explore.extract.update_sources``).
- The rows of a package that is no longer in the registry stay, unless the
  caller asks for them to be removed and they are few enough.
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
from collections import Counter
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract.docgen.parser import extract_all_packages
from lean_explore.extract.docgen.writer import declaration_values
from lean_explore.extract.ownership import (
    choose_declarations,
    load_owners,
    package_by_prefix,
    package_of,
    record_owners,
)
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.prune import (
    Prune,
    remove_unregistered_clones,
    to_prune,
    unregistered_count,
)
from lean_explore.extract.search_indices import (
    INDEX_FILES,
    TEXT_INDEX,
    remove_search_indices,
    remove_text_index,
)
from lean_explore.extract.staleness import clear_stale_descriptions, pages
from lean_explore.extract.types import Declaration
from lean_explore.extract.update_rows import (
    EXTRACTED_COLUMNS,
    NEXT_ID_KEY,
    insert_rows,
    next_id,
    record_state,
    stored_state,
    write_contexts,
    write_rows,
)
from lean_explore.extract.update_sources import (
    UpdateRefusedError,
    check_dependencies,
    refuse_empty,
    refuse_incomplete,
    refuse_without_dependencies,
)
from lean_explore.extract.versions import (
    all_versioned,
    commits,
    current_versions,
    incomplete_checkouts,
)
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import DeclarationPackage

logger = logging.getLogger(__name__)

__all__ = [
    "INDEX_FILES",
    "NEXT_ID_KEY",
    "TEXT_INDEX",
    "Prune",
    "UpdateRefusedError",
    "UpdateSummary",
    "remove_search_indices",
    "remove_text_index",
    "update_declarations",
]


@dataclass(frozen=True)
class UpdateSummary:
    """What an update changed.

    Attributes:
        skipped: Nothing was parsed, as every package is at its recorded commit.
        added: Declarations inserted.
        changed: Declarations whose extracted columns were replaced.
        reindexed: Those of them whose module, docstring, source or
            dependencies changed, which the text index reads.
        removed: Declarations deleted because their package no longer
            declares them.
        stale: Descriptions cleared because their inputs changed.
        pruned: Declarations deleted because their package is no longer in
            the registry.
        orphaned: Declarations of packages no longer in the registry that
            were kept.
        refused: The packages left out of the update, each with the reason.
    """

    skipped: bool = False
    added: int = 0
    changed: int = 0
    reindexed: int = 0
    removed: int = 0
    stale: int = 0
    pruned: int = 0
    orphaned: int = 0
    refused: tuple[tuple[str, str], ...] = ()

    @property
    def outdates_indices(self) -> bool:
        """Whether the search indices no longer match the database."""
        return bool(self.added or self.removed or self.stale or self.pruned)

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


def _references(dependencies: str | None) -> list[str]:
    """Return the declarations a stored dependency list names, in its order.

    The order is that of first use in the statement, so it tells two
    notations that swapped meanings from two that did not.
    """
    return json.loads(dependencies) if dependencies else []


async def _compare(
    session: AsyncSession,
    parsed: dict[str, Declaration],
    present: Collection[str],
    owners: dict[str, str],
    by_prefix: Callable[[str], str | None],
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
        owners: The recorded package of each stored declaration, by name.
        by_prefix: Finds the package of a row that has none recorded.
    """
    changes = _Changes()
    seen: set[str] = set()
    rows = select(DBDeclaration.id, DBDeclaration.name, *EXTRACTED_COLUMNS)
    async for identifier, name, *stored in pages(session, rows):
        seen.add(name)
        if name not in parsed:
            if (owners.get(name) or by_prefix(stored[0])) in present:
                changes.removed.append(name)
            continue
        values = declaration_values(parsed[name])
        new = [values[column.key] for column in EXTRACTED_COLUMNS]
        if new != stored:
            changes.changed.append({"row_id": identifier, **values})
            changes.reindexed += any(
                column is not DBDeclaration.source_link and value != old
                for column, value, old in zip(EXTRACTED_COLUMNS, new, stored)
            )
            if _references(values["dependencies"]) != _references(stored[-1]):
                changes.rebound.add(name)
    changes.added = [
        declaration for name, declaration in parsed.items() if name not in seen
    ]
    return changes


async def _packages_stored(
    session: AsyncSession,
    owners: dict[str, str],
    by_prefix: Callable[[str], str | None],
) -> set[str | None]:
    """Return the packages that have stored declarations."""
    unrecorded = select(DBDeclaration.module).where(
        DBDeclaration.name.notin_(select(DeclarationPackage.name))
    )
    modules = await session.execute(unrecorded.distinct())
    return set(owners.values()) | {by_prefix(module) for (module,) in modules}


def _present_packages(
    readable: Collection[str],
    declarations: list[Declaration],
    by_prefix: Callable[[str], str | None],
) -> tuple[set[str], Counter[str | None]]:
    """Return the packages the parse speaks for, and what was read from each.

    The packages are those with readable sources and any other package that
    declarations were extracted from. The declarations are counted as they
    were read, before a name that two packages declare is given to one.
    """
    read_from = Counter(package_of(row, by_prefix) for row in declarations)
    present = set(readable)
    present.update(name for name in read_from if name)
    return present, read_from


async def _apply(
    session: AsyncSession,
    declarations: list[Declaration],
    versions: dict[str, str],
    state: dict[str, str],
    refused: dict[str, str],
    prune: Prune,
) -> UpdateSummary:
    """Write an update inside the caller's transaction."""
    by_prefix = package_by_prefix()
    owners = await load_owners(session)
    readable = [name for name in commits(versions) if name not in refused]
    present, read_from = _present_packages(readable, declarations, by_prefix)
    check_dependencies(present)
    stored_in = await _packages_stored(session, owners, by_prefix)
    refused.update(refuse_empty(present, stored_in, read_from))
    present.difference_update(refused)
    parsed = choose_declarations(declarations, owners)
    first_unused = await next_id(session, state)
    changes = await _compare(session, parsed, present, owners, by_prefix)
    pruned, orphaned = await to_prune(session, owners, parsed, prune)
    await write_rows(session, changes.changed, changes.removed + pruned)
    await insert_rows(session, changes.added, first_unused)
    await write_contexts(session, parsed)
    await record_owners(session, owners, parsed, changes.removed + pruned)
    stale = await clear_stale_descriptions(session, changes.rebound)
    unused = first_unused + len(changes.added)
    await record_state(session, versions | {NEXT_ID_KEY: str(unused)})
    return UpdateSummary(
        added=len(changes.added),
        changed=len(changes.changed),
        reindexed=changes.reindexed,
        removed=len(changes.removed),
        stale=stale,
        pruned=len(pruned),
        orphaned=orphaned,
        refused=tuple(sorted(refused.items())),
    )


async def _apply_without_parsing(
    session: AsyncSession, versions: dict[str, str], state: dict[str, str], prune: Prune
) -> UpdateSummary:
    """Check the stored descriptions, and prune, when no package has moved.

    Nothing is parsed: the declarations are at the commits they were read
    at. What a description is made from has changed when the prompt version
    is new, or when a declaration it quotes is pruned.
    """
    owners = await load_owners(session)
    pruned, orphaned = await to_prune(session, owners, {}, prune)
    await write_rows(session, [], pruned)
    await record_owners(session, owners, {}, pruned)
    stale = await clear_stale_descriptions(session)
    kept = {NEXT_ID_KEY: state[NEXT_ID_KEY]} if NEXT_ID_KEY in state else {}
    await record_state(session, versions | kept)
    return UpdateSummary(stale=stale, pruned=len(pruned), orphaned=orphaned)


def _refused_before_parsing(
    lean_root: Path, versions: dict[str, str]
) -> dict[str, str]:
    """Find the fetched packages that must not be read, and why.

    Raises:
        UpdateRefusedError: If the checkout of a curated package is not the
            whole of its commit.
    """
    fetched = commits(versions)
    refused = refuse_incomplete(incomplete_checkouts(lean_root, fetched))
    refuse_without_dependencies(fetched, refused)
    for name, reason in sorted(refused.items()):
        logger.error("[%s] Left out of the update: %s", name, reason)
    return refused


def _parse(lean_root: Path, refused: dict[str, str]) -> list[Declaration]:
    """Parse every registered package except those that must not be read."""
    if not refused:
        return extract_all_packages(lean_root)
    wanted = [name for name in PACKAGE_REGISTRY if name not in refused]
    return extract_all_packages(lean_root, wanted)


def _remove_outdated_indices(index_directory: Path, summary: UpdateSummary) -> None:
    """Remove the search indices that an update leaves out of date."""
    if summary.outdates_indices:
        remove_search_indices(index_directory)
    elif summary.outdates_text_index:
        remove_text_index(index_directory)


def _remove_clones_and_report(
    lean_root: Path, summary: UpdateSummary, prune: Prune
) -> None:
    """Deal with unregistered clones after a committed update, and log it.

    Clones are deleted only when pruning is on, no declaration of an
    unregistered package was kept and every registry file could be read.
    """
    permitted = prune.enabled and not summary.orphaned and not UNREAD_REGISTRY_FILES
    remove_unregistered_clones(lean_root, remove=permitted)
    logger.info(
        "Update: %d added, %d changed, %d removed, %d pruned, %d descriptions "
        "cleared, %d packages left out",
        summary.added,
        summary.changed,
        summary.removed,
        summary.pruned,
        summary.stale,
        len(summary.refused),
    )


async def _compare_versions(
    engine: AsyncEngine, versions: dict[str, str], prune: Prune
) -> tuple[dict[str, str], bool, bool]:
    """Compare what the database records with the fetched packages.

    Args:
        engine: SQLAlchemy async engine of the extraction database.
        versions: The versions of the fetched sources.
        prune: Whether unregistered packages are to be removed.

    Returns:
        The stored state, whether every package is at its recorded commit,
        and whether there is nothing at all for an update to do.
    """
    async with AsyncSession(engine) as session:
        state = await stored_state(session)
    recorded = {key: value for key, value in state.items() if key != NEXT_ID_KEY}
    unmoved = all_versioned(versions) and commits(recorded) == commits(versions)
    prunable = prune.enabled and await unregistered_count(engine)
    current = unmoved and recorded == versions and not prunable
    return state, unmoved, current


async def update_declarations(
    engine: AsyncEngine,
    lean_root: Path = Path("lean"),
    index_directory: Path | None = None,
    prune: Prune = Prune(),
    before_commit: Callable[[AsyncSession, UpdateSummary], Awaitable[None]]
    | None = None,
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
        prune: Whether to remove the declarations and clones of packages
            that are no longer in the registry.
        before_commit: Called with the session and the summary once everything
            is written and before it is committed. If it raises, nothing of the update
            is kept, no index is removed, and the error is passed on.

    Returns:
        What the update changed.

    Raises:
        FileNotFoundError: If no declarations were extracted from any package.
        UpdateRefusedError: If the fetched sources of a curated package are
            plainly incomplete.
    """
    versions = current_versions(lean_root)
    state, unmoved, current = await _compare_versions(engine, versions, prune)
    if current:
        logger.info("Every package is at its recorded commit; nothing to update")
        return UpdateSummary(skipped=True)

    refused = {} if unmoved else _refused_before_parsing(lean_root, versions)
    declarations = [] if unmoved else _parse(lean_root, refused)
    async with AsyncSession(engine) as session, session.begin():
        if unmoved:
            logger.info("No package has moved; checking the descriptions")
            summary = await _apply_without_parsing(session, versions, state, prune)
        else:
            summary = await _apply(
                session, declarations, versions, state, refused, prune
            )
        if before_commit is not None:
            await before_commit(session, summary)
        if index_directory is not None:
            _remove_outdated_indices(index_directory, summary)
    _remove_clones_and_report(lean_root, summary, prune)
    return summary
