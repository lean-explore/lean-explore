"""Remove what belongs to packages that are no longer in the registry.

A package that is taken out of the registry keeps its stored declarations
and its clone: an update only speaks for the packages it reads. That is the
safe default, as a registry file that is cut short would otherwise take a
part of the index with it. It also means that nothing ever leaves the index
on its own, which a registry written by a discovery tool needs: a
repository that is deleted, or whose licence no longer permits indexing,
drops out of that file.

Pruning is therefore something the caller asks for. It removes the
declarations recorded for packages that are not registered, and their
clones, unless more than a set share of the index would go at once or a
registry file named for the run could not be read. Either is taken as a
sign that the registry is wrong, not the index. Without pruning, what would
be removed is counted and logged.

A declaration stored before packages were recorded belongs to an
unregistered package only if no registered module prefix covers it, which
does not say that it is unwanted; such a row is never pruned.
"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract.ownership import load_owners, unregistered
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.source.fetch import source_directory
from lean_explore.models import Declaration as DBDeclaration

logger = logging.getLogger(__name__)

DEFAULT_PRUNE_FRACTION = 0.05
"""Largest share of the stored declarations that one update may prune."""


@dataclass(frozen=True)
class Prune:
    """Whether to remove what belongs to packages that left the registry.

    Attributes:
        enabled: Remove their declarations and their clones. Otherwise they
            are counted and kept.
        max_fraction: Largest share of the stored declarations to remove in
            one update. A registry that lost more than that is taken to be
            broken, and nothing is removed.
    """

    enabled: bool = False
    max_fraction: float = DEFAULT_PRUNE_FRACTION


async def to_prune(
    session: AsyncSession, owners: dict[str, str], parsed: dict[str, Any], prune: Prune
) -> tuple[list[str], int]:
    """Decide which declarations of unregistered packages to delete.

    Returns:
        The names to delete, and how many such declarations are kept.
    """
    names = unregistered(owners, parsed)
    if not names:
        return [], 0
    packages = len({owners[name] for name in names})
    if not prune.enabled:
        logger.warning(
            "%d declarations of %d packages that are no longer in the registry "
            "are kept; --prune-removed would remove them",
            len(names),
            packages,
        )
        return [], len(names)
    total = (await session.execute(select(func.count(DBDeclaration.id)))).scalar() or 0
    if UNREAD_REGISTRY_FILES or len(names) > prune.max_fraction * total:
        logger.error(
            "Not pruning: %d of %d declarations (%d packages) are no longer in "
            "the registry, which is %s",
            len(names),
            total,
            packages,
            "incomplete, as a registry file could not be read"
            if UNREAD_REGISTRY_FILES
            else f"more than the share of {prune.max_fraction:g} allowed at once",
        )
        return [], len(names)
    logger.info("Pruning %d declarations of %d packages", len(names), packages)
    return names, 0


def remove_unregistered_clones(lean_root: Path, remove: bool) -> list[str]:
    """Find, and if asked remove, the clones of packages not in the registry.

    Only ``lean/<name>/source`` is removed, and ``lean/<name>`` with it when
    nothing else is in it, so a Lake workspace kept there stays.

    Args:
        lean_root: Root directory containing the package workspaces.
        remove: Remove the clones; otherwise only list them.

    Returns:
        Names of the packages whose clone was found.
    """
    found = []
    for directory in sorted(lean_root.iterdir()) if lean_root.is_dir() else []:
        clone = source_directory(lean_root, directory.name)
        if directory.name in PACKAGE_REGISTRY or not (clone / ".git").exists():
            continue
        found.append(directory.name)
        if remove:
            shutil.rmtree(clone)
            if not any(directory.iterdir()):
                directory.rmdir()
    if found:
        logger.info(
            "%s the clones of %d packages no longer in the registry",
            "Removed" if remove else "--prune-removed would remove",
            len(found),
        )
    return found


async def unregistered_count(engine: AsyncEngine) -> int:
    """Count the stored declarations of packages that left the registry."""
    async with AsyncSession(engine) as session, session.begin():
        return len(unregistered(await load_owners(session), {}))
