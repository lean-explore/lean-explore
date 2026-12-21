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
clones. A registry that is wrong must not be taken for one that a package
was removed from, so nothing is removed

- when no registry file was named for the run, when fewer were named than
  for an earlier update of the database, or when one of them was missing,
  could not be read or had a malformed entry;
- before a package has been absent for some days, in every update since the
  first that missed it;
- when more than a set share of the index would go at once, or more than
  half of what the files after the first have contributed.

Without pruning, what would be removed is counted and logged.

A declaration stored before packages were recorded belongs to an
unregistered package only if no registered module prefix covers it, which
does not say that it is unwanted; such a row is never pruned.
"""

import json
import logging
import shutil
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.ownership import is_found, unregistered
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    REGISTRY_FILES,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.source.fetch import source_directory
from lean_explore.models import Declaration as DBDeclaration

logger = logging.getLogger(__name__)

DEFAULT_PRUNE_FRACTION = 0.05
"""Largest share of the stored declarations that one update may prune."""

DEFAULT_PRUNE_DAYS = 7.0
"""Days a package has to be absent from the registry before it is pruned."""

_FOUND_FRACTION = 0.5
"""Largest share of the declarations of found packages that one update may
prune, unless the caller allows a larger share of all of them."""

ABSENT_KEY = "(absent packages)"
"""State key of the packages with stored declarations that the registry does
not have: a JSON object from each name to the time it was first missed."""

FILES_KEY = "(registry files)"
"""State key of the most registry files that an update was run with."""


@dataclass(frozen=True)
class Prune:
    """Whether to remove what belongs to packages that left the registry.

    Attributes:
        enabled: Remove their declarations and their clones. Otherwise they
            are counted and kept.
        max_fraction: Largest share of the stored declarations to remove in
            one update. A registry that lost more than that is taken to be
            broken, and nothing is removed.
        after_days: How long a package has to be absent before it is
            removed.
    """

    enabled: bool = False
    max_fraction: float = DEFAULT_PRUNE_FRACTION
    after_days: float = DEFAULT_PRUNE_DAYS


def registry_doubt(state: Mapping[str, str]) -> str | None:
    """Say why the registry is no evidence that a package was removed.

    Args:
        state: What the last update of the database recorded.

    Returns:
        The reason, or None if every file was named and read in full.
    """
    if not REGISTRY_FILES:
        return "no registry file was named for this run"
    if UNREAD_REGISTRY_FILES:
        return f"{', '.join(UNREAD_REGISTRY_FILES)} could not be read in full"
    if len(REGISTRY_FILES) < int(state.get(FILES_KEY, 0)):
        return "an earlier update was run with more registry files"
    return None


def absent_packages(
    owners: Mapping[str, str], state: Mapping[str, str]
) -> dict[str, str]:
    """Tell since when each package with stored declarations has been absent.

    Args:
        owners: The recorded package of each stored declaration, by name.
        state: What the last update of the database recorded.

    Returns:
        For each such package that is not in the registry, the time at which
        an update first missed it. Empty when the registry is in doubt: the
        days are counted anew once it is not.
    """
    if registry_doubt(state):
        return {}
    before = json.loads(state.get(ABSENT_KEY, "{}"))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    absent = sorted(set(owners.values()).difference(PACKAGE_REGISTRY))
    return {name: before.get(name, now) for name in absent}


def prune_state(
    owners: Mapping[str, str], pruned: Collection[str], state: Mapping[str, str]
) -> dict[str, str]:
    """Return what an update records so that a later one can prune.

    Args:
        owners: The recorded package of each declaration, by name, as it was
            before the update.
        pruned: Names of the declarations the update pruned.
        state: What the last update of the database recorded.
    """
    files = max(len(REGISTRY_FILES), int(state.get(FILES_KEY, 0)))
    recorded = {FILES_KEY: str(files)} if files else {}
    gone = set(pruned)
    left = {name: package for name, package in owners.items() if name not in gone}
    absent = absent_packages(left, state)
    return recorded | ({ABSENT_KEY: json.dumps(absent)} if absent else {})


def due_packages(absent: Mapping[str, str], prune: Prune) -> set[str]:
    """Return the packages that have been absent for long enough to prune."""
    if not prune.enabled:
        return set()
    latest = datetime.now(timezone.utc) - timedelta(days=prune.after_days)
    return {
        name
        for name, since in absent.items()
        if datetime.fromisoformat(since) <= latest
    }


def _too_many(
    names: Collection[str], owners: Mapping[str, str], total: int, prune: Prune
) -> str | None:
    """Say why so many declarations are not pruned at once, if they are not."""
    if len(names) > prune.max_fraction * total:
        return f"{len(names)} of all {total} declarations would go"
    if len(REGISTRY_FILES) > 1:
        count = Counter(owners.values())
        found = sum(rows for name, rows in count.items() if is_found(name))
        going = sum(is_found(owners[name]) for name in names)
        if going > max(prune.max_fraction, _FOUND_FRACTION) * found:
            return f"{going} of the {found} declarations of found packages would go"
    return None


async def to_prune(
    session: AsyncSession,
    owners: Mapping[str, str],
    parsed: Collection[str],
    prune: Prune,
    absent: Mapping[str, str],
    state: Mapping[str, str],
) -> tuple[list[str], int]:
    """Decide which declarations of unregistered packages to delete.

    Args:
        session: Async database session.
        owners: The recorded package of each stored declaration, by name.
        parsed: Names of the declarations parsed now.
        prune: Whether to delete, and within which bounds.
        absent: The result of ``absent_packages``.
        state: What the last update of the database recorded.

    Returns:
        The names to delete, and how many such declarations are kept.
    """
    names = unregistered(owners, parsed)
    if not names:
        return [], 0
    kept = f"{len(names)} declarations of {len({owners[name] for name in names})} "
    kept += "packages that are no longer in the registry are kept"
    if not prune.enabled:
        logger.warning("%s; --prune-removed would remove them", kept)
        return [], len(names)
    doubt = registry_doubt(state)
    if doubt:
        logger.error("Not pruning, as %s; %s", doubt, kept)
        return [], len(names)
    due = due_packages(absent, prune)
    going = [name for name in names if owners[name] in due]
    total = (await session.execute(select(func.count(DBDeclaration.id)))).scalar() or 0
    too_many = _too_many(going, owners, total, prune)
    if too_many:
        logger.error("Not pruning, as %s at once; %s", too_many, kept)
        return [], len(names)
    logger.info(
        "Pruning %d declarations of %d packages; %d of packages absent for less "
        "than %g days are kept",
        len(going),
        len(due),
        len(names) - len(going),
        prune.after_days,
    )
    return going, len(names) - len(going)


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
        if clone.is_symlink() or (clone / ".git").is_file():
            continue  # A checkout of somebody's repository elsewhere.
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
