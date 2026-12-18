"""Keep index versions side by side and switch between them atomically.

An index root holds::

    versions/<version>/   one directory per version, never changed once there
    current -> versions/<version>
    previous -> versions/<version>
    staging/<version>/    a version being completed

A version is completed in ``staging``, moved into ``versions`` with a rename,
and made live by replacing the ``current`` link with a rename, which readers
see happen all at once. ``previous`` names the version that was live before,
which is where a rollback goes. Old versions are pruned, but never the
``current`` or ``previous`` one.
"""

import logging
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

VERSIONS_DIRECTORY = "versions"
STAGING_DIRECTORY = "staging"
CURRENT_LINK = "current"
PREVIOUS_LINK = "previous"

VERSION_PATTERN = re.compile(r"\d{8}_\d{6}")
"""Version names are UTC timestamps, as extraction directories always were."""


@dataclass(frozen=True)
class Switch:
    """A change of the live version.

    Attributes:
        before: The version that was live, if any.
        after: The version that is live now.
    """

    before: str | None
    after: str


def new_version_name(now: datetime | None = None) -> str:
    """Return the version name for a build that starts now (UTC)."""
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")


def _linked_version(root: Path, link: str) -> str | None:
    """Return the version a link of the index root points to, if any."""
    path = root / link
    if not path.is_symlink():
        return None
    return Path(os.readlink(path)).name


def current_version(root: Path) -> str | None:
    """Return the live version of an index root, or None before the first."""
    return _linked_version(root, CURRENT_LINK)


def previous_version(root: Path) -> str | None:
    """Return the version that was live before the current one, if any."""
    return _linked_version(root, PREVIOUS_LINK)


def version_directory(root: Path, version: str) -> Path:
    """Return the directory of a published version."""
    return root / VERSIONS_DIRECTORY / version


def list_versions(root: Path) -> list[str]:
    """Return the published versions of an index root, oldest first."""
    directory = root / VERSIONS_DIRECTORY
    if not directory.is_dir():
        return []
    return sorted(
        entry.name
        for entry in directory.iterdir()
        if entry.is_dir() and VERSION_PATTERN.fullmatch(entry.name)
    )


def point(root: Path, link: str, version: str) -> None:
    """Make a link of the index root point to a version, atomically.

    A new link is made under a temporary name and renamed over the old one.
    The target is relative, so the whole root can be moved.

    Args:
        root: The index root.
        link: ``current`` or ``previous``.
        version: A published version.

    Raises:
        FileNotFoundError: If the version is not published.
    """
    if not version_directory(root, version).is_dir():
        raise FileNotFoundError(
            f"Version {version} is not in {root / VERSIONS_DIRECTORY}"
        )
    temporary = root / f".{link}.new"
    if temporary.is_symlink() or temporary.exists():
        temporary.unlink()
    os.symlink(Path(VERSIONS_DIRECTORY) / version, temporary)
    os.replace(temporary, root / link)


def publish(root: Path, staged: Path) -> Switch:
    """Move a completed version into place and make it live.

    Args:
        root: The index root.
        staged: The completed version directory, named after the version and
            on the same file system as the root.

    Returns:
        The switch that was made.

    Raises:
        FileExistsError: If the version is already published.
    """
    version = staged.name
    destination = version_directory(root, version)
    if destination.exists():
        raise FileExistsError(f"Version {version} is already published")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staged, destination)
    before = current_version(root)
    if before is not None:
        point(root, PREVIOUS_LINK, before)
    point(root, CURRENT_LINK, version)
    logger.info("Live version is now %s (was %s)", version, before)
    return Switch(before, version)


def rollback(root: Path, version: str | None = None) -> Switch:
    """Make an earlier version live again.

    Args:
        root: The index root.
        version: The version to return to; defaults to ``previous``.

    Returns:
        The switch that was made. The version that was live becomes
        ``previous``, so a second rollback undoes the first.

    Raises:
        ValueError: If no version is given and there is no ``previous``.
    """
    target = version or previous_version(root)
    if target is None:
        raise ValueError("There is no previous version to roll back to")
    before = current_version(root)
    point(root, CURRENT_LINK, target)
    if before is not None and before != target:
        point(root, PREVIOUS_LINK, before)
    logger.warning("Rolled back from %s to %s", before, target)
    return Switch(before, target)


def undo_publish(root: Path, switch: Switch, previous: str | None) -> None:
    """Undo a publication whose version the backend failed on.

    The links go back to where they were and the failed version is deleted,
    so that it can be published again from the incoming copy.

    Args:
        root: The index root.
        switch: The switch that ``publish`` made.
        previous: The ``previous`` version before that switch, if any.
    """
    if switch.before is None:
        (root / CURRENT_LINK).unlink(missing_ok=True)
    else:
        point(root, CURRENT_LINK, switch.before)
    if previous is None:
        (root / PREVIOUS_LINK).unlink(missing_ok=True)
    else:
        point(root, PREVIOUS_LINK, previous)
    shutil.rmtree(version_directory(root, switch.after))
    logger.warning(
        "Withdrew version %s; live version is %s", switch.after, switch.before
    )


def prune(root: Path, keep: int) -> list[str]:
    """Delete the oldest versions beyond the newest ``keep``.

    The ``current`` and ``previous`` versions are always kept.

    Args:
        root: The index root.
        keep: How many of the newest versions to keep, at least one.

    Returns:
        The versions deleted.
    """
    protected = {current_version(root), previous_version(root)}
    versions = list_versions(root)
    removed = [
        version
        for version in versions[: max(len(versions) - max(keep, 1), 0)]
        if version not in protected
    ]
    for version in removed:
        shutil.rmtree(version_directory(root, version))
        logger.info("Deleted old version %s", version)
    return removed
