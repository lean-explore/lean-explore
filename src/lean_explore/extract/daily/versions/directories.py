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
``current`` or ``previous`` one. A version is renamed before it is deleted, so
a directory with a version's name is always a whole version.
"""

import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

VERSIONS_DIRECTORY = "versions"
STAGING_DIRECTORY = "staging"
CURRENT_LINK = "current"
PREVIOUS_LINK = "previous"

VERSION_PATTERN = re.compile(r"\d{8}_\d{6}")
"""Version names are UTC timestamps, as extraction directories always were."""

_DELETED_SUFFIX = ".deleted"


def new_version_name(now: datetime | None = None) -> str:
    """Return the version name for a build that starts now (UTC)."""
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")


def version_time(version: str) -> datetime:
    """Return the time a version is named after.

    Raises:
        ValueError: If the name is not that of a moment in time.
    """
    return datetime.strptime(version, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)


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


def fsync_directory(directory: Path) -> None:
    """Flush a directory's entries, so a rename or a link in it lasts."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_tree(directory: Path) -> None:
    """Flush every file and directory below a directory, and the directory."""
    for parent, _, names in os.walk(directory):
        for name in names:
            with open(Path(parent) / name, "rb") as handle:
                os.fsync(handle.fileno())
        fsync_directory(Path(parent))


def looks_like_index_root(directory: Path) -> bool:
    """Tell whether a directory holds published versions or the live link."""
    return (directory / VERSIONS_DIRECTORY).exists() or (
        directory / CURRENT_LINK
    ).is_symlink()


def move_into_versions(root: Path, staged: Path) -> None:
    """Move a completed, flushed version from staging into ``versions``.

    Args:
        root: The index root.
        staged: The completed version directory, named after the version and
            on the same file system as the root.

    Raises:
        FileExistsError: If the version is already there.
    """
    destination = version_directory(root, staged.name)
    if destination.exists():
        raise FileExistsError(f"Version {staged.name} is already published")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fsync_tree(staged)
    os.rename(staged, destination)
    fsync_directory(destination.parent)


def set_links(root: Path, current: str, previous: str | None) -> None:
    """Point ``current`` and then ``previous`` at versions, durably.

    ``current`` moves first, so as long as it names the version it named
    before, neither link has changed.

    Args:
        root: The index root.
        current: The version to make live.
        previous: The version a rollback goes to, or None for no link.

    Raises:
        FileNotFoundError: If a version is not published.
    """
    before = current_version(root)
    if before != current:
        point(root, CURRENT_LINK, current)
    if previous is None:
        (root / PREVIOUS_LINK).unlink(missing_ok=True)
    elif previous_version(root) != previous:
        point(root, PREVIOUS_LINK, previous)
    fsync_directory(root)
    if before != current:
        logger.info("Live version is now %s (was %s)", current, before)


def check_version_name(root: Path, version: str) -> None:
    """Check that a name is that of a published version.

    Raises:
        ValueError: If it is not a version name or no such version is kept.
    """
    if not VERSION_PATTERN.fullmatch(version) or version not in list_versions(root):
        kept = ", ".join(list_versions(root)) or "none"
        raise ValueError(f"{version!r} is not a published version (kept: {kept})")


def delete_version(root: Path, version: str) -> None:
    """Delete a version, under a name that is not a version's."""
    directory = version_directory(root, version)
    if directory.is_dir():
        doomed = directory.with_name(f".{version}{_DELETED_SUFFIX}")
        shutil.rmtree(doomed, ignore_errors=True)
        os.rename(directory, doomed)
        fsync_directory(directory.parent)
        logger.info("Deleting version %s", version)
        shutil.rmtree(doomed)


def finish_deletions(root: Path) -> None:
    """Delete what an interrupted deletion left behind."""
    for leftover in (root / VERSIONS_DIRECTORY).glob(f".*{_DELETED_SUFFIX}"):
        shutil.rmtree(leftover)


def prune(root: Path, keep: int) -> list[str]:
    """Delete the oldest versions beyond the newest ``keep``.

    The ``current`` and ``previous`` versions are always kept. The caller
    makes sure that the backend reads none of the others.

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
        delete_version(root, version)
    return removed
