"""Make an earlier version live again because a person asks for it.

A rollback replaces whatever the journal says was going on, so that no later
run undoes it: a publication that was interrupted is given up with it.
"""

from pathlib import Path

from lean_explore.extract.daily.publisher.journal import (
    Change,
    Publication,
    failure_marker,
    read_journal,
    write_journal,
)
from lean_explore.extract.daily.publisher.recovery import clear_unlinked
from lean_explore.extract.daily.publisher.switching import carry_out
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    check_version_name,
    current_version,
    previous_version,
    read_manifest,
    set_links,
    verify_files,
    version_directory,
)


def _check_complete(root: Path, version: str) -> None:
    """Check that a version is kept and is as it was published.

    Raises:
        ValueError: If it is not a version, or a file is missing or damaged.
    """
    check_version_name(root, version)
    directory = version_directory(root, version)
    try:
        problems = verify_files(directory, read_manifest(directory))
    except (OSError, ValueError) as error:
        problems = [f"its manifest cannot be read: {error}"]
    if problems:
        raise ValueError(f"Version {version} is not whole: {'; '.join(problems)}")


def _choose_previous(
    root: Path, candidates: list[str | None], unwanted: set[str | None]
) -> str:
    """Return the first candidate that is kept and wanted, or an empty string."""
    for version in candidates:
        if version and version not in unwanted:
            if version_directory(root, version).is_dir():
                return version
    return ""


def roll_back(
    settings: PublishSettings, version: str | None = None, switch: bool = True
) -> str:
    """Make an earlier version live and the backend follow.

    The caller holds the index root's lock.

    Args:
        settings: Publish settings.
        version: The version to return to; defaults to ``previous``.
        switch: Whether to run the switch command.

    Returns:
        What was done, true to what was verified. The version that was live
        becomes ``previous``, so a second rollback undoes the first.

    Raises:
        ValueError: If no version is given and there is no ``previous``, or
            the version is not kept or not whole; no link was moved.
        PublishError: If the links moved and the backend did not follow; the
            next publish run tries again.
    """
    root = settings.index_root
    clear_unlinked(settings)
    entry = read_journal(root)
    discard, older = None, None
    if isinstance(entry, Publication):
        discard, older = entry.version, entry.previous
    elif entry is not None and version_directory(root, entry.target).is_dir():
        discard = entry.discard
        set_links(root, entry.target, entry.previous)
    live, previous = current_version(root), previous_version(root)
    if isinstance(entry, Publication) and live == entry.version:
        # It may have ended before the second link was set.
        previous = entry.before
    target = version or previous
    if target is None:
        raise ValueError("There is no previous version to roll back to")
    _check_complete(root, target)
    if target == discard:
        discard = None
    failure_marker(root, target).unlink(missing_ok=True)
    unwanted = {target, discard}
    change = Change(
        target=target,
        previous=_choose_previous(root, [live, previous, older], unwanted) or None,
        reason=f"Rolled back from {live} to {target}",
        discard=discard,
        switch=switch,
    )
    write_journal(root, change)
    return f"{change.reason}, {carry_out(settings, change).account}"
