"""Take an index that already exists into an index root as its first version.

A server that has served one index directory so far has nothing in
``versions``. Adopting that directory gives the scheduled update what it
needs from the first night on: a live version whose embeddings it can reuse,
whose carried-forward files it can copy, and which a failed publication can
go back to.

The directory may be the only copy of the index, so it is checked where it
is, and moved, if it is to be moved, with one rename into ``versions``.
"""

import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lean_explore.extract.daily.publisher.checks import PublishError, check_indices
from lean_explore.extract.daily.publisher.journal import (
    Change,
    clear_journal,
    read_journal,
    write_journal,
)
from lean_explore.extract.daily.publisher.recovery import clear_unlinked, is_adoption
from lean_explore.extract.daily.publisher.staging import embedding_record
from lean_explore.extract.daily.publisher.switching import carry_out
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    DATABASE_NAME,
    STAGING_DIRECTORY,
    VERSION_PATTERN,
    Manifest,
    current_version,
    database_counts,
    list_versions,
    move_into_versions,
    new_version_name,
    verify_files,
    version_directory,
    write_manifest,
)

logger = logging.getLogger(__name__)


def _finish_adoption(settings: PublishSettings) -> str | None:
    """Finish an adoption that ended once its directory was in place.

    Returns:
        The version adopted, or None if there is none to finish.

    Raises:
        ValueError: If the root has versions, or something else unfinished.
    """
    root = settings.index_root
    entry = read_journal(root)
    if isinstance(entry, Change) and is_adoption(root, entry):
        if not version_directory(root, entry.target).is_dir():
            return None
        carry_out(settings, entry)
        return entry.target
    if current_version(root) or list_versions(root) or entry:
        raise ValueError(f"{root} already has versions; there is nothing to adopt")
    return None


def _version_name(directory: Path, version: str | None) -> str:
    """Choose the adopted version's name: given, the directory's, or now."""
    name = version or directory.name
    if VERSION_PATTERN.fullmatch(name):
        return name
    if version is not None:
        raise ValueError(f"{version!r} is not a version name (YYYYMMDD_HHMMSS)")
    return new_version_name()


def _describe(settings: PublishSettings, directory: Path, name: str) -> Manifest:
    """Check an index directory where it is and return its manifest."""
    counts = check_indices(directory, settings.require_embedding_view)
    database = directory / DATABASE_NAME
    return Manifest(
        version=name,
        previous_version=None,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        packages=[],
        counts={**database_counts(database), **counts},
        stage="published",
        details={
            "adopted": True,
            "embedding": embedding_record(database, settings),
        },
    )


def _copy(root: Path, directory: Path, manifest: Manifest) -> None:
    """Copy a described directory into ``versions``, checking every file."""
    staging = root / STAGING_DIRECTORY / manifest.version
    try:
        shutil.copytree(directory, staging)
        problems = verify_files(staging, manifest)
        if problems:
            raise PublishError(f"The copy is damaged: {'; '.join(problems)}")
        move_into_versions(root, staging)
    finally:
        shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)


def _move(root: Path, directory: Path, name: str) -> None:
    """Rename a described directory into ``versions``."""
    destination = version_directory(root, name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(directory, destination)
    except OSError as error:
        raise ValueError(
            f"{directory} cannot be moved into {destination.parent} ({error}); "
            "nothing was changed. --copy copies it"
        ) from error


def adopt(
    settings: PublishSettings,
    directory: Path,
    version: str | None = None,
    copy: bool = False,
) -> str:
    """Make an existing index directory the first version of an index root.

    The directory's indices are loaded and checked as for a publication. Its
    embeddings are recorded as made with the settings' embedding model,
    which is what lets the next publication reuse them, so the settings must
    name the model the index was embedded with. The caller holds the index
    root's lock.

    An adoption that was interrupted can be repeated with the same
    arguments. If the directory had been moved or copied already, this
    finishes that adoption and looks at no argument.

    Args:
        settings: Publish settings.
        directory: The index directory: database, FAISS, BM25 and text
            index, and whatever else the backend reads from it.
        version: Name to give it; defaults to the directory's name if that
            is a version name, and otherwise to the current time.
        copy: Copy the directory and leave the original; otherwise it is
            moved, which needs it on the index root's file system.

    Returns:
        The version's name.

    Raises:
        ValueError: If the root already has versions, there is no such
            directory, the name is not a version name, or the directory
            cannot be moved.
        PublishError: If the directory's indices fail their check, or its
            copy is damaged. The directory is where it was.
    """
    root, directory = settings.index_root, directory.resolve()
    if directory.is_relative_to((root / STAGING_DIRECTORY).resolve()):
        raise ValueError(f"{directory} is in the staging directory; move it out first")
    clear_unlinked(settings)
    finished = _finish_adoption(settings)
    if finished is not None:
        logger.info("Finished the adoption of version %s", finished)
        return finished
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a directory")
    name = _version_name(directory, version)
    manifest = _describe(settings, directory, name)
    write_manifest(directory, manifest)
    # From here on a run that finds the version in place finishes the adoption.
    change = Change(name, None, f"Adopted {directory} as {name}", switch=False)
    write_journal(root, change)
    try:
        if copy:
            _copy(root, directory, manifest)
        else:
            _move(root, directory, name)
    except Exception:
        clear_journal(root)
        raise
    carry_out(settings, change)
    logger.info("Adopted %s as version %s", directory, name)
    return name
