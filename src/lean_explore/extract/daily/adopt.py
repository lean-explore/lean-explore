"""Take an index that already exists into an index root as its first version.

A server that has served one index directory so far has nothing in
``versions``. Adopting that directory gives the scheduled update what it
needs from the first night on: a live version whose embeddings it can reuse,
whose carried-forward files it can copy, and which a failed publication can
go back to.
"""

import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from lean_explore.extract.daily.checks import DATABASE_NAME, check_indices
from lean_explore.extract.daily.manifest import MANIFEST_NAME, Manifest, write_manifest
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.snapshot import database_counts
from lean_explore.extract.daily.staging import EMBEDDING_DETAIL, embedding_record
from lean_explore.extract.daily.versions import (
    STAGING_DIRECTORY,
    VERSION_PATTERN,
    Switch,
    current_version,
    list_versions,
    make_live,
    move_into_versions,
    new_version_name,
)

logger = logging.getLogger(__name__)


def _version_name(directory: Path, version: str | None) -> str:
    """Choose the adopted version's name: given, the directory's, or now."""
    name = version or directory.name
    if VERSION_PATTERN.fullmatch(name):
        return name
    if version is not None:
        raise ValueError(f"{version!r} is not a version name (YYYYMMDD_HHMMSS)")
    return new_version_name()


def adopt(
    settings: PublishSettings,
    directory: Path,
    version: str | None = None,
    copy: bool = False,
) -> Switch:
    """Make an existing index directory the first version of an index root.

    The directory's indices are loaded and checked as for a publication. Its
    embeddings are recorded as made with the settings' embedding model,
    which is what lets the next publication reuse them, so the settings must
    name the model the index was embedded with.

    Args:
        settings: Publish settings.
        directory: The index directory: database, FAISS, BM25 and text
            index, and whatever else the backend reads from it.
        version: Name to give it; defaults to the directory's name if that
            is a version name, and otherwise to the current time.
        copy: Copy the directory and leave the original; otherwise it is
            moved, which needs it on the index root's file system.

    Returns:
        The switch that was made.

    Raises:
        ValueError: If the root already has versions, or the name is not a
            version name.
        PublishError: If the directory's indices fail their check.
    """
    root = settings.index_root
    if current_version(root) is not None or list_versions(root):
        raise ValueError(f"{root} already has versions; there is nothing to adopt")
    name = _version_name(directory, version)
    staging = root / STAGING_DIRECTORY / name
    shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
    staging.parent.mkdir(parents=True)
    if copy:
        shutil.copytree(directory, staging, symlinks=True)
    else:
        os.rename(directory, staging)
    counts = check_indices(staging, settings.require_embedding_view)
    database = staging / DATABASE_NAME
    (staging / MANIFEST_NAME).unlink(missing_ok=True)
    manifest = Manifest(
        version=name,
        previous_version=None,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        packages=[],
        counts={**database_counts(database), **counts},
        stage="published",
        details={
            "adopted": True,
            EMBEDDING_DETAIL: embedding_record(database, settings),
        },
    )
    write_manifest(staging, manifest)
    move_into_versions(root, staging)
    logger.info("Adopted %s as version %s", directory, name)
    return make_live(root, name)
