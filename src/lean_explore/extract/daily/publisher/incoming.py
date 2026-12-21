"""Look after the incoming directory, where the build server sends versions.

Each received version has a directory of its name, which is complete once it
holds a manifest. Only the newest is ever published, so older directories,
complete or not, are deleted by every run.
"""

import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from lean_explore.extract.daily.publisher.checks import PublishError
from lean_explore.extract.daily.publisher.journal import (
    failure_marker,
    manifest_key,
    mark_failed,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    MANIFEST_NAME,
    VERSION_PATTERN,
    Manifest,
    current_version,
    read_manifest,
    version_directory,
    version_time,
)

logger = logging.getLogger(__name__)

CLOCK_TOLERANCE = timedelta(days=1)
"""How far ahead of this server's clock a version's name may be."""


def is_future(version: str, now: datetime) -> bool:
    """Tell whether a version is named after a time to come, or after none.

    Such a version would make every later one look older than itself.
    """
    try:
        return version_time(version) > now + CLOCK_TOLERANCE
    except ValueError:
        return True


def _directories(incoming: Path) -> list[Path]:
    """Return the directories named after a version, oldest first."""
    if not incoming.is_dir():
        return []
    return sorted(
        entry
        for entry in incoming.iterdir()
        if VERSION_PATTERN.fullmatch(entry.name)
        and entry.is_dir()
        and not entry.is_symlink()
    )


def received_versions(incoming: Path) -> list[Path]:
    """Return the complete received versions, oldest first.

    A version is complete when its directory has a manifest, which the
    build server sends last.
    """
    return [
        entry for entry in _directories(incoming) if (entry / MANIFEST_NAME).is_file()
    ]


def delete_superseded(incoming: Path, now: datetime) -> list[str]:
    """Delete every received directory that a newer one makes useless.

    The newest complete version stays, and so does the newest directory,
    which may be a transfer in progress. A directory dated in the future is
    neither counted nor deleted.

    Returns:
        The names of the directories deleted.
    """
    entries = [e for e in _directories(incoming) if not is_future(e.name, now)]
    complete = [entry for entry in entries if (entry / MANIFEST_NAME).is_file()]
    kept = {*entries[-1:], *complete[-1:]}
    superseded = [entry for entry in entries if entry not in kept]
    for entry in superseded:
        try:
            shutil.rmtree(entry)
        except OSError as error:
            logger.error("Could not delete %s: %s", entry, error)
    return [entry.name for entry in superseded]


def read_received(root: Path, received: Path) -> Manifest | None:
    """Read a received manifest; one that cannot be read is reported once.

    Raises:
        PublishError: The first time a malformed manifest is seen. It is
            marked by its content, and later runs return None for it.
    """
    try:
        manifest = read_manifest(received)
        if manifest.version != received.name:
            raise ValueError(
                f"it names version {manifest.version} in directory {received.name}"
            )
        return manifest
    except (ValueError, OSError) as error:
        key = manifest_key(received / MANIFEST_NAME)
        if failure_marker(root, key).exists():
            logger.info("Leaving the malformed manifest in %s alone", received)
            return None
        reason = f"The manifest in {received} cannot be used: {error}"
        mark_failed(root, key, reason)
        raise PublishError(reason, final=True) from error


def _size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def check_free_space(settings: PublishSettings, received: Path) -> None:
    """Refuse to start a publication that could fill the disk.

    A version takes about the room of the live one, or, without one to
    measure, three times that of the received database: the embeddings are
    stored in the database and in the index.

    Raises:
        PublishError: If less than the settings ask for would be left free.
    """
    root, live = settings.index_root, current_version(settings.index_root)
    needed = 3 * _size(received)
    if live is not None:
        needed = max(int(1.2 * _size(version_directory(root, live))), _size(received))
    free = shutil.disk_usage(root).free
    if free - needed < settings.min_free_gigabytes * 1e9:
        raise PublishError(
            f"Not publishing: {root} has {free / 1e9:.1f} GB free and a version "
            f"takes about {needed / 1e9:.1f} GB; {settings.min_free_gigabytes:g} GB "
            "must stay free",
            condition="disk",
        )
