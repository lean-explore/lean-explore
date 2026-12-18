"""Send a built version to the serving server with rsync over SSH.

A version is sent into a directory of its own name below the incoming
directory: first the files its manifest lists, and only those, then the
manifest. The receiver therefore sees a manifest only beside complete files,
takes the newest directory that has one, and still verifies every checksum
before using the files. Nothing on the receiving side is ever deleted by a
transfer, so a destination that names the wrong directory cannot remove
what is there; the receiver deletes old received versions itself.

On the receiving side the key is meant to be restricted with ``rrsync`` to
the incoming directory, so the destination names that directory itself, as
in ``index@serving-host:``.
"""

import logging
import shlex
import subprocess
from pathlib import Path

from lean_explore.extract.daily.manifest import MANIFEST_NAME, read_manifest
from lean_explore.extract.daily.versions import looks_like_index_root

logger = logging.getLogger(__name__)

TRANSFER_TIMEOUT_SECONDS = 4 * 3600
"""Longest one rsync call may run."""


class TransferError(RuntimeError):
    """A version was not sent because its destination is not an incoming one."""


def version_destination(destination: str, version: str) -> str:
    """Return the rsync destination of one version's own directory."""
    separator = "" if destination.endswith((":", "/")) else "/"
    return f"{destination}{separator}{version}/"


def rsync_commands(
    version_directory: Path, destination: str, ssh_command: str
) -> list[list[str]]:
    """Build the rsync calls that send one version.

    Args:
        version_directory: The built version, with its manifest.
        destination: rsync destination of the incoming directory.
        ssh_command: The ssh command for rsync's ``-e`` option.

    Returns:
        Two argument lists, to run in the version directory: the files the
        manifest lists, then the manifest. Neither deletes anything.
    """
    manifest = read_manifest(version_directory)
    target = version_destination(destination, manifest.version)
    if ":" not in target:
        target = str(Path(target).absolute()) + "/"
    # Sources are relative to the version directory, and ``--relative``
    # keeps their paths, so a listed file in a directory arrives in it.
    common = ["rsync", "--archive", "--compress", "--relative", "-e", ssh_command]
    data = [*common, "--checksum", "--", *manifest.files, target]
    return [data, [*common, "--", MANIFEST_NAME, target]]


def _refuse_index_root(destination: str) -> None:
    """Refuse a destination on this machine that is an index root.

    A remote destination cannot be looked at from here; a transfer only
    adds a directory to it.

    Raises:
        TransferError: If the directory holds published versions.
    """
    if ":" in destination:
        return
    if looks_like_index_root(Path(destination)):
        raise TransferError(
            f"{destination} holds published versions; the destination must be "
            "the incoming directory"
        )


def send_version(version_directory: Path, destination: str, ssh_command: str) -> None:
    """Send a version to the serving server.

    Args:
        version_directory: The built version.
        destination: rsync destination of the incoming directory.
        ssh_command: The ssh command for rsync.

    Raises:
        TransferError: If the destination is an index root of this machine.
        subprocess.CalledProcessError: If rsync fails.
    """
    _refuse_index_root(destination)
    for command in rsync_commands(version_directory, destination, ssh_command):
        logger.info("Running %s", shlex.join(command))
        subprocess.run(
            command,
            check=True,
            timeout=TRANSFER_TIMEOUT_SECONDS,
            cwd=version_directory,
        )
