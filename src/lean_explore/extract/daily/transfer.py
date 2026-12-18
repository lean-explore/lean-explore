"""Send a built version to the serving server with rsync over SSH.

The receiving side keeps one incoming directory with the last version it
received, and rsync replaces its files. A compacted SQLite file shares few
blocks with the previous one, so a transfer is about the compressed size of
the database. The first call removes the old manifest before it sends any
data, and the second sends the new manifest, so the receiver sees a manifest
only when the files beside it are complete; it still verifies every checksum
before using them.

On the receiving side the key is meant to be restricted with ``rrsync`` to
the incoming directory, so the destination names that directory itself, as
in ``index@serving-host:``.
"""

import logging
import shlex
import subprocess
from pathlib import Path

from lean_explore.extract.daily.manifest import MANIFEST_NAME

logger = logging.getLogger(__name__)

TRANSFER_TIMEOUT_SECONDS = 4 * 3600
"""Longest one rsync call may run."""


def rsync_commands(
    version_directory: Path, destination: str, ssh_command: str
) -> list[list[str]]:
    """Build the rsync calls that send one version.

    Args:
        version_directory: The built version.
        destination: rsync destination of the incoming directory.
        ssh_command: The ssh command for rsync's ``-e`` option.

    Returns:
        Two argument lists: the data files, then the manifest.
    """
    common = ["rsync", "--archive", "--compress", "-e", ssh_command]
    data = [
        *common,
        # A compacted database can keep its size, and two builds can share a
        # modification second, so files are compared by content.
        "--checksum",
        "--delete",
        "--delete-before",
        "--delete-excluded",
        "--exclude",
        MANIFEST_NAME,
        f"{version_directory}/",
        destination,
    ]
    return [data, [*common, str(version_directory / MANIFEST_NAME), destination]]


def send_version(
    version_directory: Path,
    destination: str,
    ssh_command: str,
    dry_run: bool = False,
) -> None:
    """Send a version to the serving server.

    Args:
        version_directory: The built version.
        destination: rsync destination of the incoming directory.
        ssh_command: The ssh command for rsync.
        dry_run: Log the commands instead of running them.

    Raises:
        subprocess.CalledProcessError: If rsync fails.
    """
    for command in rsync_commands(version_directory, destination, ssh_command):
        if dry_run:
            logger.info("Dry run, would run: %s", shlex.join(command))
            continue
        logger.info("Running %s", shlex.join(command))
        subprocess.run(command, check=True, timeout=TRANSFER_TIMEOUT_SECONDS)
