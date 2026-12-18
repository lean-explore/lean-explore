"""Read which commit a clone is at from the files of the clone.

No git command is run for this, so asking hundreds of clones where they are
costs a few file reads each, and a clone that an interrupted fetch left
without a commit is told apart from a whole one.
"""

import re
from pathlib import Path

_COMMIT_HASH = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")
_REFERENCE = re.compile(r"refs/[A-Za-z0-9._/@+-]+")


def _packed_reference(git_directory: Path, reference: str) -> str | None:
    """Look a reference up in a clone's ``packed-refs`` file."""
    try:
        lines = (git_directory / "packed-refs").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in lines.splitlines():
        commit, _, name = line.partition(" ")
        if name == reference:
            return commit
    return None


def checked_out_commit(directory: Path) -> str | None:
    """Read the commit a clone has checked out, without running git.

    Args:
        directory: Clone directory.

    Returns:
        The full commit hash of ``HEAD``, or None if the directory is not a
        clone or its ``HEAD`` names no commit, as after a fetch that failed
        before anything was checked out.
    """
    git_directory = directory / ".git"
    try:
        head = (git_directory / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        reference = head.removeprefix("ref: ").strip()
        if not _REFERENCE.fullmatch(reference) or ".." in reference:
            return None
        try:
            head = (git_directory / reference).read_text(encoding="utf-8").strip()
        except OSError:
            head = _packed_reference(git_directory, reference) or ""
    return head if _COMMIT_HASH.fullmatch(head) else None


def read_commit(directory: Path) -> str:
    """Return the commit that a source clone has checked out.

    Args:
        directory: Clone directory.

    Returns:
        The full commit hash of ``HEAD``.

    Raises:
        RuntimeError: If the directory has no commit checked out.
    """
    commit = checked_out_commit(directory)
    if commit is None:
        raise RuntimeError(f"{directory} has no commit checked out")
    return commit
