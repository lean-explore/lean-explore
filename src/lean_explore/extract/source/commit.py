"""Read which commit a clone is at from the files of the clone.

No git command is run for this, so asking hundreds of clones where they are
costs a few file reads each, and a clone that an interrupted fetch left
without a commit is told apart from a whole one.
"""

import re
from pathlib import Path

from lean_explore.extract.packages.registry_entry import COMMIT_HASH

_REFERENCE = re.compile(r"refs/[^\s\\]+")


def git_directories(directory: Path) -> tuple[Path, Path]:
    """Find where a checkout's repository is.

    Args:
        directory: A clone, or a worktree of one, whose ``.git`` is a file
            that names the directory.

    Returns:
        The directory with the checkout's own ``HEAD``, and the one with the
        references, which are the same for a clone.
    """
    own = directory / ".git"
    if not own.is_file():
        return own, own
    text = own.read_text(encoding="utf-8", errors="replace")
    own = directory / text.removeprefix("gitdir:").strip()
    common = own / "commondir"
    if not common.is_file():
        return own, own
    return own, own / common.read_text(encoding="utf-8", errors="replace").strip()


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
    git_directory, common_directory = git_directories(directory)
    try:
        head = (git_directory / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        reference = head.removeprefix("ref: ").strip()
        if not _REFERENCE.fullmatch(reference) or ".." in reference:
            return None
        try:
            head = (common_directory / reference).read_text(encoding="utf-8").strip()
        except OSError:
            head = _packed_reference(common_directory, reference) or ""
    return head if COMMIT_HASH.fullmatch(head) else None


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
