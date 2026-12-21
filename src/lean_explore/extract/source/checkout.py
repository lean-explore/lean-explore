"""Bring a clone to a commit, and keep it in a state the next run can use.

A clone is a plain shallow repository whose ``HEAD`` is a commit, never a
branch. It only ever holds one commit for long: what the commit before it
had is collected once the clone has moved.

A run can end at any point of this. What an interrupted git command left in
a clone is removed before the next one, which is safe because the caller
holds the sources and every git command of a run holds them with it (see
:mod:`lean_explore.extract.source.child_processes`). A clone that git still
cannot move is replaced by a new one, once that is complete.

Somebody may be working in a clone, or have put a checkout of their own in
its place. A directory that git recognises as a repository, or that belongs
to a package the operator named, is therefore never deleted: what has to
make room is kept beside the new clone, as ``source.replaced``. A link, or a
worktree of a repository elsewhere, is moved like a clone but never cleaned
or replaced, as that would reach their repository.
"""

import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract.packages.registry_entry import COMMIT_HASH
from lean_explore.extract.source.commit import checked_out_commit
from lean_explore.extract.source.git import (
    TRUSTED,
    GitError,
    GitLimitError,
    GitPolicy,
    SizeLimit,
    git_lines,
    run_git,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TreeLimits:
    """Bounds on the commit a clone is moved to, all in bytes or files.

    Attributes:
        max_bytes: Size of the commit's files, and of a download.
        max_files: Files the commit may hold.
        max_lean_file_bytes: Size of one ``.lean`` file.
    """

    max_bytes: int
    max_files: int
    max_lean_file_bytes: int


def _check_tree(
    directory: Path, revision: str, policy: GitPolicy, limits: TreeLimits
) -> None:
    """Refuse a commit that holds more than the limits allow.

    The commit is listed, not checked out, and the listing is left as soon
    as a limit is passed, so a small download that unpacks into millions of
    files is refused before any of them is written.

    Raises:
        GitLimitError: If the commit has too many files, a Lean file that is
            too large, or more bytes in all than allowed.
    """
    arguments = ["ls-tree", "-r", "-l", "--full-tree", revision]
    with closing(git_lines(arguments, directory, policy)) as listing:
        _check_listing(listing, limits)


def _check_listing(listing: Iterator[str], limits: TreeLimits) -> None:
    """Add up a listing of ``git ls-tree -r -l`` and stop at a limit.

    Raises:
        GitLimitError: If a limit is passed.
    """
    files = total = 0
    for line in listing:
        files += 1
        if files > limits.max_files:
            raise GitLimitError(f"the commit holds more than {limits.max_files} files")
        entry, _, path = line.partition("\t")
        size = entry.split()[-1]
        if not size.isdigit():
            continue  # A submodule, which is not fetched.
        total += int(size)
        is_lean = path.strip('"').endswith(".lean")
        if is_lean and int(size) > limits.max_lean_file_bytes:
            raise GitLimitError(
                f"{path} is larger than {limits.max_lean_file_bytes} bytes"
            )
        if total > limits.max_bytes:
            raise GitLimitError(f"the commit holds more than {limits.max_bytes} bytes")


def _is_repository(directory: Path, policy: GitPolicy) -> bool:
    """Whether git recognises a directory as a repository, commit or not."""
    git_directory = directory / ".git"
    if not git_directory.exists():
        return False
    try:
        run_git(["rev-parse", "--resolve-git-dir", str(git_directory)], None, policy)
    except GitError:
        return False
    return True


def has_local_changes(directory: Path) -> bool:
    """Whether deleting a clone could lose files that are in no commit.

    Args:
        directory: Clone directory. Nothing of its repository is trusted.

    Returns:
        True if it holds modified or untracked files, except ignored ones,
        and also if git cannot tell.
    """
    policy = GitPolicy()
    if not _is_repository(directory, policy):
        return True
    try:
        return bool(run_git(["status", "--porcelain"], directory, policy))
    except GitError:
        return True


def _is_own_clone(directory: Path) -> bool:
    """Whether a checkout is a repository of its own, in its place."""
    return not directory.is_symlink() and not (directory / ".git").is_file()


def _remove_leftovers(directory: Path) -> None:
    """Remove what a git command that was killed left in a clone.

    These are lock files, which make every later command fail, and packs
    and objects that were not finished.
    """
    if not _is_own_clone(directory):
        return
    git_directory = directory / ".git"
    leftovers = [git_directory / "gc.pid", *git_directory.rglob("*.lock")]
    leftovers += (git_directory / "objects").rglob("tmp_*")
    for leftover in leftovers:
        leftover.unlink(missing_ok=True)


def _collect_garbage(directory: Path, policy: GitPolicy) -> None:
    """Drop from a clone what only its earlier commits had.

    Objects are packed as they are, without a search for better deltas, so
    this takes little time and memory whatever they hold. A repository with
    its history is not a clone made here, and is left as it is.
    """
    if not _is_own_clone(directory) or not (directory / ".git" / "shallow").exists():
        return
    try:
        run_git(
            [
                *("-c", "pack.window=0"),
                *("-c", "gc.reflogExpire=now"),
                *("-c", "gc.reflogExpireUnreachable=now"),
                *("gc", "--quiet", "--prune=now"),
            ],
            directory,
            policy,
        )
    except GitError as error:
        logger.warning("Could not collect garbage in %s: %s", directory, error)
        _remove_leftovers(directory)


def _fetch_and_check_out(
    git_url: str,
    git_ref: str,
    directory: Path,
    policy: GitPolicy,
    limits: TreeLimits | None,
) -> None:
    """Fetch a ref into a repository and check it out, within the limits."""
    if COMMIT_HASH.fullmatch(git_ref):
        git_ref = git_ref.lower()
    # From the configured address, not the clone's remote: a package that
    # moved to another repository is fetched from the new one.
    run_git(["config", "remote.origin.url", git_url], directory, policy)
    run_git(
        ["fetch", "--depth", "1", "--no-tags", "--", "origin", git_ref],
        directory,
        policy,
        SizeLimit(directory, limits.max_bytes) if limits else None,
    )
    if limits:
        _check_tree(directory, "FETCH_HEAD", policy, limits)
    run_git(["checkout", "--force", "--detach", "FETCH_HEAD"], directory, policy)


def _kept_place(directory: Path, policy: GitPolicy) -> Path | None:
    """Tell where what a new clone replaces is kept, or None if it is not.

    Raises:
        RuntimeError: If an earlier directory that somebody may still want is
            kept there.
    """
    in_place = directory.is_symlink() or directory.exists()
    if not in_place or (directory.is_dir() and not any(directory.iterdir())):
        return None
    if policy.isolated and not _is_repository(directory, policy):
        return None
    kept = directory.with_name(f"{directory.name}.replaced")
    if kept.exists() and not policy.isolated:
        raise RuntimeError(
            f"{directory} has to be replaced, and {kept} still holds what was "
            "there before; delete it if nothing in it is wanted"
        )
    return kept


def _make_room(directory: Path, kept: Path | None) -> None:
    """Move what is in the place of a new clone to ``kept``, or delete it."""
    if kept is None:
        shutil.rmtree(directory, ignore_errors=True)
        return
    shutil.rmtree(kept, ignore_errors=True)
    os.replace(directory, kept)
    logger.warning("Kept what was in %s as %s", directory, kept)


def _clone(
    git_url: str,
    git_ref: str,
    directory: Path,
    policy: GitPolicy,
    limits: TreeLimits | None,
) -> None:
    """Make a clone beside its place and move it there once it is complete.

    Raises:
        RuntimeError: If there would be no room for it; nothing is then
            downloaded.
    """
    kept = _kept_place(directory, policy)
    partial = directory.with_name(f"{directory.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        run_git(["init", "--quiet"], partial, policy)
        _fetch_and_check_out(git_url, git_ref, partial, policy, limits)
        _make_room(directory, kept)
        os.replace(partial, directory)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def checkout_sources(
    git_url: str,
    git_ref: str,
    directory: Path,
    policy: GitPolicy = TRUSTED,
    limits: TreeLimits | None = None,
) -> None:
    """Clone a repository at a ref, or move an existing clone to that ref.

    A clone in which git fails for another reason than a limit is replaced
    by a new one, and so is anything that is not a repository.

    Args:
        git_url: Repository URL or path.
        git_ref: Branch, tag or full commit hash to check out.
        directory: Clone directory.
        policy: What git may do for this repository.
        limits: Bounds on the commit and on a download; None for no bound.

    Raises:
        ValueError: If the ref or the address would be read by git as an
            option.
        GitError: If git fails, or the repository passes a limit. A clone
            that existed is then still there.
    """
    if git_ref.startswith("-") or git_url.startswith("-"):
        raise ValueError(f"Refusing to pass {git_ref!r} of {git_url!r} to git")
    if not _is_repository(directory, policy):
        _clone(git_url, git_ref, directory, policy, limits)
        return
    before = checked_out_commit(directory)
    _remove_leftovers(directory)
    try:
        _fetch_and_check_out(git_url, git_ref, directory, policy, limits)
    except GitLimitError:
        # The next commit may pass a limit as well: what was downloaded of
        # this one must not add up.
        _remove_leftovers(directory)
        _collect_garbage(directory, policy)
        raise
    except GitError as error:
        if not _is_own_clone(directory):
            raise
        logger.warning("Making %s anew, as git failed in it: %s", directory, error)
        _clone(git_url, git_ref, directory, policy, limits)
        return
    if checked_out_commit(directory) != before:
        _collect_garbage(directory, policy)


def checkout_problem(directory: Path, policy: GitPolicy = TRUSTED) -> str | None:
    """Say why a checkout is not the whole of its commit, if it is not.

    Args:
        directory: Clone directory.
        policy: What git may do for this repository.

    Returns:
        A clause about the checkout: that it has no commit, is sparse, has
        tracked files that are missing or modified, or that git cannot tell.
        None for a whole checkout.
    """
    if checked_out_commit(directory) is None:
        return "has no commit checked out"
    try:
        sparse = run_git(
            ["config", "--default", "false", "core.sparseCheckout"], directory, policy
        )
        changed = run_git(
            ["status", "--porcelain", "--untracked-files=no"], directory, policy
        )
    except GitError as error:
        return f"cannot be checked ({error})"
    if sparse == "true" or changed:
        return "is sparse or has missing or modified files"
    return None
