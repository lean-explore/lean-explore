"""Fetch the sources of packages that are extracted without a build.

A source package is a plain shallow git clone at ``lean/<package>/source``. It
is checked out at the ref the package pins, or else the one chosen by its
version strategy, and is never built, so neither Lake nor a Lean toolchain is
needed.

Every git command runs under the policy of its package (see
:mod:`lean_explore.extract.source.git`). A package that the operator named
is fetched as git fetches by default, over ``https`` or from this machine. A
package that a tool found is fetched over ``https`` alone, without
redirects, and its symbolic links are checked out as plain files; what it
may put on disk is bounded by ``FETCH_SETTINGS``.

A new clone is made beside its place and moved there once it is complete, so
a fetch that fails leaves no half clone behind. Fetching several packages
(``fetch_sources``) keeps going when one of them fails and says which did.
"""

import json
import logging
import os
import re
import shutil
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path

from lean_explore.extract.packages.config import PackageConfig, VersionStrategy
from lean_explore.extract.packages.github import _select_latest_tag
from lean_explore.extract.source.commit import checked_out_commit, read_commit
from lean_explore.extract.source.git import (
    TRUSTED,
    GitError,
    GitPolicy,
    SizeLimit,
    git_lines,
    run_git,
)

logger = logging.getLogger(__name__)

_COMMIT_HASH = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")
_MEGABYTE = 1024 * 1024

FETCH_REPORT_FILENAME = "fetch-report.json"
"""File under the workspaces root that says how the last fetch of each went."""


@dataclass
class FetchSettings:
    """How packages are fetched; the command line replaces the defaults.

    The size limits apply to the packages that nobody curated. Their
    defaults leave room for the largest repositories that are indexed: a
    shallow clone of Lean is about 12,600 files and 600 MiB checked out, and
    one of Mathlib about 9,000 files and 100 MiB; the largest Lean file of
    either is under 1 MiB.

    Attributes:
        allow_file_urls: Let a package that nobody curated be fetched from a
            repository of this machine.
        timeout_seconds: How long one git command may run.
        max_repository_megabytes: Size a clone, with its checkout, may have.
        max_files: Files a commit may hold.
        max_lean_file_megabytes: Size one ``.lean`` file may have.
        parallel: Packages fetched at once.
    """

    allow_file_urls: bool = False
    timeout_seconds: float = 3600.0
    max_repository_megabytes: int = 4096
    max_files: int = 100_000
    max_lean_file_megabytes: int = 16
    parallel: int = 4


FETCH_SETTINGS = FetchSettings()
"""The settings in effect, changed in place for the rest of the process."""


@dataclass(frozen=True)
class TreeLimits:
    """Bounds on the commit a clone is moved to, all in bytes or files."""

    max_bytes: int
    max_files: int
    max_lean_file_bytes: int


@dataclass(frozen=True)
class FetchReport:
    """How fetching a list of packages went.

    Attributes:
        fetched: Names of the packages now at the commit that was asked for.
        failed: Why each of the others could not be fetched, by name. Such
            a package keeps the checkout it had, if it had one.
    """

    fetched: tuple[str, ...] = ()
    failed: dict[str, str] = field(default_factory=dict)


def source_directory(lean_root: Path, package_name: str) -> Path:
    """Return the directory that holds a source package's clone.

    Args:
        lean_root: Root directory containing the package workspaces.
        package_name: Registry name of the package.

    Returns:
        The clone directory, ``<lean_root>/<package_name>/source``.
    """
    return lean_root / package_name / "source"


def git_policy(package_config: PackageConfig) -> GitPolicy:
    """Return what git may do for a package.

    Args:
        package_config: Configuration of the package.

    Returns:
        The policy of a repository the operator named for a curated
        package, and otherwise that of one nobody has read.
    """
    timeout = FETCH_SETTINGS.timeout_seconds
    if package_config.curated:
        return replace(TRUSTED, timeout_seconds=timeout)
    return GitPolicy(
        allow_file_urls=FETCH_SETTINGS.allow_file_urls, timeout_seconds=timeout
    )


def tree_limits(package_config: PackageConfig) -> TreeLimits | None:
    """Return the bounds on a package's clone; none for a curated package."""
    if package_config.curated:
        return None
    return TreeLimits(
        max_bytes=FETCH_SETTINGS.max_repository_megabytes * _MEGABYTE,
        max_files=FETCH_SETTINGS.max_files,
        max_lean_file_bytes=FETCH_SETTINGS.max_lean_file_megabytes * _MEGABYTE,
    )


def _check_tree(directory: Path, revision: str, limits: TreeLimits) -> None:
    """Refuse a commit that holds more than the limits allow.

    The commit is listed, not checked out, and the listing is left as soon
    as a limit is passed, so a small download that unpacks into millions of
    files is refused before any of them is written.

    Raises:
        GitError: If the commit has too many files, a Lean file that is too
            large, or more bytes in all than a clone may have.
    """
    listing = git_lines(["ls-tree", "-r", "-l", "--full-tree", revision], directory)
    with closing(listing):
        _check_listing(listing, limits)


def _check_listing(listing: Iterator[str], limits: TreeLimits) -> None:
    """Add up a listing of ``git ls-tree -r -l`` and stop at a limit.

    Raises:
        GitError: If a limit is passed.
    """
    files = total = 0
    for line in listing:
        files += 1
        if files > limits.max_files:
            raise GitError(f"the commit holds more than {limits.max_files} files")
        entry, _, path = line.partition("\t")
        size = entry.split()[-1]
        if not size.isdigit():
            continue  # A submodule, which is not fetched.
        total += int(size)
        is_lean = path.strip('"').endswith(".lean")
        if is_lean and int(size) > limits.max_lean_file_bytes:
            raise GitError(f"{path} is larger than {limits.max_lean_file_bytes} bytes")
        if total > limits.max_bytes:
            raise GitError(f"the commit holds more than {limits.max_bytes} bytes")


def _move_to_fetched(
    directory: Path, git_ref: str, policy: GitPolicy, limits: TreeLimits | None
) -> None:
    """Fetch a ref into a clone and check it out, within the limits."""
    size_limit = SizeLimit(directory, limits.max_bytes) if limits else None
    run_git(
        ["fetch", "--depth", "1", "--no-tags", "--", "origin", git_ref],
        directory,
        policy,
        size_limit,
    )
    if limits:
        _check_tree(directory, "FETCH_HEAD", limits)
    run_git(["checkout", "--force", "--detach", "FETCH_HEAD"], directory, policy)


def _clone(
    git_url: str,
    git_ref: str,
    directory: Path,
    policy: GitPolicy,
    limits: TreeLimits | None,
) -> None:
    """Make a new clone at a ref in a directory that does not exist yet."""
    if _COMMIT_HASH.fullmatch(git_ref):
        # ``clone --branch`` takes a branch or a tag; a commit is fetched
        # into an empty repository instead.
        directory.mkdir(parents=True)
        run_git(["init", "--quiet"], directory, policy)
        run_git(["config", "remote.origin.url", git_url], directory, policy)
        _move_to_fetched(directory, git_ref.lower(), policy, limits)
        return
    size_limit = SizeLimit(directory, limits.max_bytes) if limits else None
    options = ["--depth", "1", "--no-tags", "--no-checkout", "--branch", git_ref]
    run_git(
        ["clone", *options, "--", git_url, str(directory)], None, policy, size_limit
    )
    if limits:
        _check_tree(directory, "HEAD", limits)
    run_git(["checkout", "--force", "HEAD"], directory, policy)


def _remove_partial_packs(directory: Path) -> None:
    """Remove what a fetch that was stopped left in a clone's object store."""
    for leftover in (directory / ".git" / "objects" / "pack").glob("tmp_*"):
        leftover.unlink(missing_ok=True)


def checkout_sources(
    git_url: str,
    git_ref: str,
    directory: Path,
    policy: GitPolicy = TRUSTED,
    limits: TreeLimits | None = None,
) -> None:
    """Clone a repository at a ref, or move an existing clone to that ref.

    A new clone is made in a directory beside ``directory`` and moved into
    place when it is complete. A directory left without a commit by an
    earlier failure counts as no clone and is replaced.

    Args:
        git_url: Repository URL or path.
        git_ref: Branch, tag or full commit hash to check out.
        directory: Clone directory.
        policy: What git may do for this repository.
        limits: Bounds on the commit and on the clone; None for no bound.

    Raises:
        ValueError: If the ref or the address would be read by git as an
            option.
        GitError: If git fails, or the repository passes a limit. A clone
            that existed is then still at the commit it was at.
    """
    if git_ref.startswith("-") or git_url.startswith("-"):
        raise ValueError(f"Refusing to pass {git_ref!r} of {git_url!r} to git")
    if checked_out_commit(directory) is not None:
        # From the configured address, not the clone's remote: a package
        # that moved to another repository is fetched from the new one.
        run_git(["config", "remote.origin.url", git_url], directory, policy)
        try:
            _move_to_fetched(directory, git_ref, policy, limits)
        except GitError:
            _remove_partial_packs(directory)
            raise
        return
    partial = directory.with_name(f"{directory.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.parent.mkdir(parents=True, exist_ok=True)
    try:
        _clone(git_url, git_ref, partial, policy, limits)
        shutil.rmtree(directory, ignore_errors=True)
        os.replace(partial, directory)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def default_branch(git_url: str, policy: GitPolicy = TRUSTED) -> str:
    """Return the name of a repository's default branch.

    Args:
        git_url: Repository URL or path.
        policy: What git may do for this repository.

    Returns:
        The branch that the remote's ``HEAD`` points to.

    Raises:
        RuntimeError: If the remote does not say what its ``HEAD`` points to.
    """
    listing = run_git(["ls-remote", "--symref", "--", git_url, "HEAD"], policy=policy)
    for line in listing.splitlines():
        if line.startswith("ref: refs/heads/"):
            return line.split()[1].removeprefix("refs/heads/")
    raise RuntimeError(f"Could not find the default branch of {git_url}")


def fetch_latest_tag(git_url: str, policy: GitPolicy = TRUSTED) -> str:
    """Return a repository's newest release tag, as the remote lists its tags.

    The remote is asked over the git protocol, which needs no account and
    has no hourly allowance, and works for a repository on any host.

    Args:
        git_url: Repository URL or path.
        policy: What git may do for this repository.

    Returns:
        The newest tag that looks like a version, or the first tag listed
        if none does.

    Raises:
        RuntimeError: If the repository has no tags.
    """
    listing = run_git(["ls-remote", "--tags", "--refs", "--", git_url], policy=policy)
    tags = [
        line.split("\t", 1)[1].removeprefix("refs/tags/")
        for line in listing.splitlines()
        if "\trefs/tags/" in line
    ]
    if not tags:
        raise RuntimeError(f"No tags found for {git_url}")
    return _select_latest_tag(tags)


def package_ref(package_config: PackageConfig) -> str:
    """Return the branch, tag or commit a source package is extracted at.

    Unlike a built package, a source package needs no Lean toolchain, so only
    the ref is looked up.

    Args:
        package_config: Configuration of the package.

    Returns:
        The ref the package pins, if any; otherwise the default branch for
        ``LATEST`` and the newest tag for ``TAGGED``.
    """
    if package_config.git_ref:
        return package_config.git_ref
    policy = git_policy(package_config)
    if package_config.version_strategy is VersionStrategy.LATEST:
        return default_branch(package_config.git_url, policy)
    return fetch_latest_tag(package_config.git_url, policy)


def fetch_package_sources(package_config: PackageConfig, lean_root: Path) -> Path:
    """Fetch a source package at its pinned ref or its version strategy's.

    Args:
        package_config: Configuration of the package.
        lean_root: Root directory containing the package workspaces.

    Returns:
        The clone directory.

    Raises:
        RuntimeError: If the ref cannot be found or git fails.
    """
    git_ref = package_ref(package_config)
    directory = source_directory(lean_root, package_config.name)
    logger.info("[%s] Fetching sources at %s", package_config.name, git_ref)
    checkout_sources(
        package_config.git_url,
        git_ref,
        directory,
        git_policy(package_config),
        tree_limits(package_config),
    )
    logger.info(
        "[%s] Sources at commit %s", package_config.name, read_commit(directory)
    )
    return directory


def _fetch_or_explain(package_config: PackageConfig, lean_root: Path) -> str | None:
    """Fetch one package; return why it failed, or None if it did not."""
    try:
        fetch_package_sources(package_config, lean_root)
    except Exception as error:  # noqa: BLE001 - one package must not stop the rest.
        logger.error("[%s] Could not fetch sources: %s", package_config.name, error)
        return f"{type(error).__name__}: {error}"
    return None


def write_fetch_report(lean_root: Path, report: FetchReport) -> None:
    """Write how a fetch went to ``FETCH_REPORT_FILENAME``, replacing it whole."""
    lean_root.mkdir(parents=True, exist_ok=True)
    path = lean_root / FETCH_REPORT_FILENAME
    partial = path.with_name(path.name + ".partial")
    document = {"fetched": list(report.fetched), "failed": report.failed}
    partial.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def fetch_sources(
    package_configs: Sequence[PackageConfig], lean_root: Path
) -> FetchReport:
    """Fetch several source packages, a few at a time.

    A package that cannot be fetched does not stop the others: it keeps the
    checkout it had, and so its stored declarations. The outcome is written
    to ``FETCH_REPORT_FILENAME`` under ``lean_root``.

    Args:
        package_configs: Configurations of the packages to fetch.
        lean_root: Root directory containing the package workspaces.

    Returns:
        Which packages were fetched and why the others were not.

    Raises:
        RuntimeError: If packages were given and none could be fetched, as
            when there is no network.
    """
    workers = max(1, FETCH_SETTINGS.parallel)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(
            pool.map(
                lambda config: _fetch_or_explain(config, lean_root), package_configs
            )
        )
    failed = {
        config.name: outcome
        for config, outcome in zip(package_configs, outcomes, strict=True)
        if outcome is not None
    }
    fetched = tuple(c.name for c in package_configs if c.name not in failed)
    report = FetchReport(fetched=fetched, failed=failed)
    write_fetch_report(lean_root, report)
    if failed:
        logger.error(
            "%d of %d packages could not be fetched: %s",
            len(failed),
            len(package_configs),
            ", ".join(sorted(failed)),
        )
    if package_configs and not fetched:
        raise RuntimeError("No package could be fetched; see the errors above")
    return report
