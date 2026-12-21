"""Fetch the sources of packages that are extracted without a build.

A source package is a plain shallow git clone at ``lean/<package>/source``. It
is checked out at the ref the package pins, or else the one chosen by its
version strategy, and is never built, so neither Lake nor a Lean toolchain is
needed.

Every git command runs under the policy of its package (see
:mod:`lean_explore.extract.source.git`). A package that the operator named
is fetched as the user who runs the extraction would fetch it, with the
machine's git configuration. A package that a tool found is fetched without
it, over ``https`` alone and without redirects, and its symbolic links are
checked out as plain files; what it may put on disk is bounded by
``FETCH_SETTINGS``.

How a clone is made and moved is in :mod:`lean_explore.extract.source.checkout`.
Fetching several packages (``fetch_sources``) keeps going when one of them
fails and says which did. It is an error only when a curated package is then
left without a checkout that can be read.
"""

import json
import logging
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path

from lean_explore.extract.packages.config import PackageConfig, VersionStrategy
from lean_explore.extract.packages.github import select_latest_tag, semver_key
from lean_explore.extract.source.checkout import (
    TreeLimits,
    checkout_problem,
    checkout_sources,
)
from lean_explore.extract.source.child_processes import children_end_with_the_run
from lean_explore.extract.source.commit import read_commit
from lean_explore.extract.source.git import TRUSTED, GitPolicy, run_git

logger = logging.getLogger(__name__)

_MEGABYTE = 1024 * 1024

_POLL_SECONDS = 0.5
"""How often a fetch of several packages looks whether the run is to end."""

FETCH_REPORT_FILENAME = ".fetch-report.json"
"""File under the workspaces root that says how the last fetch of each went.

The root also holds a directory for each package, named after it. No package
name begins with a dot, so none can take the file's place.
"""


@dataclass
class FetchSettings:
    """How packages are fetched; the command line replaces the defaults.

    The size limits apply to the packages that nobody curated. Their
    defaults leave room for the largest repositories that are indexed: a
    shallow clone of Lean is about 12,600 files and 600 MiB checked out, and
    one of Mathlib about 9,000 files and 100 MiB; the largest Lean file of
    either is under 1 MiB.

    Attributes:
        timeout_seconds: How long one git command may run.
        max_repository_megabytes: Size the files of a commit may have in all,
            and a download of it.
        max_files: Files a commit may hold.
        max_lean_file_megabytes: Size one ``.lean`` file may have.
        parallel: Packages fetched at once.
    """

    timeout_seconds: float = 3600.0
    max_repository_megabytes: int = 4096
    max_files: int = 100_000
    max_lean_file_megabytes: int = 16
    parallel: int = 4


FETCH_SETTINGS = FetchSettings()
"""The settings in effect, changed in place for the rest of the process."""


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
    # Whether a found package may name a repository of this machine is decided
    # where its entry is read; one that names none never reaches any.
    local = package_config.git_url.startswith("file://")
    return GitPolicy(allow_file_urls=local, timeout_seconds=timeout)


def tree_limits(package_config: PackageConfig) -> TreeLimits | None:
    """Return the bounds on what is fetched; none for a curated package."""
    if package_config.curated:
        return None
    return TreeLimits(
        max_bytes=FETCH_SETTINGS.max_repository_megabytes * _MEGABYTE,
        max_files=FETCH_SETTINGS.max_files,
        max_lean_file_bytes=FETCH_SETTINGS.max_lean_file_megabytes * _MEGABYTE,
    )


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


def _tag_order(tag: str) -> tuple[list[int], str]:
    """Order tags by the numbers in them, and by name where those agree."""
    return semver_key(tag), tag


def newest_tag(git_url: str, policy: GitPolicy = TRUSTED) -> str:
    """Return a repository's newest release tag, as the remote lists its tags.

    The remote is asked over the git protocol, which needs no account and
    has no hourly allowance, and works for a repository on any host.

    Args:
        git_url: Repository URL or path.
        policy: What git may do for this repository.

    Returns:
        The newest tag that looks like a version, or, if none does, the tag
        with the highest numbers in it.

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
    # A remote lists its tags by name, so ``nightly-1`` before ``nightly-2``.
    return select_latest_tag(sorted(tags, key=_tag_order, reverse=True))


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
    return newest_tag(package_config.git_url, policy)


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


def _require_curated_checkouts(
    package_configs: Sequence[PackageConfig], failed: dict[str, str], lean_root: Path
) -> None:
    """Refuse to go on without the sources of a package somebody chose.

    What was read from the other packages would pass for the whole index.

    Raises:
        RuntimeError: If a curated package could not be fetched and has no
            whole checkout from an earlier run.
    """
    missing = [
        config.name
        for config in package_configs
        if config.curated
        and config.name in failed
        and checkout_problem(
            source_directory(lean_root, config.name), git_policy(config)
        )
    ]
    if missing:
        reasons = "; ".join(f"{name}: {failed[name]}" for name in missing)
        raise RuntimeError(
            f"Could not fetch {', '.join(missing)}, and there is no earlier "
            f"checkout to read instead ({reasons})"
        )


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
            when there is no network, or if a curated package could not be
            fetched and has no checkout to read instead.
    """
    workers = max(1, FETCH_SETTINGS.parallel)
    with children_end_with_the_run(), ThreadPoolExecutor(workers) as pool:
        fetches = [
            pool.submit(_fetch_or_explain, config, lean_root)
            for config in package_configs
        ]
        # A signal can reach the process in any thread, and is handled in this
        # one, which does not notice it while it waits without an end.
        while wait(fetches, timeout=_POLL_SECONDS).not_done:
            pass
    outcomes = [fetch.result() for fetch in fetches]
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
    _require_curated_checkouts(package_configs, failed, lean_root)
    return report
