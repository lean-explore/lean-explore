"""Fetch the sources of packages that are extracted without a build.

A source package is a plain shallow git clone at ``lean/<package>/source``. It
is checked out at the ref the package pins, or else the one chosen by its
version strategy, and is never built, so neither Lake nor a Lean toolchain is
needed. Git runs no code of a repository it clones: hooks are not cloned and
no submodule is fetched.
"""

import logging
import re
import subprocess
from pathlib import Path

from lean_explore.extract.packages.config import PackageConfig, VersionStrategy
from lean_explore.extract.packages.github import fetch_latest_tag

logger = logging.getLogger(__name__)

_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def source_directory(lean_root: Path, package_name: str) -> Path:
    """Return the directory that holds a source package's clone.

    Args:
        lean_root: Root directory containing the package workspaces.
        package_name: Registry name of the package.

    Returns:
        The clone directory, ``<lean_root>/<package_name>/source``.
    """
    return lean_root / package_name / "source"


def run_git(arguments: list[str], cwd: Path | None = None) -> str:
    """Run a git command and return its standard output.

    Args:
        arguments: Arguments after ``git``.
        cwd: Directory to run the command in.

    Returns:
        The command's standard output, stripped.

    Raises:
        RuntimeError: If git exits with a non-zero status.
    """
    result = subprocess.run(
        ["git", *arguments], cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def checkout_sources(git_url: str, git_ref: str, directory: Path) -> None:
    """Clone a repository at a ref, or move an existing clone to that ref.

    Args:
        git_url: Repository URL or path.
        git_ref: Branch, tag or full commit hash to check out.
        directory: Clone directory.

    Raises:
        ValueError: If the ref or the address would be read by git as an
            option.
    """
    if git_ref.startswith("-") or git_url.startswith("-"):
        raise ValueError(f"Refusing to pass {git_ref!r} of {git_url!r} to git")
    if _COMMIT_HASH.fullmatch(git_ref) and not (directory / ".git").exists():
        # ``clone --branch`` takes a branch or a tag; a commit is fetched
        # into an empty repository instead.
        directory.mkdir(parents=True, exist_ok=True)
        run_git(["init", "--quiet"], cwd=directory)
        run_git(["remote", "add", "origin", git_url], cwd=directory)
    if (directory / ".git").exists():
        # From the configured address, not the clone's remote: a package
        # that moved to another repository is fetched from the new one.
        run_git(["remote", "set-url", "origin", git_url], cwd=directory)
        run_git(["fetch", "--depth", "1", "origin", git_ref], cwd=directory)
        run_git(["checkout", "--force", "--detach", "FETCH_HEAD"], cwd=directory)
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    run_git(["clone", "--depth", "1", "--branch", git_ref, git_url, str(directory)])


def read_commit(directory: Path) -> str:
    """Return the commit that a source clone has checked out.

    Args:
        directory: Clone directory.

    Returns:
        The full commit hash of ``HEAD``.
    """
    return run_git(["rev-parse", "HEAD"], cwd=directory)


def default_branch(git_url: str) -> str:
    """Return the name of a repository's default branch.

    Args:
        git_url: Repository URL or path.

    Returns:
        The branch that the remote's ``HEAD`` points to.

    Raises:
        RuntimeError: If the remote does not say what its ``HEAD`` points to.
    """
    listing = run_git(["ls-remote", "--symref", git_url, "HEAD"])
    for line in listing.splitlines():
        if line.startswith("ref: refs/heads/"):
            return line.split()[1].removeprefix("refs/heads/")
    raise RuntimeError(f"Could not find the default branch of {git_url}")


def package_ref(package_config: PackageConfig) -> str:
    """Return the branch or tag a source package is extracted at.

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
    if package_config.version_strategy is VersionStrategy.LATEST:
        return default_branch(package_config.git_url)
    return fetch_latest_tag(package_config.git_url)


def fetch_package_sources(package_config: PackageConfig, lean_root: Path) -> Path:
    """Fetch a source package at its pinned ref or its version strategy's.

    Args:
        package_config: Configuration of the package.
        lean_root: Root directory containing the package workspaces.

    Returns:
        The clone directory.
    """
    git_ref = package_ref(package_config)
    directory = source_directory(lean_root, package_config.name)
    logger.info("[%s] Fetching sources at %s", package_config.name, git_ref)
    checkout_sources(package_config.git_url, git_ref, directory)
    logger.info(
        "[%s] Sources at commit %s", package_config.name, read_commit(directory)
    )
    return directory
