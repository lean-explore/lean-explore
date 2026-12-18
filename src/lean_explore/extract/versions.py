"""Tell what an in-place update would be made from, and whether to trust it.

An update records the commit each package was read at, with the settings it
was read with, and the prompt version its descriptions were checked against.
It parses nothing while those are unchanged, and refuses a checkout that is
not the whole of its commit.
"""

import hashlib
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lean_explore.extract.informalize import prompt
from lean_explore.extract.packages.config import ExtractionMethod, PackageConfig
from lean_explore.extract.packages.registry import (
    BUILT_IN_PACKAGES,
    PACKAGE_REGISTRY,
)
from lean_explore.extract.source.fetch import (
    git_policy,
    read_commit,
    source_directory,
)
from lean_explore.extract.source.git import GitError, run_git

_CHECKS_AT_ONCE = 8
"""Checkouts looked at together; each is two short git commands."""

PROMPT_KEY = "(informalization prompt)"
"""State key of the prompt version the descriptions were checked against.

A new prompt version changes every fingerprint, so it has to bring about an
update even when no package has moved. No package can have this name.
"""


def current_versions(lean_root: Path) -> dict[str, str]:
    """Read what the next update would be made from.

    Args:
        lean_root: Root directory containing the package workspaces.

    Returns:
        For every source package whose sources are fetched, by registry
        name, its commit with a digest of the settings it is read with; and
        the prompt version under ``PROMPT_KEY``. A clone that has no commit
        checked out, as one left by a fetch that failed, is not fetched.
        The commits are read from the clones' files, without running git.
    """
    versions = {PROMPT_KEY: prompt.PROMPT_VERSION}
    for name, configuration in PACKAGE_REGISTRY.items():
        directory = source_directory(lean_root, name)
        if (
            configuration.extraction is not ExtractionMethod.SOURCE
            or not (directory / ".git").exists()
        ):
            continue
        try:
            commit = read_commit(directory)
        except RuntimeError:
            continue
        versions[name] = f"{commit} {_read_as(configuration)}"
    return versions


def _read_as(configuration: PackageConfig) -> str:
    """Digest the settings that decide what is read from a package's commit.

    The address appears in every source link, and the prefixes and the
    subdirectory decide which files are modules, so a change to any of them
    needs the package read again although its commit is the same. So do
    the path globs and a pinned ref, which only some packages have: they are
    left out of the digest of a package without them, whose digest is then
    the one recorded before they existed.

    The dependencies decide which files give the package its notation and
    names, so they need it read again too. They are left out for a package
    that has the dependencies the built-in list gives it, for the same
    reason: its digest stays the one already recorded.
    """
    settings: list[object] = [
        configuration.git_url,
        configuration.module_prefixes,
        configuration.source_subdirectory,
    ]
    if configuration.include or configuration.git_ref:
        settings += [configuration.include, configuration.git_ref]
    built_in = BUILT_IN_PACKAGES.get(configuration.name)
    if built_in is None or built_in.depends_on != configuration.depends_on:
        settings.append(configuration.depends_on)
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:12]


def incomplete_checkouts(lean_root: Path, packages: Iterable[str]) -> list[str]:
    """Find the fetched packages whose checkout is not the whole commit.

    Args:
        lean_root: Root directory containing the package workspaces.
        packages: Registry names of the packages to look at.

    Returns:
        The packages whose checkout is sparse, or has tracked files that
        are missing or modified. What is read from such a checkout is not
        what the recorded commit holds.
    """
    names = list(packages)
    with ThreadPoolExecutor(max_workers=_CHECKS_AT_ONCE) as pool:
        complete = list(pool.map(lambda name: _is_complete(lean_root, name), names))
    return [name for name, whole in zip(names, complete, strict=True) if not whole]


def _is_complete(lean_root: Path, name: str) -> bool:
    """Whether a package's checkout is the whole of its commit.

    A clone that git cannot read is not.
    """
    directory = source_directory(lean_root, name)
    policy = git_policy(PACKAGE_REGISTRY[name])
    try:
        sparse = run_git(
            ["config", "--default", "false", "core.sparseCheckout"], directory, policy
        )
        changed = run_git(
            ["status", "--porcelain", "--untracked-files=no"], directory, policy
        )
    except GitError:
        return False
    return sparse != "true" and not changed


def all_versioned(versions: dict[str, str]) -> bool:
    """Whether a commit is known for every package that could be extracted.

    A package read from doc-gen4 output has no recorded commit, so with one
    in the registry an update can never be skipped.
    """
    return all(
        configuration.extraction is ExtractionMethod.SOURCE
        for configuration in PACKAGE_REGISTRY.values()
    ) and any(name != PROMPT_KEY for name in versions)


def commits(versions: dict[str, str]) -> dict[str, str]:
    """Return the package commits among the recorded versions."""
    return {name: commit for name, commit in versions.items() if name != PROMPT_KEY}
