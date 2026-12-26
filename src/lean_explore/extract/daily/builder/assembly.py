"""Lay out the build server's work directory and assemble versions in it."""

import logging
import shutil
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract.daily.versions import (
    DATABASE_NAME,
    VERSION_PATTERN,
    Manifest,
    PackageRecord,
    snapshot_database,
    write_manifest,
    write_size,
)
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.registry_entry import RegistryPackage
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.source.reader import fetched_package_files

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkLayout:
    """Paths inside the build server's work directory.

    Attributes:
        root: The work directory, which also holds the run lock.
    """

    root: Path

    @property
    def lean_root(self) -> Path:
        """Clones, one per package, at ``<name>/source``."""
        return self.root / "lean"

    @property
    def extraction(self) -> Path:
        """Directory of the working database, which is updated in place."""
        return self.root / "extraction"

    @property
    def builds(self) -> Path:
        """Built versions, one directory each."""
        return self.root / "builds"

    @property
    def state_file(self) -> Path:
        """What the last completed build was made from."""
        return self.root / "state.json"

    def database(self, version: str | None) -> Path | None:
        """Return the database of a built version, if it is still kept."""
        if version is None:
            return None
        path = self.builds / version / DATABASE_NAME
        return path if path.is_file() else None


def manifest_packages(
    packages: Sequence[RegistryPackage],
    sources: dict[str, str],
    left_out: Collection[str],
) -> list[PackageRecord]:
    """Describe each package of a version: where it is and what was read.

    No commit is given for a package that was left out: its declarations are
    those of an earlier one.
    """
    registered = {package.name: package for package in packages}
    described = []
    for name, configuration in PACKAGE_REGISTRY.items():
        entry: PackageRecord = {"name": name, "repo": configuration.git_url}
        if name in sources and name not in left_out:
            entry["commit"] = sources[name].split()[0]
        if name in registered:
            entry["ref"] = registered[name].ref
            entry["licence"] = registered[name].licence
        described.append(entry)
    return described


def write_version(
    layout: WorkLayout,
    version: str,
    manifest: Manifest,
) -> Path:
    """Copy the working database into a new version directory, and count it.

    The version is made under a hidden name and renamed when its manifest
    is written, so a directory with a version's name is complete.

    Args:
        layout: Paths of the work directory.
        version: Name of the version.
        manifest: Its manifest, without the files.

    Returns:
        The version's directory.
    """
    partial = layout.builds / f".{version}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    snapshot_database(layout.extraction / DATABASE_NAME, partial / DATABASE_NAME)
    files = [
        path
        for name in get_extraction_order()
        for path in fetched_package_files(layout.lean_root, PACKAGE_REGISTRY[name])
    ]
    write_size(partial, partial / DATABASE_NAME, files)
    write_manifest(partial, manifest)
    final = layout.builds / version
    partial.rename(final)
    return final


def prune_builds(layout: WorkLayout, keep: int) -> list[str]:
    """Delete the oldest built versions beyond the newest ``keep``.

    Args:
        layout: Paths of the work directory.
        keep: How many of the newest versions to keep, at least one.

    Returns:
        The versions deleted. Directories of versions that were never
        completed are deleted too.
    """
    for leftover in layout.builds.glob(".*.partial"):
        shutil.rmtree(leftover)
    kept = sorted(
        path.name
        for path in layout.builds.iterdir()
        if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
    )
    removed = kept[: max(len(kept) - max(keep, 1), 0)]
    for version in removed:
        shutil.rmtree(layout.builds / version)
        logger.info("Deleted old build %s", version)
    return removed
