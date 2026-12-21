"""Cheap filters that run before any language model sees a repository.

Each stage has one function that returns the reason a repository is rejected,
or None when it passes. The reasons are short identifiers, counted in the
funnel report.
"""

import re
from datetime import date

from lean_explore.extract.discovery.records import (
    ListedRepository,
    Probe,
    SourceSummary,
    TreeSummary,
)
from lean_explore.extract.discovery.sanitise import clean_toolchain
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY

REGISTERED_REPOSITORIES = {
    package.git_url.removeprefix("https://github.com/").lower(): name
    for name, package in PACKAGE_REGISTRY.items()
}
_LEAN4_RELEASE = re.compile(r"v?4\.(\d+)\.\d+(-rc\d+)?")
_LEAN4_PRERELEASE = re.compile(r"v?4\.0\.0-(m\d+|nightly-\d{4}-\d{2}-\d{2})")
_NIGHTLY = re.compile(r"nightly-(\d{4})-(\d{2})-(\d{2})(-rev\d+)?")
_FIRST_LEAN4_RELEASE = (2023, 9)
"""Lean v4.0.0 came out in September 2023; one minor release followed a month."""

_LICENCE_FAMILIES = (
    (("CC0-1.0", "Unlicense", "0BSD", "MIT-0", "WTFPL"), "public-domain"),
    (
        ("CC-BY-SA", "GPL", "LGPL", "AGPL", "MPL", "EPL", "EUPL", "CECILL", "OSL"),
        "copyleft",
    ),
    (("CC-BY", "LPPL", "OFL"), "attribution"),
)


def licence_family(spdx: str | None) -> str:
    """Group an SPDX identifier into a licence family."""
    if not spdx or spdx == "NOASSERTION":
        return "unknown"
    for prefixes, family in _LICENCE_FAMILIES:
        if any(spdx.startswith(prefix) for prefix in prefixes):
            return family
    return "permissive"


def licence_rejection(spdx: str | None, settings: DiscoverySettings) -> str | None:
    """Apply the licence policy: no licence, unknown, NonCommercial, NoDerivatives."""
    if not spdx:
        return "licence-missing"
    if spdx == "NOASSERTION":
        return "licence-unrecognised"
    if any(marker in spdx.upper() for marker in settings.excluded_licence_markers):
        return "licence-excluded"
    return None


def metadata_rejection(
    repository: ListedRepository, settings: DiscoverySettings
) -> str | None:
    """Filter on search metadata alone, before any further request."""
    if repository.key in REGISTERED_REPOSITORIES:
        return "registered"
    if repository.fork:
        return "fork"
    if repository.mirror_url:
        return "mirror"
    reason = licence_rejection(repository.licence, settings)
    if reason:
        return reason
    if repository.size_kilobytes < settings.min_size_kilobytes:
        return "too-small"
    if repository.size_kilobytes > settings.max_size_kilobytes:
        return "too-large"
    if repository.stars < settings.min_stars:
        return "few-stars"
    return None


def toolchain_version(toolchain: str | None) -> tuple[int | None, int | None]:
    """Read the Lean major version and the Lean 4 minor version of a toolchain.

    A Lean 4 nightly counts as the release of its month. A milestone before
    v4.0.0 counts as minor -1. ``stable`` counts as the newest release and is
    returned as a very large minor.

    The toolchain file is written by the repository's authors, so the whole
    text must have the form ``<origin>:<release>`` and the release must match
    a known form in full; anything else says nothing.

    Returns:
        ``(major, minor)``; either can be None when the toolchain says nothing.
    """
    toolchain = clean_toolchain(toolchain)
    if not toolchain:
        return None, None
    origin, _, version = toolchain.rpartition(":")
    if (not origin or origin.endswith("/lean")) and version.startswith("3."):
        return 3, None
    if "lean4" not in origin:
        return None, None
    release = _LEAN4_RELEASE.fullmatch(version)
    if release:
        return 4, int(release.group(1))
    if _LEAN4_PRERELEASE.fullmatch(version):
        return 4, -1
    nightly = _NIGHTLY.fullmatch(version)
    if nightly:
        year, month = int(nightly.group(1)), int(nightly.group(2))
        months = (year - _FIRST_LEAN4_RELEASE[0]) * 12 + month - _FIRST_LEAN4_RELEASE[1]
        return 4, max(months, -1)
    if version in ("stable", "latest"):
        return 4, 10**6
    return 4, None


def _package_files(package: PackageConfig, tree: TreeSummary) -> int:
    """Count the Lean files that sit where a registered package keeps its modules.

    The modules of a package with prefix ``P`` are the files below ``P/`` and
    the file ``P.lean``, in the package's source subdirectory when it has one.
    A directory of the same name anywhere else is not the package.

    Returns:
        The number of files at those positions, or 0 unless every prefix of
        the package is there.
    """
    shallow = set(tree.shallow_files)
    total = 0
    for prefix in package.module_prefixes:
        position = "/".join(filter(None, [package.source_subdirectory, prefix]))
        found = tree.directory_files.get(position, 0) + (f"{position}.lean" in shallow)
        if not found:
            return 0
        total += found
    return total


def registered_copy(tree: TreeSummary, copy_share: float) -> str | None:
    """Name the registered package that most of a repository's files repeat.

    The share is computed here, from the raw counts of the summary, so a
    change to the registered packages applies to summaries already cached.

    Args:
        tree: The Lean files of the repository.
        copy_share: Share of the Lean files above which the repository counts
            as a copy.

    Returns:
        The package whose module positions hold at least that share of the
        Lean files, or None.
    """
    if not tree.lean_files:
        return None
    for name, package in PACKAGE_REGISTRY.items():
        if _package_files(package, tree) / tree.lean_files >= copy_share:
            return name
    return None


def probe_rejection(probe: Probe, settings: DiscoverySettings) -> str | None:
    """Filter on the root listing and the Lake files."""
    if probe.missing:
        return "unreachable"
    major, minor = toolchain_version(probe.toolchain)
    if major == 3 or (probe.has_leanpkg and not probe.has_lakefile):
        return "lean3"
    if not probe.toolchain:
        if probe.has_toolchain_file:
            return "toolchain-unrecognised"
        return "no-root-toolchain"
    if major != 4 or minor is None:
        return "toolchain-unrecognised"
    if minor < settings.min_toolchain_minor:
        return "toolchain-old"
    if not probe.commit:
        return "no-commit"
    return None


def sources_rejection(
    sources: SourceSummary, settings: DiscoverySettings
) -> str | None:
    """Filter on the file listing and the parsed declarations."""
    tree, declarations = sources.tree, sources.declarations
    if sources.refusal:
        return sources.refusal.reason
    if tree.lean_files > settings.max_lean_files:
        return "too-many-files"
    copied = registered_copy(tree, settings.copy_share)
    if copied:
        return f"copy-of-{copied}"
    if tree.lean_files >= 200 and tree.numbered_share >= settings.generated_share:
        return "generated"
    if (
        declarations.authored >= 1000
        and declarations.numbered_share >= settings.generated_share
    ):
        return "generated"
    if declarations.indexed < settings.min_declarations:
        return "few-declarations"
    return None


def days_since(timestamp: str | None, today: date) -> int | None:
    """Return the number of days from an ISO timestamp to ``today``."""
    if not timestamp:
        return None
    return (today - date.fromisoformat(timestamp[:10])).days
