"""Cheap filters that run before any language model sees a repository.

Each stage has one function that returns the reason a repository is rejected,
or None when it passes. The reasons are short identifiers, counted in the
funnel report.
"""

import re
from datetime import date
from typing import Any

from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY

_CORE_PREFIXES = {"Init", "Std", "Lean"}
"""Lean's own module prefixes, too common as directory names to mark a copy."""

REGISTERED_REPOSITORIES = {
    package.git_url.removeprefix("https://github.com/").lower(): name
    for name, package in PACKAGE_REGISTRY.items()
}
REGISTERED_PREFIXES = {
    prefix: name
    for name, package in PACKAGE_REGISTRY.items()
    for prefix in package.module_prefixes
    if prefix not in _CORE_PREFIXES and not package.source_subdirectory
}
"""Module prefix of each registered package that marks a copy of it.

A package that keeps its modules in a subdirectory is left out: a copy of it
would not hold them at the root, and its prefixes can be as common as ``Lib``
or ``Main``.
"""

_LEAN4_RELEASE = re.compile(r"v?4\.(\d+)\.\d+(-rc\d+)?$")
_LEAN4_PRERELEASE = re.compile(r"v?4\.0\.0-(m|nightly)")
_NIGHTLY = re.compile(r"nightly-(\d{4})-(\d{2})-(\d{2})")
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
    record: dict[str, Any], settings: DiscoverySettings
) -> str | None:
    """Filter on search metadata alone, before any further request."""
    if record["key"] in REGISTERED_REPOSITORIES:
        return "registered"
    if record.get("fork"):
        return "fork"
    if record.get("mirror_url"):
        return "mirror"
    reason = licence_rejection(record.get("licence"), settings)
    if reason:
        return reason
    if record.get("size_kilobytes", 0) < settings.min_size_kilobytes:
        return "too-small"
    if record.get("stars", 0) < settings.min_stars:
        return "few-stars"
    return None


def toolchain_version(toolchain: str | None) -> tuple[int | None, int | None]:
    """Read the Lean major version and the Lean 4 minor version of a toolchain.

    A Lean 4 nightly counts as the release of its month. A milestone before
    v4.0.0 counts as minor -1. ``stable`` counts as the newest release and is
    returned as a very large minor.

    Returns:
        ``(major, minor)``; either can be None when the toolchain says nothing.
    """
    if not toolchain:
        return None, None
    _, _, version = toolchain.strip().rpartition(":")
    if "lean:3" in toolchain or version.startswith("3."):
        return 3, None
    if "lean4" not in toolchain:
        return None, None
    release = _LEAN4_RELEASE.match(version)
    if release:
        return 4, int(release.group(1))
    if _LEAN4_PRERELEASE.match(version):
        return 4, -1
    nightly = _NIGHTLY.search(version)
    if nightly:
        year, month = int(nightly.group(1)), int(nightly.group(2))
        months = (year - _FIRST_LEAN4_RELEASE[0]) * 12 + month - _FIRST_LEAN4_RELEASE[1]
        return 4, max(months, -1)
    if version in ("stable", "latest"):
        return 4, 10**6
    return 4, None


def registered_copy(entries: list[str]) -> str | None:
    """Name the registered package whose root module a root listing repeats."""
    names = set(entries)
    for prefix, package in REGISTERED_PREFIXES.items():
        if prefix in names and f"{prefix}.lean" in names:
            return package
    return None


def probe_rejection(probe: dict[str, Any], settings: DiscoverySettings) -> str | None:
    """Filter on the root listing and the Lake files."""
    if probe.get("missing"):
        return "unreachable"
    major, minor = toolchain_version(probe.get("toolchain"))
    if major == 3 or (probe.get("has_leanpkg") and not probe.get("has_lakefile")):
        return "lean3"
    if not probe.get("toolchain"):
        return "no-root-toolchain"
    if major != 4 or minor is None:
        return "toolchain-unrecognised"
    if minor < settings.min_toolchain_minor:
        return "toolchain-old"
    copied = registered_copy(probe.get("root_entries") or [])
    if copied:
        return f"copy-of-{copied}"
    return None


def sources_rejection(
    summary: dict[str, Any], settings: DiscoverySettings
) -> str | None:
    """Filter on the file listing and the parsed declarations."""
    if summary.get("error"):
        return summary["error"]
    if summary["lean_files"] > settings.max_lean_files:
        return "too-many-files"
    copies = summary.get("registered_shares") or {}
    for package, share in copies.items():
        if share >= settings.copy_share:
            return f"copy-of-{package}"
    if summary["lean_files"] >= 200 and (
        summary["numbered_file_share"] >= settings.generated_share
    ):
        return "generated"
    if summary["declarations"] >= 1000 and (
        summary["numbered_name_share"] >= settings.generated_share
    ):
        return "generated"
    if summary.get("indexed_declarations", 0) < settings.min_declarations:
        return "few-declarations"
    return None


def days_since(timestamp: str | None, today: date) -> int | None:
    """Return the number of days from an ISO timestamp to ``today``."""
    if not timestamp:
        return None
    return (today - date.fromisoformat(timestamp[:10])).days
