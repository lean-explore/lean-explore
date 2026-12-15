"""Tests for the cheap filters of every stage."""

from datetime import date

import pytest

from lean_explore.extract.discovery.filters import (
    days_since,
    licence_family,
    licence_rejection,
    metadata_rejection,
    probe_rejection,
    registered_copy,
    sources_rejection,
    toolchain_version,
)
from lean_explore.extract.discovery.settings import DiscoverySettings

SETTINGS = DiscoverySettings(min_stars=1, min_size_kilobytes=8, min_toolchain_minor=9)


def _record(**overrides) -> dict:
    record = {
        "key": "someone/project",
        "fork": False,
        "mirror_url": None,
        "licence": "MIT",
        "size_kilobytes": 200,
        "stars": 3,
    }
    return {**record, **overrides}


def _probe(**overrides) -> dict:
    probe = {
        "toolchain": "leanprover/lean4:v4.20.0",
        "has_lakefile": True,
        "has_leanpkg": False,
        "root_entries": ["Project.lean", "Project", "lakefile.toml"],
    }
    return {**probe, **overrides}


def _sources(**overrides) -> dict:
    sources = {
        "lean_files": 40,
        "declarations": 500,
        "indexed_declarations": 450,
        "registered_shares": {},
        "numbered_file_share": 0.0,
        "numbered_name_share": 0.1,
    }
    return {**sources, **overrides}


class TestLicences:
    """The licence policy and licence families."""

    @pytest.mark.parametrize(
        ("spdx", "reason"),
        [
            ("MIT", None),
            ("Apache-2.0", None),
            ("GPL-3.0", None),
            ("CC-BY-SA-4.0", None),
            ("CC0-1.0", None),
            (None, "licence-missing"),
            ("NOASSERTION", "licence-unrecognised"),
            ("CC-BY-NC-4.0", "licence-excluded"),
            ("CC-BY-NC-SA-4.0", "licence-excluded"),
            ("CC-BY-ND-4.0", "licence-excluded"),
        ],
    )
    def test_policy(self, spdx, reason):
        """Unlicensed, unrecognised, NonCommercial and NoDerivatives are out."""
        assert licence_rejection(spdx, SETTINGS) == reason

    @pytest.mark.parametrize(
        ("spdx", "family"),
        [
            ("MIT", "permissive"),
            ("BSD-3-Clause", "permissive"),
            ("Unlicense", "public-domain"),
            ("LGPL-2.1", "copyleft"),
            ("CC-BY-SA-4.0", "copyleft"),
            ("CC-BY-4.0", "attribution"),
            ("LPPL-1.3c", "attribution"),
            ("NOASSERTION", "unknown"),
            (None, "unknown"),
        ],
    )
    def test_family(self, spdx, family):
        """Families group SPDX identifiers for the registry."""
        assert licence_family(spdx) == family


class TestMetadata:
    """Filters on search metadata."""

    def test_passes(self):
        """An ordinary licensed repository passes."""
        assert metadata_rejection(_record(), SETTINGS) is None

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"key": "leanprover-community/mathlib4"}, "registered"),
            ({"fork": True}, "fork"),
            ({"mirror_url": "https://example.org/x.git"}, "mirror"),
            ({"licence": None}, "licence-missing"),
            ({"size_kilobytes": 3}, "too-small"),
            ({"stars": 0}, "few-stars"),
        ],
    )
    def test_rejections(self, overrides, reason):
        """Each metadata rule has its own reason."""
        assert metadata_rejection(_record(**overrides), SETTINGS) == reason


class TestToolchains:
    """Reading toolchain versions."""

    @pytest.mark.parametrize(
        ("toolchain", "version"),
        [
            ("leanprover/lean4:v4.9.0", (4, 9)),
            ("leanprover/lean4:v4.37.0-rc1\n", (4, 37)),
            ("leanprover/lean4:4.12.0", (4, 12)),
            ("leanprover/lean4:v4.0.0-m5", (4, -1)),
            ("leanprover/lean4:nightly-2023-05-16", (4, -1)),
            ("leanprover/lean4-nightly:nightly-2024-06-02", (4, 9)),
            ("leanprover/lean4:stable", (4, 10**6)),
            ("leanprover/lean4:custom", (4, None)),
            ("leanprover-community/lean:3.51.1", (3, None)),
            ("something-else", (None, None)),
            ("", (None, None)),
            (None, (None, None)),
        ],
    )
    def test_version(self, toolchain, version):
        """Releases, milestones, nightlies and Lean 3 are told apart."""
        assert toolchain_version(toolchain) == version


class TestProbe:
    """Filters on the root listing and Lake files."""

    def test_passes(self):
        """A recent Lean 4 project passes."""
        assert probe_rejection(_probe(), SETTINGS) is None

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"missing": True}, "unreachable"),
            ({"toolchain": "leanprover-community/lean:3.4.2"}, "lean3"),
            ({"toolchain": None, "has_leanpkg": True, "has_lakefile": False}, "lean3"),
            ({"toolchain": None}, "no-root-toolchain"),
            ({"toolchain": "leanprover/lean4:weird"}, "toolchain-unrecognised"),
            ({"toolchain": "leanprover/lean4:v4.3.0"}, "toolchain-old"),
            (
                {"root_entries": ["Mathlib", "Mathlib.lean", "lakefile.lean"]},
                "copy-of-mathlib",
            ),
        ],
    )
    def test_rejections(self, overrides, reason):
        """Each probe rule has its own reason."""
        assert probe_rejection(_probe(**overrides), SETTINGS) == reason

    def test_registered_copy_needs_directory_and_root_file(self):
        """A lone ``Mathlib`` directory is not enough to call a copy."""
        assert registered_copy(["Mathlib", "Project.lean"]) is None
        assert registered_copy(["FLT", "FLT.lean"]) == "flt"


class TestSources:
    """Filters on the file listing and declarations."""

    def test_passes(self):
        """An ordinary project passes."""
        assert sources_rejection(_sources(), SETTINGS) is None

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"error": "fetch-failed"}, "fetch-failed"),
            ({"lean_files": 50000}, "too-many-files"),
            ({"registered_shares": {"mathlib": 0.9}}, "copy-of-mathlib"),
            ({"lean_files": 300, "numbered_file_share": 0.95}, "generated"),
            ({"declarations": 5000, "numbered_name_share": 0.9}, "generated"),
            ({"indexed_declarations": 10}, "few-declarations"),
        ],
    )
    def test_rejections(self, overrides, reason):
        """Each source rule has its own reason."""
        assert sources_rejection(_sources(**overrides), SETTINGS) == reason

    def test_small_numbered_projects_are_not_generated(self):
        """Numbered names only mark large repositories as generated."""
        small = _sources(lean_files=30, numbered_file_share=1.0, declarations=200)
        assert sources_rejection(small, SETTINGS) is None


def test_days_since():
    """Ages are whole days from the date part of a timestamp."""
    assert days_since("2026-12-01T10:00:00Z", date(2026, 12, 15)) == 14
    assert days_since(None, date(2026, 12, 15)) is None
