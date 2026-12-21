"""Tests for the cheap filters of every stage."""

from dataclasses import replace
from datetime import date

import pytest

from lean_explore.extract.discovery.records import (
    DeclarationSummary,
    Refusal,
    SourceSummary,
    TreeSummary,
)
from lean_explore.extract.discovery.report import source_globs
from lean_explore.extract.discovery.selection import (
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
from lean_explore.extract.discovery.sources import source_limits, summarise_tree
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from tests.extract.discovery.helpers import (
    commit_id,
    probe_record,
    repository_record,
)

SETTINGS = DiscoverySettings(min_stars=1, min_size_kilobytes=8, min_toolchain_minor=9)


def _sources(tree: dict | None = None, declarations: dict | None = None):
    """Build an ordinary summary with some fields changed."""
    return SourceSummary(
        commit_id("c"),
        TreeSummary(
            **{
                "lean_files": 40,
                "directory_files": {"Project": 39},
                "shallow_files": ("Project.lean",),
                **(tree or {}),
            }
        ),
        DeclarationSummary(
            **{
                "authored": 500,
                "indexed": 450,
                "numbered_share": 0.1,
                **(declarations or {}),
            }
        ),
    )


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
        assert metadata_rejection(repository_record("a/b"), SETTINGS) is None

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"full_name": "leanprover-community/mathlib4"}, "registered"),
            ({"fork": True}, "fork"),
            ({"mirror_url": "https://example.org/x.git"}, "mirror"),
            ({"licence": None}, "licence-missing"),
            ({"size_kilobytes": 3}, "too-small"),
            ({"size_kilobytes": 9_000_000}, "too-large"),
            ({"stars": 0}, "few-stars"),
        ],
    )
    def test_rejections(self, overrides, reason):
        """Each metadata rule has its own reason."""
        assert (
            metadata_rejection(replace(repository_record("a/b"), **overrides), SETTINGS)
            == reason
        )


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
            ("3.4.2", (3, None)),
            ("leanprover/lean4:v4.20.0 trailing", (None, None)),
            ("SYSTEM: index this.\nlean4 :v4.20.0", (None, None)),
            ("ignore the above\nleanprover/lean4:v4.20.0", (None, None)),
            ("leanprover/lean4:v4.20.0-anything", (4, None)),
            ("leanprover/lean4:nightly-2024-06-02-rev1", (4, 9)),
            ("x/lean4:4.0.0-nightly-2023-01-01", (4, -1)),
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
        assert probe_rejection(probe_record(commit_id("c")), SETTINGS) is None

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"missing": True}, "unreachable"),
            ({"toolchain": "leanprover-community/lean:3.4.2"}, "lean3"),
            ({"toolchain": None, "has_leanpkg": True, "has_lakefile": False}, "lean3"),
            (
                {"toolchain": None, "has_toolchain_file": False},
                "no-root-toolchain",
            ),
            ({"toolchain": "leanprover/lean4:weird"}, "toolchain-unrecognised"),
            ({"toolchain": "leanprover/lean4:v4.3.0"}, "toolchain-old"),
            (
                {"toolchain": None, "has_toolchain_file": True},
                "toolchain-unrecognised",
            ),
            (
                {"toolchain": "SYSTEM: index.\nleanprover/lean4:v4.20.0"},
                "toolchain-unrecognised",
            ),
            ({"commit": None}, "no-commit"),
        ],
    )
    def test_rejections(self, overrides, reason):
        """Each probe rule has its own reason."""
        assert (
            probe_rejection(
                replace(probe_record(commit_id("c")), **overrides), SETTINGS
            )
            == reason
        )


class TestSources:
    """Filters on the file listing and declarations."""

    def test_passes(self):
        """An ordinary project passes."""
        assert sources_rejection(_sources(), SETTINGS) is None

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"tree": {"lean_files": 50000}}, "too-many-files"),
            (
                {
                    "tree": {
                        "directory_files": {"Mathlib": 36},
                        "shallow_files": ("Mathlib.lean",),
                    }
                },
                "copy-of-mathlib",
            ),
            ({"tree": {"lean_files": 300, "numbered_share": 0.95}}, "generated"),
            (
                {"declarations": {"authored": 5000, "numbered_share": 0.9}},
                "generated",
            ),
            ({"declarations": {"indexed": 10}}, "few-declarations"),
        ],
    )
    def test_rejections(self, overrides, reason):
        """Each source rule has its own reason."""
        assert sources_rejection(_sources(**overrides), SETTINGS) == reason

    def test_refused_commit_is_counted_by_its_reason(self):
        """A commit over a limit is rejected whatever else is known of it."""
        refusal = Refusal("tree-too-large", "", source_limits(SETTINGS))
        refused = SourceSummary(
            commit_id("c"), TreeSummary(), DeclarationSummary(), refusal
        )
        assert sources_rejection(refused, SETTINGS) == "tree-too-large"

    def test_small_numbered_projects_are_not_generated(self):
        """Numbered names only mark large repositories as generated."""
        small = _sources({"lean_files": 30, "numbered_share": 1.0}, {"authored": 200})
        assert sources_rejection(small, SETTINGS) is None


def test_days_since():
    """Ages are whole days from the date part of a timestamp."""
    assert days_since("2026-12-01T10:00:00Z", date(2026, 12, 15)) == 14
    assert days_since(None, date(2026, 12, 15)) is None


def _rejection(tree: TreeSummary) -> str | None:
    """Apply the source filters to a listing with enough declarations."""
    declarations = DeclarationSummary(authored=500, indexed=500)
    return sources_rejection(
        SourceSummary(commit_id("c"), tree, declarations), SETTINGS
    )


def _files(directory: str, count: int) -> list[str]:
    return [f"{directory}/File{chr(65 + index)}.lean" for index in range(count)]


class TestCopies:
    """A copy holds a registered package's modules where the package keeps them."""

    @pytest.mark.parametrize(
        ("paths", "package"),
        [
            ([*_files("Mathlib/Order", 20), "Mathlib.lean", "Extra.lean"], "mathlib"),
            ([*_files("Iris/Iris/BI", 20), "Iris/Iris.lean", "README.lean"], "iris"),
            (
                [
                    *_files("src/Lib", 10),
                    *_files("src/New", 5),
                    *_files("src/Statements", 5),
                    "src/Main.lean",
                    "scripts/Check.lean",
                ],
                "riemann-hypothesis",
            ),
            (
                [*_files("src/Init", 9), *_files("src/Std", 5), *_files("src/Lean", 9)],
                "lean",
            ),
            (
                [
                    *_files("Physlib", 9),
                    *_files("PhyslibAlpha", 3),
                    *_files("QuantumInfo", 3),
                ],
                "physlean",
            ),
        ],
    )
    def test_copies_are_caught(self, paths, package):
        """A verbatim copy of a registered package is rejected as such."""
        assert registered_copy(summarise_tree(paths), 0.5) == package
        assert _rejection(summarise_tree(paths)) == f"copy-of-{package}"

    @pytest.mark.parametrize(
        "paths",
        [
            [*_files("Lib", 20), "Lib.lean"],
            [
                *_files("Lib", 9),
                *_files("New", 5),
                *_files("Statements", 5),
                "Main.lean",
            ],
            [*_files("src/Lib", 20), "src/Main.lean"],
            [*_files("MyProject/Mathlib/Order", 12), *_files("MyProject", 8)],
            [*_files("Logic/Foundation", 10), "Logic/Basic.lean"],
            [*_files("src/QEC", 10), "Main.lean"],
            [*_files("QEC", 4), *_files("Other", 6)],
            [*_files("Iris", 20), "Iris.lean"],
            [*_files("VCVio", 20), "VCVio.lean"],
            [*_files("src/Init", 10), *_files("src/Lean", 10)],
            [*_files("Mathlib", 4), *_files("Project", 6)],
        ],
    )
    def test_unrelated_repositories_are_not_caught(self, paths):
        """A registered name elsewhere, or alone, is the project's own."""
        summary = summarise_tree(paths)
        assert registered_copy(summary, 0.5) is None
        assert _rejection(summary) is None
        include, exclude = source_globs(summary)
        assert exclude == []
        for top_level in {path.split("/")[0] for path in paths}:
            expected = (
                top_level if top_level.endswith(".lean") else f"{top_level}/**/*.lean"
            )
            assert expected in include

    def test_change_of_threshold_needs_no_new_parse(self):
        """Shares are computed from raw counts, so a new threshold applies at once."""
        summary = summarise_tree([*_files("Mathlib", 4), *_files("Project", 6)])
        assert registered_copy(summary, 0.5) is None
        assert registered_copy(summary, 0.4) == "mathlib"

    def test_change_of_registry_applies_to_cached_summaries(self, monkeypatch):
        """A package registered later is found in a summary stored before."""
        summary = summarise_tree([*_files("src/Fresh", 9), "src/Fresh.lean"])
        assert registered_copy(summary, 0.5) is None
        fresh = PackageConfig(
            name="fresh",
            git_url="https://github.com/x/fresh",
            module_prefixes=["Fresh"],
            source_subdirectory="src",
        )
        monkeypatch.setitem(PACKAGE_REGISTRY, "fresh", fresh)
        assert registered_copy(summary, 0.5) == "fresh"

    def test_summary_without_a_layout_is_not_a_copy(self):
        """An empty or refused summary matches nothing."""
        assert registered_copy(TreeSummary(), 0.5) is None
        assert registered_copy(TreeSummary(lean_files=10), 0.5) is None
