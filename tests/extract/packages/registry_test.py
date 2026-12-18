"""Tests for the package registry."""

import dataclasses

import pytest

from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    package_lookup,
    package_of_module,
)


@pytest.mark.parametrize(
    "module, package",
    [
        ("Mathlib.Data.List.Basic", "mathlib"),
        ("Mathlib", "mathlib"),
        ("Init.Core", "lean"),
        ("Lean.Elab.Command", "lean"),
        ("TauCeti.Basic", "tauceti"),
        ("New.Zeta", "riemann-hypothesis"),
        ("LeanSearchClient.Basic", None),
        ("Elsewhere", None),
    ],
)
def test_package_of_module(module, package):
    """A module belongs to the package with one of its prefixes, if any."""
    assert package_of_module(module) == package


def test_riemann_hypothesis_modules_are_below_src():
    """The package's modules are named from the repository's src directory."""
    configuration = PACKAGE_REGISTRY["riemann-hypothesis"]

    assert configuration.source_subdirectory == "src"
    assert configuration.depends_on == ["mathlib", "tauceti"]


class TestPackageLookup:
    """Finding the package of a declaration from its link and module."""

    def test_link_decides_before_the_module(self):
        """The repository a declaration was read from is its package."""
        lookup = package_lookup()
        link = "https://github.com/leanprover/cslib/blob/abc/Main.lean#L1-L2"

        assert lookup("Main", link) == "cslib"
        assert lookup("Mathlib.Data.List", link) == "cslib"

    def test_unknown_link_falls_back_to_the_module_prefix(self):
        """A link to no registered repository leaves it to the prefixes."""
        lookup = package_lookup()

        assert lookup("Mathlib.A", "https://example.com/aaa/A") == "mathlib"
        assert lookup("Mathlib.A", None) == "mathlib"
        assert lookup("Elsewhere", "https://example.com/aaa/A") is None

    def test_address_is_matched_whole_and_without_git_suffix(self, registry):
        """A repository whose address begins like another is not that one."""
        registry["mathlib"] = dataclasses.replace(
            registry["mathlib"], git_url="https://example.org/owner/math.git/"
        )
        lookup = package_lookup()

        assert lookup("X", "https://example.org/owner/math/blob/c/X.lean") == "mathlib"
        assert (
            lookup("X", "https://example.org/owner/mathematics/blob/c/X.lean") is None
        )

    def test_package_that_indexes_every_file_claims_no_module(self, registry):
        """Only its links tell which declarations such a package has."""
        registry["found"] = PackageConfig(
            name="found",
            git_url="https://example.org/owner/found",
            module_prefixes=[],
            include=["**/*.lean"],
        )
        lookup = package_lookup()

        assert lookup("Main", "https://example.org/owner/found/blob/c/Main.lean") == (
            "found"
        )
        assert lookup("Main", "https://example.org/gone/blob/c/Main.lean") == (
            "riemann-hypothesis"
        )
        assert lookup("Anything", None) is None
