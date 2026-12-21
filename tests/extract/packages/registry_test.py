"""Tests for the package registry."""

import pytest

from lean_explore.extract.ownership import package_by_prefix
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY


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
def test_package_by_prefix(module, package):
    """A module belongs to the package with one of its prefixes, if any."""
    assert package_by_prefix()(module) == package


def test_riemann_hypothesis_modules_are_below_src():
    """The package's modules are named from the repository's src directory."""
    configuration = PACKAGE_REGISTRY["riemann-hypothesis"]

    assert configuration.source_subdirectory == "src"
    assert configuration.depends_on == ["mathlib", "tauceti"]


class TestFileSelection:
    """Which files a package with path globs indexes."""

    def _package(self, **fields) -> PackageConfig:
        return PackageConfig(name="p", git_url="u", module_prefixes=[], **fields)

    def test_lakefile_is_never_a_module_at_any_depth(self):
        """Lake's configuration is not a source of the package."""
        package = self._package(include=["**/*.lean"])

        assert not package.should_include_file("lakefile", "lakefile.lean")
        assert not package.should_include_file("Sub.lakefile", "Sub/lakefile.lean")
        assert package.should_include_file("Sub.Main", "Sub/Main.lean")
        assert not package.should_include_module("Sub.lakefile")

    def test_directory_with_a_dot_is_matched_by_its_real_path(self):
        """A glob is matched against the path on disk, not one made from the name."""
        package = self._package(include=["v1.2/**"], source_subdirectory="src")

        assert package.should_include_file("v1.2.Main", "v1.2/Main.lean") is False
        package = self._package(include=["src/v1.2/**"], source_subdirectory="src")
        assert package.should_include_file("v1.2.Main", "v1.2/Main.lean")
        assert not package.should_include_file("v1.2.Main", "v1/2/Main.lean")

    def test_prefixes_alone_decide_without_globs(self):
        """The built-in packages are selected as they always were."""
        mathlib = PACKAGE_REGISTRY["mathlib"]

        assert mathlib.should_include_file("Mathlib.A", "anything/else.lean")
        assert mathlib.should_include_file("Mathlib.lakefile", "Mathlib/lakefile.lean")
        assert not mathlib.should_include_file("Archive.A", "Archive/A.lean")
