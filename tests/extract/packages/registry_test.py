"""Tests for the package registry."""

import pytest

from lean_explore.extract.packages.registry import PACKAGE_REGISTRY, package_of_module


@pytest.mark.parametrize(
    "module, package",
    [
        ("Mathlib.Data.List.Basic", "mathlib"),
        ("Mathlib", "mathlib"),
        ("Init.Core", "lean"),
        ("Lean.Elab.Command", "lean"),
        ("TauCeti.Basic", "tauceti"),
        ("MathEconLib", "matheconlib"),
        ("MathEconLib.RevealedPreference.Afriat", "matheconlib"),
        ("MathEconLibExamples.GameTheory.MatchingPennies", None),
        ("MathEconLibTest.Mechanism.PostedPriceGames", None),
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
