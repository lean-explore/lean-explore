"""Tests for what is known about packages, and for finding them."""

import pytest

from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.library import expand_package_names
from lean_explore.library.catalog import CATALOG, find_package, match_packages


def _found(query: str) -> list[str]:
    return [entry.name for entry in match_packages(query, CATALOG)]


def test_the_catalog_describes_every_extracted_package():
    """A package added to the registry needs an entry with the same libraries."""
    extracted = {
        frozenset(package.module_prefixes) for package in PACKAGE_REGISTRY.values()
    }
    assert {frozenset(entry.libraries) for entry in CATALOG} == extracted


def test_no_library_or_name_is_claimed_twice():
    """Every library belongs to one package."""
    libraries = [library for entry in CATALOG for library in entry.libraries]
    assert len(libraries) == len(set(libraries))
    assert len({entry.name for entry in CATALOG}) == len(CATALOG)


@pytest.mark.parametrize(
    ("query", "first"),
    [
        ("Mathlib", "Mathlib"),
        ("tau ceti", "Tau Ceti"),
        ("TauCeti", "Tau Ceti"),
        ("leanprover-community/mathlib4", "Mathlib"),
        ("HashSig", "VCVio"),
        ("physics", "Physlib"),
        ("quantum error correction", "QECLean"),
    ],
)
def test_a_query_finds_its_package_first(query: str, first: str):
    """Names, libraries, repositories, and topics all find a package."""
    assert _found(query)[0] == first


def test_a_topic_finds_every_package_about_it():
    """Forms of a word match: cryptography, cryptographic."""
    assert _found("cryptography") == ["VCVio", "ArkLib"]


def test_every_word_must_match():
    """A package about only half of the query is not a match."""
    assert _found("quantum cooking") == []


def test_find_package_ignores_an_empty_name():
    """Punctuation alone names nothing."""
    assert find_package("--") is None


@pytest.mark.parametrize(
    ("names", "expanded"),
    [
        (None, None),
        ([], None),
        (["Lean core"], ["Init", "Std", "Lean"]),
        (["Std"], ["Std"]),
        (["VCVio"], ["VCVio", "HashSig", "LatticeCrypto", "ToMathlib"]),
        (["FormalConjectures"], ["FormalConjectures"]),
        (["mathlib", "Mathlib", "Other"], ["Mathlib", "Other"]),
    ],
)
def test_expand_package_names(names, expanded):
    """Packages become their libraries; other names stay as they are."""
    assert expand_package_names(names) == expanded


def test_expand_package_names_can_keep_to_a_library():
    """A name of both a package and a library can mean only the library."""
    names = expand_package_names(["VCVio", "Lean core"], prefer_libraries=True)
    assert names == ["VCVio", "Init", "Std", "Lean"]
    # A library that no entry claims is not taken for a package like it.
    assert expand_package_names(["LeanCore"], prefer_libraries=True) == ["LeanCore"]
