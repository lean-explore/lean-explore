"""What is known about each package besides its declarations.

A package is a project such as Mathlib or Lean itself. Its files belong to one
or more libraries, the first part of their module names: Lean's are Init, Lean,
and Std. The index stores only module names, so the catalog says which
libraries make up a package and what the package is about. A library that no
entry claims is shown as a package of its own, so a package that is indexed
before it is described here can still be found.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CatalogEntry:
    """One package."""

    name: str
    """The name shown to people, e.g., 'Lean core'."""

    libraries: tuple[str, ...]
    """The first parts of its module names, the main one first."""

    summary: str = ""
    """What it is, in a few words."""

    topics: tuple[str, ...] = ()
    """What it covers, in words a search for a package may use."""

    repository: str | None = None
    """Its repository on GitHub, as 'owner/name'."""


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        "Mathlib",
        ("Mathlib",),
        "Lean's library of mathematics",
        (
            "algebra",
            "analysis",
            "topology",
            "number theory",
            "geometry",
            "category theory",
            "measure theory",
            "probability",
            "combinatorics",
            "linear algebra",
            "order theory",
            "set theory",
            "logic",
        ),
        "leanprover-community/mathlib4",
    ),
    CatalogEntry(
        "Lean core",
        ("Init", "Std", "Lean"),
        "The language and its standard library",
        ("data structures", "metaprogramming", "tactics", "compiler", "programming"),
        "leanprover/lean4",
    ),
    CatalogEntry(
        "Batteries",
        ("Batteries",),
        "Extended standard library",
        ("data structures", "programming"),
        "leanprover-community/batteries",
    ),
    CatalogEntry(
        "CSLib",
        ("Cslib",),
        "Automata, lambda calculus, logics, and more",
        ("computer science", "computability", "semantics", "algorithms"),
        "leanprover/cslib",
    ),
    CatalogEntry(
        "Physlib",
        ("Physlib", "PhyslibAlpha", "QuantumInfo"),
        "Mechanics, relativity, quantum theory, and more",
        ("physics", "quantum information", "particle physics"),
        "leanprover-community/physlib",
    ),
    CatalogEntry(
        "Aesop",
        ("Aesop",),
        "Automatic proof search",
        ("tactics", "automation"),
        "leanprover-community/aesop",
    ),
    CatalogEntry(
        "Qq",
        ("Qq",),
        "Typed quotations for writing tactics",
        ("metaprogramming",),
        "leanprover-community/quote4",
    ),
    CatalogEntry(
        "Plausible",
        ("Plausible",),
        "Finds counterexamples by testing",
        ("property testing", "tactics"),
        "leanprover-community/plausible",
    ),
    CatalogEntry(
        "Tau Ceti",
        ("TauCeti",),
        "AI-written library on Mathlib",
        ("mathematics", "AI-generated"),
        "TauCetiProject/TauCeti",
    ),
    CatalogEntry(
        "FLT",
        ("FLT",),
        "Fermat's Last Theorem, led by Kevin Buzzard",
        ("number theory", "modular forms", "Galois representations"),
        "ImperialCollegeLondon/FLT",
    ),
    CatalogEntry(
        "Formal Conjectures",
        ("FormalConjectures", "FormalConjecturesForMathlib"),
        "Statements of conjectures",
        ("open problems", "Erdos problems"),
        "google-deepmind/formal-conjectures",
    ),
    CatalogEntry(
        "Riemann Hypothesis",
        ("Lib", "New", "Statements", "Main"),
        "Formalized proof (Alpöge, 2026)",
        ("number theory", "zeta function"),
        "leanprover-community/riemann-hypothesis",
    ),
    CatalogEntry(
        "Iris",
        ("Iris",),
        "Separation logic for programs",
        ("program verification", "concurrency"),
        "leanprover-community/iris-lean",
    ),
    CatalogEntry(
        "Foundation",
        ("Foundation",),
        "Mathematical logic",
        ("proof theory", "modal logic", "incompleteness", "set theory"),
        "FormalizedFormalLogic/Foundation",
    ),
    CatalogEntry(
        "QECLean",
        ("QEC",),
        "Quantum error correction",
        ("quantum computing", "stabilizer codes"),
        "QECLean/QECLean",
    ),
    CatalogEntry(
        "CompPoly",
        ("CompPoly",),
        "Computable polynomials",
        ("algebra", "finite fields"),
        "Verified-zkEVM/CompPoly",
    ),
    CatalogEntry(
        "VCVio",
        ("VCVio", "HashSig", "LatticeCrypto", "ToMathlib"),
        "Cryptographic proofs",
        ("cryptography", "security", "oracles", "signatures", "lattices"),
        "Verified-zkEVM/VCVio",
    ),
    CatalogEntry(
        "ArkLib",
        ("ArkLib",),
        "Verified arguments of knowledge",
        ("cryptography", "zero knowledge", "SNARKs", "coding theory"),
        "Verified-zkEVM/ArkLib",
    ),
)

_WORD = re.compile(r"[^\W_]+")
_STEM = 6
"""Longer words match on their first letters: cryptography, cryptographic."""


def _plain(name: str) -> str:
    """A name without case, spaces, and punctuation, for comparing."""
    return "".join(_WORD.findall(name.casefold()))


def find_package(
    name: str, entries: Iterable[CatalogEntry] = CATALOG
) -> CatalogEntry | None:
    """Find a package by its name or its repository, however it is written.

    Args:
        name: A name such as 'Lean core', 'lean-core', or 'leanprover/lean4'.
        entries: The packages to look in.

    Returns:
        The package, or None if none has that name.
    """
    wanted = _plain(name)
    if not wanted:
        return None
    for entry in entries:
        if wanted in (_plain(entry.name), _plain(entry.repository or "")):
            return entry
    return None


def expand_package_names(
    names: list[str] | None, *, prefer_libraries: bool = False
) -> list[str] | None:
    """Replace the names of packages by those of their libraries.

    A search filters by library, while a caller may know a package by the name
    it is shown under. 'VCVio' is the name of a package and of one of its
    libraries, and means the package. The name of any other library stays that
    one library, so a filter can be narrower than a package. Names that are
    neither are kept as they are.

    Args:
        names: Names of packages and libraries, or None.
        prefer_libraries: Whether a name that may be a library's means only
            that library. Then 'VCVio' is the library, and only a package's
            exact name stands for it: 'LeanCore' is not 'Lean core'.

    Returns:
        The names to filter by, without repeats, or None for no filter.
    """
    if not names:
        return None
    libraries = {library for entry in CATALOG for library in entry.libraries}
    if not prefer_libraries:
        libraries -= {entry.name for entry in CATALOG}
    expanded: list[str] = []
    for name in names:
        entry = None if name in libraries else find_package(name)
        if prefer_libraries and entry and entry.name != name:
            entry = None
        expanded.extend(entry.libraries if entry else (name,))
    return list(dict.fromkeys(expanded))


def _words_match(wanted: str, word: str) -> bool:
    """Whether a word of a query fits a word that describes a package."""
    return word.startswith(wanted[:_STEM])


def match_packages(query: str, entries: Iterable[CatalogEntry]) -> list[CatalogEntry]:
    """The packages that fit a query, best first.

    A package fits when every word of the query matches the beginning of a
    word in its name, libraries, summary, topics, or repository. Names count
    for more than the rest. Packages that fit equally well keep their order.

    Args:
        query: Words of a name or a topic. Without any, every package fits.
        entries: The packages to choose from.

    Returns:
        The packages that fit.
    """
    entries = list(entries)
    wanted = _WORD.findall(query.casefold())
    if not wanted:
        return entries
    named = find_package(query, entries)
    ranked: list[tuple[int, CatalogEntry]] = []
    for entry in entries:
        name = _plain(entry.name)
        names = _WORD.findall(" ".join((entry.name, *entry.libraries)).casefold())
        about = _WORD.findall(
            " ".join((entry.summary, *entry.topics, entry.repository or "")).casefold()
        )
        if entry is named:
            rank = 0
        elif name.startswith(_plain(query)):
            rank = 1
        elif all(any(_words_match(w, word) for word in names) for w in wanted):
            rank = 2
        elif all(any(_words_match(w, word) for word in names + about) for w in wanted):
            rank = 3
        else:
            continue
        ranked.append((rank, entry))
    return [entry for _, entry in sorted(ranked, key=lambda item: item[0])]
