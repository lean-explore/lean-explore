"""Summarise the declarations the build-free parser reports for a repository.

Only counters and a sample of truncated statements are kept, so the summary of
a repository with a million declarations is as small as any other.
"""

import re
from typing import Any

from lean_explore.extract.discovery.sanitise import clean_line
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.source.reader import is_stored

SUMMARY_VERSION = 3
"""Version of the source summary; summaries of other versions are recomputed."""

STATEMENT_KINDS = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "abbrev",
        "opaque",
        "axiom",
        "instance",
        "structure",
        "class",
        "class_inductive",
        "class_abbrev",
        "inductive",
        "coinductive",
        "irreducible_def",
    }
)
"""Parser kinds whose signature states something, sampled for prompts."""

MAX_KEPT_STATEMENTS = 10_000
"""Statements a summary holds in memory while it is accumulated."""

_NUMBERED = re.compile(r"\d{2,}")
_SORRY_BODY = re.compile(r"(:=|\bby)\s*sorry\s*$")


def is_numbered(name: str) -> bool:
    """Tell whether a name holds two digits in a row, as generated names do."""
    return bool(_NUMBERED.search(name))


def _statement(declaration: dict[str, Any], limit: int) -> str:
    """Return a declaration's statement on one line, truncated."""
    text = clean_line(declaration.get("signature_text"), 10 * limit)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _is_statement(declaration: dict[str, Any]) -> bool:
    """Tell whether a declaration is a named, top-level statement."""
    return bool(
        declaration.get("name")
        and declaration.get("parent") is None
        and declaration.get("kind") in STATEMENT_KINDS
    )


def _spread(items: list[str], count: int) -> list[str]:
    """Pick up to ``count`` items spread evenly over a list."""
    if not items or count <= 0:
        return []
    step = max(len(items) / count, 1.0)
    return [items[int(index * step)] for index in range(min(count, len(items)))]


class DeclarationSummary:
    """Statistics of a repository's declarations, accumulated one at a time.

    Only counters and at most ``MAX_KEPT_STATEMENTS`` truncated statements are
    kept, so memory stays small on repositories with a million declarations.
    """

    def __init__(self, samples: int, sample_characters: int) -> None:
        """Start an empty summary.

        Args:
            samples: Number of statements to sample.
            sample_characters: Length limit of each sampled statement.
        """
        self.samples = samples
        self.sample_characters = sample_characters
        self.indexed = 0
        self.authored = 0
        self.theorems = 0
        self.names = 0
        self.numbered = 0
        self.sorries = 0
        self.documented = 0
        self.statements: list[str] = []
        self._seen_statements = 0
        self._stride = 1

    def add(self, declaration: dict[str, Any]) -> None:
        """Count one declaration as ``lean_source_parser`` reports it."""
        self.indexed += is_stored(declaration, False)
        if declaration.get("generated"):
            return
        self.authored += 1
        self.theorems += declaration["kind"] in ("theorem", "lemma")
        self.documented += bool(declaration.get("doc_text"))
        self.sorries += bool(_SORRY_BODY.search(declaration.get("text") or ""))
        name = declaration.get("name")
        if name:
            self.names += 1
            self.numbered += is_numbered(name.rsplit(".", 1)[-1])
        if _is_statement(declaration):
            self._keep_statement(declaration)

    def _keep_statement(self, declaration: dict[str, Any]) -> None:
        """Keep every ``_stride``-th statement; thin them out when they are many."""
        if self._seen_statements % self._stride == 0:
            self.statements.append(_statement(declaration, self.sample_characters))
        self._seen_statements += 1
        if len(self.statements) > MAX_KEPT_STATEMENTS:
            self.statements = self.statements[::2]
            self._stride *= 2

    def result(self) -> dict[str, Any]:
        """Return the summary stored for the repository.

        Returns:
            Counts of the declarations written in source, of those that source
            extraction stores (``indexed_declarations``), of theorems, of
            bodies that end in ``sorry`` and of documented declarations, the
            share of numbered names and the statement sample.
        """
        return {
            "summary_version": SUMMARY_VERSION,
            "declarations": self.authored,
            "indexed_declarations": self.indexed,
            "theorems": self.theorems,
            "sorries": self.sorries,
            "documented": self.documented,
            "numbered_name_share": (
                round(self.numbered / self.names, 3) if self.names else 0.0
            ),
            "samples": _spread(self.statements, self.samples),
        }


SUMMARY_LIMITS = (
    "max_tree_paths",
    "max_listing_bytes",
    "max_lean_files",
    "max_file_bytes",
    "max_source_bytes",
)
"""Settings that refuse a commit; a refusal stores the values it was made with."""


def refusal_limits(settings: DiscoverySettings) -> dict[str, int]:
    """Return the limits a refusal is stored with."""
    return {name: getattr(settings, name) for name in SUMMARY_LIMITS}


def is_current_summary(
    cached: tuple[str | None, dict[str, Any]] | None,
    commit: str | None,
    settings: DiscoverySettings,
) -> bool:
    """Tell whether a cached source summary still stands for a commit.

    A refusal stands only until one of the limits is raised above the value it
    was made with.
    """
    if cached is None or cached[0] != commit:
        return False
    summary = cached[1]
    if summary.get("summary_version") != SUMMARY_VERSION:
        return False
    limits = summary.get("limits") or {}
    return not summary.get("refused") or all(
        value <= limits.get(name, 0) for name, value in refusal_limits(settings).items()
    )
