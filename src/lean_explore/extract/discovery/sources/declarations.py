"""Summarise the declarations the build-free parser reports for a repository.

Only counters and a sample of truncated statements are kept, so the summary of
a repository with a million declarations is as small as any other.
"""

import re
from dataclasses import astuple
from typing import TypedDict

from lean_explore.extract.discovery.records import (
    SUMMARY_VERSION,
    DeclarationSummary,
    SourceLimits,
    SourceSummary,
)
from lean_explore.extract.discovery.sanitise import clean_line
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import StageResult, current_record
from lean_explore.extract.source.reader import is_stored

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


class ParsedDeclaration(TypedDict):
    """The fields read of a declaration that ``lean_source_parser`` reports.

    ``parent`` is the position of the enclosing declaration, and ``generated``
    marks a declaration that Lean derives from another one.
    """

    name: str | None
    kind: str
    generated: bool
    parent: int | None
    modifiers: list[str]
    approximate: bool
    signature_text: str | None
    text: str | None
    doc_text: str | None


def is_numbered(name: str) -> bool:
    """Tell whether a name holds two digits in a row, as generated names do."""
    return bool(_NUMBERED.search(name))


def _statement(declaration: ParsedDeclaration, limit: int) -> str:
    """Return a declaration's statement on one line, truncated."""
    text = clean_line(declaration.get("signature_text"), 10 * limit)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _is_statement(declaration: ParsedDeclaration) -> bool:
    """Tell whether a declaration is a named, top-level statement."""
    return bool(
        declaration.get("name")
        and declaration.get("parent") is None
        and declaration.get("kind") in STATEMENT_KINDS
    )


def _spread(items: list[str], count: int) -> tuple[str, ...]:
    """Pick up to ``count`` items spread evenly over a list."""
    if not items or count <= 0:
        return ()
    step = max(len(items) / count, 1.0)
    return tuple(items[int(index * step)] for index in range(min(count, len(items))))


class DeclarationCounter:
    """Count a repository's declarations, one at a time.

    Only counters and at most ``MAX_KEPT_STATEMENTS`` truncated statements are
    kept, so memory stays small on repositories with a million declarations.
    """

    def __init__(self, samples: int, sample_characters: int) -> None:
        """Start with no declaration.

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

    def add(self, declaration: ParsedDeclaration) -> None:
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

    def _keep_statement(self, declaration: ParsedDeclaration) -> None:
        """Keep every ``_stride``-th statement; thin them out when they are many."""
        if self._seen_statements % self._stride == 0:
            self.statements.append(_statement(declaration, self.sample_characters))
        self._seen_statements += 1
        if len(self.statements) > MAX_KEPT_STATEMENTS:
            self.statements = self.statements[::2]
            self._stride *= 2

    def result(self) -> DeclarationSummary:
        """Return the counts and the statement sample."""
        return DeclarationSummary(
            authored=self.authored,
            indexed=self.indexed,
            theorems=self.theorems,
            sorries=self.sorries,
            documented=self.documented,
            numbered_share=(
                round(self.numbered / self.names, 3) if self.names else 0.0
            ),
            samples=_spread(self.statements, self.samples),
        )


def source_limits(settings: DiscoverySettings) -> SourceLimits:
    """Return the limits that decide whether a commit is refused."""
    return SourceLimits(
        max_tree_paths=settings.max_tree_paths,
        max_listing_bytes=settings.max_listing_bytes,
        max_lean_files=settings.max_lean_files,
        max_file_bytes=settings.max_file_bytes,
        max_source_bytes=settings.max_source_bytes,
    )


def current_summary(
    cached: StageResult[SourceSummary] | None,
    commit: str,
    settings: DiscoverySettings,
) -> SourceSummary | None:
    """Return a cached source summary if it still stands for a commit.

    A refusal stands only until one of the limits is raised above the value it
    was made with.
    """
    summary = current_record(cached, commit)
    if summary is None or summary.version != SUMMARY_VERSION:
        return None
    if summary.refusal is not None and any(
        limit > refused_at
        for limit, refused_at in zip(
            astuple(source_limits(settings)), astuple(summary.refusal.limits)
        )
    ):
        return None
    return summary
