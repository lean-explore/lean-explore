"""Summarise the declarations the build-free parser reports for a repository.

Only counters and a sample of truncated statements are kept, so the summary of
a repository with a million declarations is as small as any other.
"""

import re
from collections import Counter
from typing import Any

from lean_explore.extract.discovery.sanitise import clean_line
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


def sample_statements(
    declarations: list[dict[str, Any]], count: int, limit: int
) -> list[str]:
    """Pick statements spread evenly over a repository's named declarations.

    Theorems, definitions, structures, classes, inductives and instances are
    sampled; notation, macros and elaborators are not statements.
    """
    statements = [
        _statement(item, limit) for item in declarations if _is_statement(item)
    ]
    return _spread(statements, count)


class DeclarationSummary:
    """Statistics of a repository's declarations, accumulated one at a time.

    Only counters and truncated statements are kept, so memory stays small on
    repositories with a million declarations.
    """

    def __init__(self, samples: int, sample_characters: int) -> None:
        """Start an empty summary.

        Args:
            samples: Number of statements to sample.
            sample_characters: Length limit of each sampled statement.
        """
        self.samples = samples
        self.sample_characters = sample_characters
        self.total = 0
        self.indexed = 0
        self.kinds: Counter[str] = Counter()
        self.per_file: Counter[str] = Counter()
        self.names = 0
        self.numbered = 0
        self.sorries = 0
        self.documented = 0
        self.statements: list[str] = []

    def add(self, declaration: dict[str, Any]) -> None:
        """Count one declaration as ``lean_source_parser`` reports it."""
        self.total += 1
        self.indexed += is_stored(declaration, False)
        if declaration.get("generated"):
            return
        self.kinds[declaration["kind"]] += 1
        self.per_file[declaration["file"]] += 1
        self.documented += bool(declaration.get("doc_text"))
        self.sorries += bool(_SORRY_BODY.search(declaration.get("text") or ""))
        name = declaration.get("name")
        if name:
            self.names += 1
            self.numbered += is_numbered(name.rsplit(".", 1)[-1])
        if _is_statement(declaration):
            self.statements.append(_statement(declaration, self.sample_characters))

    def result(self) -> dict[str, Any]:
        """Return the summary stored for the repository.

        Returns:
            Counts of authored and generated declarations, of the declarations
            that source extraction stores (``indexed_declarations``), of kinds,
            theorems proved by ``sorry`` and documented declarations, the share
            of numbered names and the statement sample.
        """
        authored = sum(self.kinds.values())
        return {
            "summary_version": SUMMARY_VERSION,
            "declarations": authored,
            "indexed_declarations": self.indexed,
            "generated_declarations": self.total - authored,
            "kinds": dict(self.kinds.most_common(8)),
            "theorems": self.kinds["theorem"] + self.kinds["lemma"],
            "sorries": self.sorries,
            "documented": self.documented,
            "numbered_name_share": (
                round(self.numbered / self.names, 3) if self.names else 0.0
            ),
            "max_file_declarations": max(self.per_file.values(), default=0),
            "samples": _spread(self.statements, self.samples),
        }


def summarise_declarations(
    declarations: list[dict[str, Any]], samples: int, sample_characters: int
) -> dict[str, Any]:
    """Summarise declarations as ``lean_source_parser`` reports them (``text=True``)."""
    summary = DeclarationSummary(samples, sample_characters)
    for declaration in declarations:
        summary.add(declaration)
    return summary.result()


def is_current_summary(
    cached: tuple[str | None, dict[str, Any]] | None, commit: str | None
) -> bool:
    """Tell whether a cached source summary describes this commit and version."""
    return (
        cached is not None
        and cached[0] == commit
        and cached[1].get("summary_version") == SUMMARY_VERSION
    )
