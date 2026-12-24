"""Look up the Lean definitions of the terms a declaration's statement uses.

A model that describes ``a ≤ leastOfBdd b h`` has to know what
``leastOfBdd`` is, and its name does not say. Shown the definition, it reads
the meaning, the argument order and the direction of each map from there
instead of guessing. A definition is the dependency's statement context
when extraction recorded one, which carries the section variables it uses
and, for a generated constant, how it differs from the source shown; it is
otherwise the dependency's stored source up to its proof.

Terms that a large share of declarations use are left out: a model already
knows equality, the arithmetic operators and the basic algebraic classes, and
describing them in every prompt spends tokens without adding context.
"""

import json
from collections import Counter
from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from lean_explore.extract.informalize.statement import statement_text
from lean_explore.extract.source.scope_hints import without_hints

COMMON_DEPENDENCIES_PATH = Path(__file__).parent / "common_dependencies.txt"
"""File listing dependencies that every prompt leaves out."""

MAX_TERMS = 14
"""At most this many term definitions are given for one declaration."""

MAX_TERM_CHARACTERS = 700
"""A longer definition is cut and ends with an ellipsis."""

COMMON_USE_COUNT = 3000
"""A term that at least this many declarations use is left out."""


@dataclass(frozen=True)
class Term:
    """A declaration that a statement refers to, with its definition."""

    name: str
    definition: str


def parse_dependencies(dependencies: str | list[str] | None) -> list[str]:
    """Parse a dependencies field, which is a JSON string or a list.

    Args:
        dependencies: Dependencies as JSON string, list, or None.

    Returns:
        List of dependency names.
    """
    if not dependencies:
        return []
    if isinstance(dependencies, str):
        return json.loads(dependencies)
    return dependencies


@cache
def common_dependencies() -> frozenset[str]:
    """Return the dependency names that prompts leave out.

    They are names such as ``Eq`` and ``HAdd.hAdd`` that occur in a large
    share of statements and that a language model already knows.

    Returns:
        The names listed in ``common_dependencies.txt``.
    """
    lines = COMMON_DEPENDENCIES_PATH.read_text(encoding="utf-8").splitlines()
    names = (line.strip() for line in lines)
    return frozenset(name for name in names if name and not name.startswith("#"))


class TermIndex:
    """The definitions that prompts can quote, by declaration name."""

    def __init__(
        self,
        sources: Mapping[str, str],
        use_counts: Mapping[str, int],
        contexts: Mapping[str, tuple[str, str | None]] | None = None,
    ):
        """Create the index.

        Args:
            sources: Stored source of every declaration, by name.
            use_counts: How many declarations depend on each name.
            contexts: Statement context and note of the declarations that
                have one, by name.
        """
        self._sources = sources
        self._use_counts = use_counts
        self._contexts = contexts or {}
        self._definitions: dict[str, str] = {}

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[tuple[str, str, str | list[str] | None]],
        contexts: Mapping[str, tuple[str, str | None]] | None = None,
        uncounted: Container[str] = (),
    ) -> "TermIndex":
        """Build the index from declaration rows.

        Args:
            rows: Name, source text and dependencies of every declaration.
            contexts: Statement context and note of the declarations that
                have one, by name.
            uncounted: Names of declarations whose use of a term does not
                count, such as those of packages nobody curated: which terms
                a curated declaration quotes must not depend on them.

        Returns:
            An index over those declarations.
        """
        sources: dict[str, str] = {}
        use_counts: Counter[str] = Counter()
        for name, source_text, dependencies in rows:
            sources[name] = source_text
            if name not in uncounted:
                use_counts.update(set(parse_dependencies(dependencies)))
        return cls(sources, use_counts, contexts)

    def source(self, name: str) -> str:
        """Return the stored source of a declaration."""
        return self._sources[name]

    def _definition(self, name: str) -> str:
        """Return a term's definition, cut to the length limit."""
        if name not in self._definitions:
            context, note = self._contexts.get(name, (None, None))
            # Hints are for describing the term itself; here they would push the
            # definition past the length limit.
            text = (
                without_hints(context)
                if context
                else statement_text(self._sources[name])
            )
            # A generated constant's context is the source it comes from.
            text = f"-- {note}\n{text.strip()}" if note else text.strip()
            if len(text) > MAX_TERM_CHARACTERS:
                text = text[:MAX_TERM_CHARACTERS] + " …"
            self._definitions[name] = text
        return self._definitions[name]

    def define(self, names: Iterable[str]) -> list[Term] | None:
        """Quote the definitions of the given names as they are now.

        Args:
            names: Declaration names, such as those quoted in an earlier
                prompt.

        Returns:
            The definition of each name, in the order given, or None if one
            of them is no longer stored.
        """
        names = list(names)
        if any(name not in self._sources for name in names):
            return None
        return [Term(name, self._definition(name)) for name in names]

    def terms_for(self, dependency_lists: Iterable[Iterable[str]]) -> list[Term]:
        """Select the terms to define for one request.

        Args:
            dependency_lists: The dependencies of each declaration in the
                request.

        Returns:
            The uncommon dependencies whose source is stored, each once,
            rarest first, at most ``MAX_TERMS`` for each declaration.
        """
        skipped = common_dependencies()
        chosen: dict[str, None] = {}
        for dependencies in dependency_lists:
            usable = [
                name
                for name in dict.fromkeys(dependencies)
                if name in self._sources
                and name not in skipped
                and self._use_counts.get(name, 0) < COMMON_USE_COUNT
            ]
            usable.sort(key=lambda name: self._use_counts.get(name, 0))
            chosen.update(dict.fromkeys(usable[:MAX_TERMS]))
        return [Term(name, self._definition(name)) for name in chosen]
