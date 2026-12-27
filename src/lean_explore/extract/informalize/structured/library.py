"""Look up declarations of the working database for the rewriting prompts."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property

from sqlalchemy import Connection, select

from lean_explore.extract.informalize.structured.rows import without_comments
from lean_explore.extract.informalize.terms import parse_dependencies
from lean_explore.models import Declaration, InformalizationInput, StatementContext

_MODIFIERS = (
    r"(?:(?:private|protected|noncomputable|public|nonrec|scoped|local|meta)\s+)*"
)
_THEOREM = re.compile(rf"^(?:@\[[^\n]*\]\s*)?{_MODIFIERS}(?:theorem|lemma)\b", re.M)
_NO_DEFINITION = re.compile(
    r"^(?:@\[[^\n]*\]\s*)?(?:\w+ )*(?:theorem|lemma|instance)\b", re.M
)
_MAX_CACHED = 100_000
"""Declarations kept in memory; a run over many entries reads the same ones."""


def without_proof(code: str) -> str:
    """Leave out a theorem's proof; what another declaration does is content."""
    return code.split(" := by\n")[0] if _THEOREM.search(code) else code


def is_theorem(code: str) -> bool:
    """Whether the code is of a theorem or a lemma."""
    return bool(_THEOREM.search(code))


@dataclass(frozen=True)
class Stored:
    """One declaration as the database holds it."""

    name: str
    docstring: str | None
    source: str
    context: str | None
    note: str | None
    dependencies: tuple[str, ...]
    description: str | None

    @property
    def code(self) -> str:
        """Its code with the variables in force above it, if recorded."""
        return self.context or self.source

    @cached_property
    def is_definition(self) -> bool:
        """Whether it defines something, and is no theorem or instance."""
        return not _NO_DEFINITION.search(without_comments(self.code))

    def documented_code(self) -> str:
        """Return its code without a proof, below its docstring."""
        code = without_proof(self.code)
        if self.docstring and "/--" not in code:
            return f"/-- {self.docstring.strip()} -/\n{code}"
        return code


class Library:
    """Every declaration's name and use, and the text of those asked for."""

    def __init__(self, dependencies: dict[str, str | None]) -> None:
        """Index the names.

        Args:
            dependencies: The stored dependencies of every declaration.
        """
        self.names = dependencies.keys()
        self.uses: Counter[str] = Counter()
        self.by_last_part: defaultdict[str, list[str]] = defaultdict(list)
        self._stored: dict[str, Stored | None] = {}
        # In the order of their names, so that a prompt does not depend on the
        # order in which declarations were stored.
        for name in sorted(dependencies):
            self.by_last_part[name.rsplit(".", 1)[-1]].append(name)
        for field in dependencies.values():
            if field:
                self.uses.update(parse_dependencies(field))

    @classmethod
    def load(cls, connection: Connection) -> "Library":
        """Read the names and dependencies of every declaration."""
        rows = connection.execute(select(Declaration.name, Declaration.dependencies))
        return cls({name: dependencies for name, dependencies in rows})

    def find(self, connection: Connection, name: str) -> Stored | None:
        """Return a declaration, or None if the database has none of the name."""
        if name not in self._stored:
            if len(self._stored) >= _MAX_CACHED:
                self._stored.clear()
            self._stored[name] = self._read(connection, name)
        return self._stored[name]

    def _read(self, connection: Connection, name: str) -> Stored | None:
        if name not in self.names:
            return None
        row = connection.execute(
            select(
                Declaration.docstring,
                Declaration.source_text,
                StatementContext.context,
                StatementContext.note,
                Declaration.dependencies,
                Declaration.informalization,
            )
            .outerjoin(StatementContext, StatementContext.name == Declaration.name)
            .where(Declaration.name == name)
        ).one()
        docstring, source, context, note, dependencies, description = row
        return Stored(
            name,
            docstring,
            source or "",
            context,
            note,
            tuple(parse_dependencies(dependencies)),
            description,
        )

    def quoted_terms(self, connection: Connection, name: str) -> list[Stored]:
        """Return the definitions that the first pass showed for a declaration."""
        terms = connection.execute(
            select(InformalizationInput.terms).where(InformalizationInput.name == name)
        ).scalar()
        found = (self.find(connection, term) for term in json.loads(terms or "[]"))
        return [each for each in found if each]
