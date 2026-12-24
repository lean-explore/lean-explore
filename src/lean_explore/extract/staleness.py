"""Find the descriptions that were made from inputs that no longer hold.

A description is made from a declaration's statement, its note and the
definitions quoted for it, and a fingerprint of those is stored with it.
Which definitions a prompt quotes depends on how often each name is used in
the whole database, so a prompt made today can quote others although
nothing the description was made from has changed. The names that were
quoted are therefore stored too, and a description is judged by them.

Most changes to those inputs do not make a description wrong. An update
therefore remembers the stored inputs before it writes. A description whose
statement has the same code afterwards is kept, whatever became of comments,
spacing and the quoted definitions, and gets the fingerprint of the new text.
Only the few descriptions whose inputs changed are compared in this way.
"""

import json
import logging
from collections.abc import AsyncIterator, Collection, Container
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import Table, bindparam, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.substance import substance_digest
from lean_explore.extract.informalize.targets import (
    DECLARATION_COLUMNS,
    Contexts,
    DeclarationRow,
    build_target,
    fingerprint_with_terms,
    load_statement_contexts,
    load_term_index,
)
from lean_explore.extract.informalize.terms import TermIndex
from lean_explore.extract.update_rows import execute_many
from lean_explore.models import Declaration, InformalizationInput

logger = logging.getLogger(__name__)

_DECLARATIONS = cast(Table, Declaration.__table__)
_FINGERPRINTS = cast(Table, InformalizationInput.__table__)

PAGE_SIZE = 2000
"""Rows read from the database at a time."""


async def pages(
    session: AsyncSession, statement: Any, size: int = PAGE_SIZE
) -> AsyncIterator[Any]:
    """Yield the rows of a query over declarations, a page at a time.

    Only one page of rows is in memory at once, which matters for a query
    that returns the source of every declaration.

    Args:
        session: Async database session.
        statement: A ``select`` whose first column is ``Declaration.id``.
        size: Rows to read at a time.

    Yields:
        The rows, in order of id.
    """
    last = 0
    while True:
        page = statement.where(Declaration.id > last).order_by(Declaration.id)
        rows = (await session.execute(page.limit(size))).all()
        if not rows:
            return
        for row in rows:
            yield row
        last = rows[-1][0]


def check(
    row: DeclarationRow,
    recorded: tuple[str, str | None] | None,
    contexts: Contexts,
    terms: TermIndex,
) -> tuple[bool, tuple[str, ...] | None]:
    """Decide whether a description was made from inputs that still hold.

    Args:
        row: The described declaration.
        recorded: The fingerprint stored with the description and the JSON
            list of the definitions it quoted, if they were stored.
        contexts: Statement context and note of each declaration, by name.
        terms: Index of every declaration's definition.

    Returns:
        Whether the description is stale, and the names to record as quoted
        when it is kept without having them recorded.

        Without a fingerprint the description is stale, as what it was made
        from is unknown. With the quoted names, it is stale when the
        statement or one of those definitions changed. Without them, it is
        stale when a prompt made now would differ in any way; otherwise the
        names that prompt quotes are the ones it was made with.
    """
    if recorded is None:
        return True, None
    fingerprint, quoted = recorded
    if quoted is None:
        target = build_target(row, contexts, terms)
        if target.fingerprint != fingerprint:
            return True, None
        return False, target.term_names
    current = fingerprint_with_terms(row, contexts, terms, json.loads(quoted))
    return current != fingerprint, None


async def _clear(session: AsyncSession, stale: list[tuple[int, str]]) -> None:
    """Clear the descriptions, embeddings and fingerprints of the given rows."""
    await execute_many(
        session,
        update(_DECLARATIONS)
        .where(_DECLARATIONS.c.id == bindparam("row_id"))
        .values(informalization=None, informalization_embedding=None),
        [{"row_id": identifier} for identifier, _ in stale],
    )
    await execute_many(
        session,
        delete(_FINGERPRINTS).where(_FINGERPRINTS.c.name == bindparam("gone")),
        [{"gone": name} for _, name in stale],
    )


def _references(dependencies: str | None) -> list[str]:
    """Return the declarations a stored dependency list names, in its order.

    The order is that of first use in the statement, so it tells two
    notations that swapped meanings from two that did not.
    """
    return json.loads(dependencies) if dependencies else []


def keeps_references(
    before: str | None,
    after: str | None,
    parsed: Container[str],
    stored: Container[str],
) -> bool:
    """Whether a statement with the same text still refers to the same things.

    It can gain a reference to a declaration that was not indexed before, and
    lose one to a declaration that is gone; neither changes what it says. A
    reference is replaced when a name is lost that is still declared, when one
    is gained that was already there, or when the others change places.

    Args:
        before: The stored dependency list.
        after: The parsed dependency list.
        parsed: Names of the declarations that are declared now.
        stored: Names of the declarations that were stored before.
    """
    old, new = _references(before), _references(after)
    if any(name in parsed for name in set(old) - set(new)):
        return False
    if any(name in stored for name in set(new) - set(old)):
        return False
    shared = set(old) & set(new)
    return [n for n in old if n in shared] == [n for n in new if n in shared]


async def _recorded(session: AsyncSession) -> dict[str, tuple[str, str | None]]:
    """Load the fingerprint and quoted names of each description, by name."""
    result = await session.execute(
        select(
            InformalizationInput.name,
            InformalizationInput.fingerprint,
            InformalizationInput.terms,
        )
    )
    return {name: (fingerprint, quoted) for name, fingerprint, quoted in result}


_DESCRIBED = select(*DECLARATION_COLUMNS).where(Declaration.informalization.isnot(None))


async def _keep(
    session: AsyncSession, adopted: list[dict[str, Any]], renewed: list[dict[str, Any]]
) -> None:
    """Record the inputs of descriptions that stay.

    Args:
        session: Async database session.
        adopted: Descriptions that get the names they quoted recorded.
        renewed: Descriptions that get the fingerprint of the new text and
            the names of the quoted definitions that are still stored.
    """
    described = update(_FINGERPRINTS).where(
        _FINGERPRINTS.c.name == bindparam("described")
    )
    await execute_many(session, described.values(terms=bindparam("quoted")), adopted)
    await execute_many(
        session,
        described.values(fingerprint=bindparam("current"), terms=bindparam("quoted")),
        renewed,
    )
    if renewed:
        logger.info(
            "Kept %d descriptions whose statement has the same code",
            len(renewed),
        )


@dataclass(frozen=True)
class StoredInputs:
    """What the stored descriptions were made from, before an update writes.

    Attributes:
        contexts: Statement context and note of each declaration, by name.
        terms: Index of every declaration's definition.
        recorded: Fingerprint and quoted names of each description, by name.
        docstrings: Docstring of each described declaration, by name.
    """

    contexts: Contexts
    terms: TermIndex
    recorded: dict[str, tuple[str, str | None]]
    docstrings: dict[str, str | None]

    def digest(self, name: str) -> bytes | None:
        """Digest what a description depended on.

        Args:
            name: The described declaration.

        Returns:
            The digest, or None if the description was not made from the
            stored inputs or has no quoted names recorded.
        """
        inputs = self.recorded.get(name)
        if name not in self.docstrings or inputs is None or inputs[1] is None:
            return None
        # With the quoted names recorded, only the statement and the note count.
        source, docstring = self.terms.source(name), self.docstrings[name]
        row = (0, name, "", source, docstring, None)
        if check(row, inputs, self.contexts, self.terms)[0]:
            return None
        return substance_digest(row, self.contexts)


async def stored_inputs(session: AsyncSession) -> StoredInputs:
    """Load what the descriptions were made from, before an update writes."""
    contexts = await load_statement_contexts(session)
    terms = await load_term_index(session, contexts)
    described = await session.execute(
        select(Declaration.name, Declaration.docstring).where(
            Declaration.informalization.isnot(None)
        )
    )
    docstrings = {name: docstring for name, docstring in described}
    return StoredInputs(contexts, terms, await _recorded(session), docstrings)


def _same_substance(
    row: DeclarationRow, contexts: Contexts, before: StoredInputs | None
) -> bool:
    """Whether what a description says still depends on the same code."""
    digest = before.digest(row[1]) if before else None
    return digest is not None and digest == substance_digest(row, contexts)


async def clear_stale_descriptions(
    session: AsyncSession,
    rebound: Collection[str] = (),
    before: StoredInputs | None = None,
) -> int:
    """Clear each description whose inputs are not the ones it was made from.

    Args:
        session: Async database session, inside the caller's transaction.
        rebound: Names of declarations whose statement now refers to other
            declarations than before. Their descriptions are stale whatever
            the text of the statement, as when a notation changes meaning.
        before: What ``stored_inputs`` returned before the update wrote. A
            description whose statement still has the same code is kept.

    Returns:
        Number of descriptions cleared.
    """
    contexts = await load_statement_contexts(session)
    terms = await load_term_index(session, contexts)
    recorded = await _recorded(session)
    stale: list[tuple[int, str]] = []
    adopted: list[dict[str, Any]] = []
    renewed: list[dict[str, Any]] = []
    async for page_row in pages(session, _DESCRIBED):
        row = tuple(page_row)
        name = row[1]
        is_stale, names = check(row, recorded.get(name), contexts, terms)
        if name in rebound:
            stale.append((row[0], name))
        elif is_stale and _same_substance(row, contexts, before):
            quoted = json.loads(recorded[name][1] or "[]")
            kept = [term for term in quoted if terms.define([term]) is not None]
            current = fingerprint_with_terms(row, contexts, terms, kept)
            renewed.append(
                {"described": name, "current": current, "quoted": json.dumps(kept)}
            )
        elif is_stale:
            stale.append((row[0], name))
        elif names is not None:
            adopted.append({"described": name, "quoted": json.dumps(list(names))})
    await _clear(session, stale)
    await _keep(session, adopted, renewed)
    return len(stale)
