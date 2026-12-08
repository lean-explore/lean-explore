"""Find the descriptions that were made from inputs that no longer hold.

A description is made from a declaration's statement, its note and the
definitions quoted for it, and a fingerprint of those is stored with it.
Which definitions a prompt quotes depends on how often each name is used in
the whole database, so a prompt made today can quote others although
nothing the description was made from has changed. The names that were
quoted are therefore stored too, and a description is judged by them.
"""

import json
from collections.abc import AsyncIterator, Collection
from typing import Any, cast

from sqlalchemy import Table, bindparam, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract._cache import chunked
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
from lean_explore.models import Declaration, InformalizationInput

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


async def _execute_many(
    session: AsyncSession, statement: Any, rows: list[dict[str, Any]]
) -> None:
    """Run a statement once per row, a batch at a time."""
    for batch in chunked(rows, 1000):
        await session.execute(statement, list(batch))


async def _clear(session: AsyncSession, stale: list[tuple[int, str]]) -> None:
    """Clear the descriptions, embeddings and fingerprints of the given rows."""
    await _execute_many(
        session,
        update(_DECLARATIONS)
        .where(_DECLARATIONS.c.id == bindparam("row_id"))
        .values(informalization=None, informalization_embedding=None),
        [{"row_id": identifier} for identifier, _ in stale],
    )
    await _execute_many(
        session,
        delete(_FINGERPRINTS).where(_FINGERPRINTS.c.name == bindparam("gone")),
        [{"gone": name} for _, name in stale],
    )


async def clear_stale_descriptions(
    session: AsyncSession, rebound: Collection[str] = ()
) -> int:
    """Clear each description whose inputs are not the ones it was made from.

    Args:
        session: Async database session, inside the caller's transaction.
        rebound: Names of declarations whose statement now refers to other
            declarations than before. Their descriptions are stale whatever
            the text of the statement, as when a notation changes meaning.

    Returns:
        Number of descriptions cleared.
    """
    contexts = await load_statement_contexts(session)
    terms = await load_term_index(session, contexts)
    result = await session.execute(
        select(
            InformalizationInput.name,
            InformalizationInput.fingerprint,
            InformalizationInput.terms,
        )
    )
    recorded = {name: (fingerprint, quoted) for name, fingerprint, quoted in result}
    described = select(*DECLARATION_COLUMNS).where(
        Declaration.informalization.isnot(None)
    )
    stale: list[tuple[int, str]] = []
    adopted: list[dict[str, Any]] = []
    async for row in pages(session, described):
        name = row[1]
        is_stale, names = check(tuple(row), recorded.get(name), contexts, terms)
        if is_stale or name in rebound:
            stale.append((row[0], name))
        elif names is not None:
            adopted.append({"described": name, "quoted": json.dumps(list(names))})
    await _clear(session, stale)
    await _execute_many(
        session,
        update(_FINGERPRINTS)
        .where(_FINGERPRINTS.c.name == bindparam("described"))
        .values(terms=bindparam("quoted")),
        adopted,
    )
    return len(stale)
