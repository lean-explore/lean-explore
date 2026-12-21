"""Write the rows of an in-place update of an extraction database.

These are the statements of ``lean_explore.extract.update``, each run inside
the transaction of the update that calls it.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

from sqlalchemy import (
    Executable,
    Table,
    bindparam,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract._cache import chunked
from lean_explore.extract.docgen.writer import declaration_values
from lean_explore.extract.types import Declaration
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import (
    ExtractionState,
    InformalizationInput,
    StatementContext,
)

NEXT_ID_KEY = "(next declaration id)"
"""State key of the smallest id that no declaration has had.

SQLite gives a new row the largest id in the table plus one, which is the id
of the last row again once that row has been deleted. An id identifies a
declaration to everything outside the database, so it must not come back
for another one.
"""

_DECLARATIONS = cast(Table, DBDeclaration.__table__)
_CONTEXTS = cast(Table, StatementContext.__table__)
_FINGERPRINTS = cast(Table, InformalizationInput.__table__)
_STATE = cast(Table, ExtractionState.__table__)
"""The tables, for statements that run once per row of a list.

Such a statement is written against the table: the ORM would try to keep
loaded objects in step with it, which it cannot do for these.
"""

Row = Mapping[str, str | int | None]
"""The values a statement is run with once, by the name of its parameter."""

EXTRACTED_COLUMNS = (
    DBDeclaration.module,
    DBDeclaration.docstring,
    DBDeclaration.source_text,
    DBDeclaration.source_link,
    DBDeclaration.dependencies,
)


async def stored_state(session: AsyncSession) -> dict[str, str]:
    """Load what the last update recorded."""
    result = await session.execute(select(ExtractionState.key, ExtractionState.value))
    return {key: value for key, value in result}


async def execute_many(
    session: AsyncSession, statement: Executable, rows: Sequence[Row]
) -> None:
    """Run a statement once per row, a batch at a time."""
    for batch in chunked(rows, 1000):
        await session.execute(statement, list(batch))


async def next_id(session: AsyncSession, state: dict[str, str]) -> int:
    """Return the smallest id that no declaration has had.

    It is read before anything is deleted: the recorded value covers the
    rows that earlier updates deleted, and the largest id in the table
    covers those this update is about to.
    """
    largest = (await session.execute(select(func.max(DBDeclaration.id)))).scalar()
    return max(int(state.get(NEXT_ID_KEY, 0)), (largest or 0) + 1)


async def insert_rows(
    session: AsyncSession, added: list[Declaration], next_id: int
) -> None:
    """Insert the new declarations with the ids from ``next_id`` on."""
    await execute_many(
        session,
        insert(_DECLARATIONS),
        [
            {"id": next_id + offset, **declaration_values(declaration)}
            for offset, declaration in enumerate(added)
        ],
    )


async def write_rows(
    session: AsyncSession, changed: Sequence[Row], removed: Iterable[str]
) -> None:
    """Replace the changed declaration rows and delete those that are gone.

    Args:
        session: Async database session.
        changed: The new values of each changed row, with its ``row_id``.
        removed: Names of the declarations to delete, with their statement
            contexts and fingerprints.
    """
    replace = update(_DECLARATIONS).where(_DECLARATIONS.c.id == bindparam("row_id"))
    await execute_many(
        session,
        replace.values(
            {column.key: bindparam(column.key) for column in EXTRACTED_COLUMNS}
        ),
        [{k: v for k, v in row.items() if k != "name"} for row in changed],
    )
    gone = [{"gone": name} for name in removed]
    for table in (_DECLARATIONS, _CONTEXTS, _FINGERPRINTS):
        await execute_many(
            session, delete(table).where(table.c.name == bindparam("gone")), gone
        )


async def write_contexts(session: AsyncSession, parsed: dict[str, Declaration]) -> None:
    """Make the stored statement contexts match the parsed declarations."""
    result = await session.execute(
        select(StatementContext.name, StatementContext.context, StatementContext.note)
    )
    stored = {name: (context, note) for name, context, note in result}
    replaced, gone = [], []
    for name, declaration in parsed.items():
        wanted = (declaration.statement_context, declaration.statement_note)
        if not declaration.statement_context:
            if name in stored:
                gone.append({"gone": name})
        elif stored.get(name) != wanted:
            replaced.append({"name": name, "context": wanted[0], "note": wanted[1]})
    upsert = sqlite_insert(_CONTEXTS)
    await execute_many(
        session,
        upsert.on_conflict_do_update(
            index_elements=["name"],
            set_={"context": upsert.excluded.context, "note": upsert.excluded.note},
        ),
        replaced,
    )
    await execute_many(
        session,
        delete(_CONTEXTS).where(_CONTEXTS.c.name == bindparam("gone")),
        gone,
    )


async def record_state(session: AsyncSession, state: dict[str, str]) -> None:
    """Replace the recorded state with that of this update."""
    await session.execute(delete(_STATE))
    await session.execute(
        insert(_STATE),
        [{"key": key, "value": value} for key, value in state.items()],
    )
