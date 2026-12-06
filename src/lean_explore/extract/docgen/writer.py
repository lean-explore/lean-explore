"""Write extracted declarations to the search database."""

import json
from typing import cast

from sqlalchemy.dialects.postgresql import Insert, insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.docgen.common import new_progress
from lean_explore.extract.types import Declaration
from lean_explore.models import Declaration as DBDeclaration
from lean_explore.models import (
    StatementContext,
    add_column_if_missing,
    create_table_if_missing,
)

_ADDED_CONTEXT_COLUMNS = ("confidence", "name_confidence", "route")
"""Columns of ``statement_contexts`` that databases made earlier lack."""


def _insert_statement(declaration: Declaration) -> Insert:
    """Build an insert for one declaration that ignores duplicate names."""
    dependencies_json = (
        json.dumps(declaration.dependencies) if declaration.dependencies else None
    )
    return (
        insert(DBDeclaration)
        .values(
            name=declaration.name,
            module=declaration.module,
            docstring=declaration.docstring,
            source_text=declaration.source_text,
            source_link=declaration.source_link,
            dependencies=dependencies_json,
        )
        .on_conflict_do_nothing(index_elements=["name"])
    )


def _context_statement(declaration: Declaration) -> Insert:
    """Build an insert for a declaration's statement context."""
    return (
        insert(StatementContext)
        .values(
            name=declaration.name,
            context=declaration.statement_context,
            note=declaration.statement_note,
            confidence=declaration.statement_confidence,
            name_confidence=declaration.name_confidence,
            route=declaration.statement_route,
        )
        .on_conflict_do_nothing(index_elements=["name"])
    )


async def insert_declarations_batch(
    session: AsyncSession, declarations: list[Declaration], batch_size: int = 1000
) -> int:
    """Insert declarations into database in batches.

    Declarations whose name already exists are skipped. All batches run inside
    a single transaction.

    Args:
        session: Active database session.
        declarations: List of declarations to insert.
        batch_size: Number of declarations to insert per batch.

    Returns:
        Number of declarations successfully inserted.
    """
    inserted_count = 0

    with new_progress() as progress:
        task = progress.add_task(
            "[green]Inserting declarations into database...",
            total=len(declarations),
        )

        async with session.begin():
            if any(declaration.statement_context for declaration in declarations):
                # A database made by an earlier version has no such table,
                # or one without the newer columns.
                connection = await session.connection()
                await connection.run_sync(create_table_if_missing, StatementContext)
                for column in _ADDED_CONTEXT_COLUMNS:
                    await connection.run_sync(
                        add_column_if_missing, StatementContext, column
                    )
            for i in range(0, len(declarations), batch_size):
                for declaration in declarations[i : i + batch_size]:
                    result = await session.execute(_insert_statement(declaration))
                    inserted = cast(CursorResult, result).rowcount
                    inserted_count += inserted
                    # A skipped duplicate keeps the context of the stored row.
                    if inserted and declaration.statement_context:
                        await session.execute(_context_statement(declaration))
                    progress.update(task, advance=1)

    return inserted_count
