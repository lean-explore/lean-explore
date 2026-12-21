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
    DeclarationPackage,
    StatementContext,
    create_table_if_missing,
)


def declaration_values(declaration: Declaration) -> dict[str, str | None]:
    """Return the extracted columns of a declaration as they are stored.

    Args:
        declaration: An extracted declaration.

    Returns:
        The value of each column that extraction fills in, by column name.
    """
    return {
        "name": declaration.name,
        "module": declaration.module,
        "docstring": declaration.docstring,
        "source_text": declaration.source_text,
        "source_link": declaration.source_link,
        "dependencies": (
            json.dumps(declaration.dependencies) if declaration.dependencies else None
        ),
    }


def _insert_statement(declaration: Declaration) -> Insert:
    """Build an insert for one declaration that ignores duplicate names."""
    return (
        insert(DBDeclaration)
        .values(**declaration_values(declaration))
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
        )
        .on_conflict_do_nothing(index_elements=["name"])
    )


def _package_statement(declaration: Declaration) -> Insert:
    """Build an insert recording the package a declaration was read from."""
    return (
        insert(DeclarationPackage)
        .values(name=declaration.name, package=declaration.package)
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
            # A database made by an earlier version lacks these tables.
            connection = await session.connection()
            if any(declaration.statement_context for declaration in declarations):
                await connection.run_sync(create_table_if_missing, StatementContext)
            if any(declaration.package for declaration in declarations):
                await connection.run_sync(create_table_if_missing, DeclarationPackage)
            for i in range(0, len(declarations), batch_size):
                for declaration in declarations[i : i + batch_size]:
                    result = await session.execute(_insert_statement(declaration))
                    inserted = cast(CursorResult, result).rowcount
                    inserted_count += inserted
                    # A skipped duplicate keeps the context of the stored row.
                    if inserted and declaration.statement_context:
                        await session.execute(_context_statement(declaration))
                    if inserted and declaration.package:
                        await session.execute(_package_statement(declaration))
                    progress.update(task, advance=1)

    return inserted_count
