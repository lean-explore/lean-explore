"""Queries about the embeddings already stored in an extraction database.

All embeddings must have one size for the search index to be built; these
find and mend those that do not.
"""

import logging
from typing import Any, cast

from sqlalchemy import Table, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.models import Declaration
from lean_explore.util.descriptions import embedded_text

logger = logging.getLogger(__name__)

_DECLARATIONS = cast(Table, Declaration.__table__)

PendingRow = tuple[int, str]
"""A declaration's id and the text of its informalization to embed."""


async def stored_sizes(session: AsyncSession) -> set[int]:
    """Return the sizes, in bytes, of the embeddings already stored."""
    column = _DECLARATIONS.c.informalization_embedding
    result = await session.execute(
        select(func.length(column)).where(column.isnot(None)).distinct()
    )
    return set(result.scalars())


async def rows_of_another_size(session: AsyncSession, size: int) -> list[PendingRow]:
    """Read the declarations whose stored embedding is not ``size`` bytes long."""
    column = _DECLARATIONS.c.informalization_embedding
    statement = select(_DECLARATIONS.c.id, _DECLARATIONS.c.informalization).where(
        _DECLARATIONS.c.informalization.isnot(None),
        column.isnot(None),
        func.length(column) != size,
    )
    result = await session.execute(statement)
    return [(row_id, embedded_text(text)) for row_id, text in result if text]


async def clear_unembeddable(session: AsyncSession, size: int) -> None:
    """Remove embeddings not ``size`` bytes long from declarations without text.

    They cannot be generated again, and the index would read them.
    """
    column = _DECLARATIONS.c.informalization_embedding
    text = _DECLARATIONS.c.informalization
    result = await session.execute(
        update(_DECLARATIONS)
        .where(column.isnot(None), func.length(column) != size)
        .where((text.is_(None)) | (text == ""))
        .values(informalization_embedding=None)
    )
    await session.commit()
    cleared = cast(Any, result).rowcount
    if cleared:
        logger.warning("Removed %d embeddings of declarations without text", cleared)
