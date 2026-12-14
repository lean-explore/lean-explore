"""Building the optional additional embedding view of an extraction.

Part of the index step (see lean_explore.extract.index, which re-exports
``build_embedding_view``).
"""

import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import Session

from lean_explore.models import Declaration

logger = logging.getLogger("lean_explore.extract.index")

EMBEDDING_VIEW_MODEL_ENV = "LEAN_EXPLORE_EMBEDDING_VIEW_MODEL"
"""Embedding model of the optional additional view; unset builds no view."""

EMBEDDING_VIEW_NAME_ENV = "LEAN_EXPLORE_EMBEDDING_VIEW_NAME"
"""The view's text: "combined" (the default) or "formal"."""

EMBEDDING_VIEW_MAX_LENGTH = 512


def _fingerprinted_rows(engine: AsyncEngine) -> list:
    """Every declaration's fingerprinted columns, in id order."""
    from lean_explore.extract.index import _create_sync_engine

    sync_engine = _create_sync_engine(engine)
    try:
        with Session(sync_engine) as session:
            return list(
                session.execute(
                    select(
                        Declaration.id,
                        Declaration.name,
                        Declaration.module,
                        Declaration.docstring,
                        Declaration.source_text,
                        Declaration.informalization,
                        Declaration.dependencies,
                    ).order_by(Declaration.id)
                ).all()
            )
    finally:
        sync_engine.dispose()


def _embed_view(
    texts: list[str], model_name: str, view: str, fingerprint: str, directory: Path
) -> None:
    """Embed the view texts in half precision and publish the view."""
    from lean_explore.search.embedding_view import (
        build_embedding_view as write_embedding_view,
    )
    from lean_explore.util import EmbeddingClient

    client = EmbeddingClient(
        model_name=model_name,
        max_length=EMBEDDING_VIEW_MAX_LENGTH,
        half_precision=True,
    )
    write_embedding_view(
        texts,
        lambda batch: client._encode(batch, False),
        directory,
        model=model_name,
        view=view,
        max_length=EMBEDDING_VIEW_MAX_LENGTH,
        fingerprint=fingerprint,
    )


async def build_embedding_view(
    engine: AsyncEngine,
    output_directory: Path | None = None,
    model_name: str | None = None,
    view: str | None = None,
) -> bool:
    """Build the optional additional embedding view the tree ranker can read.

    Embeds another text of every declaration (by default its name, statement
    and description together) with ``model_name``. Nothing is built unless a
    model is given here or in LEAN_EXPLORE_EMBEDDING_VIEW_MODEL. Run after
    build_text_index: the view records the same fingerprint.

    Args:
        engine: Async database engine (URL extracted for sync access).
        output_directory: Directory to save the view in. Defaults to the
            active data path.
        model_name: Embedding model. Defaults to the environment variable.
        view: "combined" or "formal". Defaults to the environment variable,
            then "combined".

    Returns:
        Whether a view was built.
    """
    import os

    from lean_explore.search.embedding_view import (
        EMBEDDING_VIEW_DIRNAME,
        view_text,
    )
    from lean_explore.search.text_index import declarations_fingerprint

    model_name = model_name or os.getenv(EMBEDDING_VIEW_MODEL_ENV)
    if not model_name:
        return False
    view = view or os.getenv(EMBEDDING_VIEW_NAME_ENV) or "combined"
    from lean_explore.extract.index import _resolve_output_directory

    output_directory = _resolve_output_directory(output_directory)
    rows = _fingerprinted_rows(engine)
    if not rows:
        logger.warning("No declarations found for the embedding view")
        return False
    fingerprint = declarations_fingerprint(
        (row[0], row[1] or "", *row[2:]) for row in rows
    )
    texts = [
        view_text(view, row.name or "", row.source_text, row.informalization)
        for row in rows
    ]
    directory = output_directory / EMBEDDING_VIEW_DIRNAME
    _embed_view(texts, model_name, view, fingerprint, directory)
    logger.info(
        "Saved the %s embedding view of %s to %s",
        view,
        model_name,
        output_directory / EMBEDDING_VIEW_DIRNAME,
    )
    return True
