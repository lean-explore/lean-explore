"""Building the optional additional embedding view of an extraction.

Part of the index step (see lean_explore.extract.index, which re-exports
``build_embedding_view``).
"""

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import Session

from lean_explore.models import Declaration
from lean_explore.util.descriptions import is_structured

if TYPE_CHECKING:
    from lean_explore.search.embedding_view import KnownVectors

logger = logging.getLogger("lean_explore.extract.index")

EMBEDDING_VIEW_MODEL_ENV = "LEAN_EXPLORE_EMBEDDING_VIEW_MODEL"
"""Embedding model of the optional additional view; unset builds no view."""

EMBEDDING_VIEW_NAME_ENV = "LEAN_EXPLORE_EMBEDDING_VIEW_NAME"
"""The view's text: "combined" (the default) or "formal"."""

EMBEDDING_VIEW_MAX_LENGTH = 512


def _fingerprinted_rows(sync_engine: Engine) -> list[Any]:
    """Every declaration's fingerprinted columns, in id order."""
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


def _fingerprint(rows: Sequence[Any]) -> str:
    """Return the fingerprint that a view of these declarations records."""
    from lean_explore.search.text_index import declarations_fingerprint

    return declarations_fingerprint((row[0], row[1] or "", *row[2:]) for row in rows)


def _view_texts(rows: Sequence[Any], view: str) -> list[str]:
    """Return the text of each declaration in a view."""
    from lean_explore.search.embedding_view import view_text

    return [
        view_text(view, row.name or "", row.source_text, row.informalization)
        for row in rows
    ]


def _digest(text: str) -> bytes:
    return hashlib.blake2b(
        text.encode("utf-8", "surrogatepass"), digest_size=16
    ).digest()


def _known_vectors(
    texts: Sequence[str], model_name: str, view: str, earlier: Path
) -> "KnownVectors | None":
    """Find the texts that an earlier version's view already embedded.

    Args:
        texts: The texts of the new view.
        model_name: The new view's embedding model.
        view: The new view's name.
        earlier: Directory of the earlier version, with its database and view.

    Returns:
        The vectors that can be copied, or None if the earlier view is missing,
        was made in another way or is not that of the database beside it.
    """
    from lean_explore.search.embedding_view import (
        EMBEDDING_VIEW_DIRNAME,
        VIEW_TEXT_VERSION,
        EmbeddingView,
        KnownVectors,
    )

    database = earlier / "lean_explore.db"
    try:
        made = EmbeddingView(earlier / EMBEDDING_VIEW_DIRNAME)
    except (OSError, ValueError, KeyError) as error:
        logger.warning("Embedding the whole view: %s", error)
        return None
    made_with = (made.model, made.view, made.max_length)
    wanted = (model_name, view, EMBEDDING_VIEW_MAX_LENGTH)
    if made_with != wanted or made.text_version not in (3, VIEW_TEXT_VERSION):
        logger.info("Embedding the whole view: the earlier one was made otherwise")
        return None
    rows = _fingerprinted_rows(
        create_engine(f"sqlite:///file:{database}?mode=ro&uri=true")
    )
    if len(rows) != len(made) or _fingerprint(rows) != made.fingerprint:
        logger.warning("Embedding the whole view: the earlier one is out of date")
        return None
    lists_as_stored = view == "combined" and made.text_version == 3
    row_of = {
        _digest(text): row
        for row, text in enumerate(_view_texts(rows, view))
        if not (lists_as_stored and is_structured(rows[row].informalization or ""))
    }
    found = np.array([row_of.get(_digest(text), -1) for text in texts], dtype=np.int64)
    logger.info("Reusing %d of %d view vectors", np.sum(found >= 0), len(texts))
    return KnownVectors(made.vectors, found)


def _embed_view(
    texts: list[str],
    model_name: str,
    view: str,
    fingerprint: str,
    directory: Path,
    known: "KnownVectors | None",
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
    try:
        write_embedding_view(
            texts,
            lambda batch: client._encode(batch, False),
            directory,
            model=model_name,
            view=view,
            max_length=EMBEDDING_VIEW_MAX_LENGTH,
            fingerprint=fingerprint,
            known=known,
        )
    finally:
        client.close()


async def build_embedding_view(
    engine: AsyncEngine,
    output_directory: Path | None = None,
    model_name: str | None = None,
    view: str | None = None,
    earlier: Path | None = None,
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
        earlier: Directory of an earlier version. The vectors of its view are
            reused for the declarations whose text is the same.

    Returns:
        Whether a view was built.
    """
    import os

    from lean_explore.search.embedding_view import EMBEDDING_VIEW_DIRNAME

    model_name = model_name or os.getenv(EMBEDDING_VIEW_MODEL_ENV)
    if not model_name:
        return False
    view = view or os.getenv(EMBEDDING_VIEW_NAME_ENV) or "combined"
    from lean_explore.extract.index import (
        _create_sync_engine,
        _resolve_output_directory,
    )

    output_directory = _resolve_output_directory(output_directory)
    rows = _fingerprinted_rows(_create_sync_engine(engine))
    if not rows:
        logger.warning("No declarations found for the embedding view")
        return False
    fingerprint = _fingerprint(rows)
    texts = _view_texts(rows, view)
    known = _known_vectors(texts, model_name, view, earlier) if earlier else None
    directory = output_directory / EMBEDDING_VIEW_DIRNAME
    _embed_view(texts, model_name, view, fingerprint, directory, known)
    logger.info(
        "Saved the %s embedding view of %s to %s",
        view,
        model_name,
        output_directory / EMBEDDING_VIEW_DIRNAME,
    )
    return True
