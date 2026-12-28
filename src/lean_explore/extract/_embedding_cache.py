"""Read the embeddings that earlier extraction databases hold.

An embedding is reused for any declaration whose informalization gives the
same text to embed.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from lean_explore.extract._cache import load_cache_from_databases
from lean_explore.util.descriptions import (
    EMBEDDED_TEXT_VERSION,
    embedded_text,
    is_structured,
)


@dataclass
class EmbeddingCaches:
    """Container for embedding caches.

    Stores embeddings as the raw float32 bytes found in the databases, which
    are written back unchanged.
    """

    by_text: dict[str, bytes]
    """The embedding of each embedded text."""


def _read_cached_embeddings(
    db_path: Path, text_version: int
) -> Iterator[tuple[str, bytes]]:
    """Yield embedding cache entries stored in one database.

    Uses sync sqlite3 directly to avoid SQLAlchemy ORM overhead and TypeDecorator
    deserialization; embeddings stay raw bytes until actually used.

    Args:
        db_path: Path to a lean_explore.db file.
        text_version: The version of the texts that were embedded. Those of
            descriptions with lists are left out if it is an earlier one.

    Yields:
        (embedded text, raw embedding bytes) for each embedded declaration.
    """
    with closing(sqlite3.connect(db_path)) as connection:
        cursor = connection.execute(
            """
            SELECT informalization, informalization_embedding
            FROM declarations
            WHERE informalization_embedding IS NOT NULL
            """
        )
        for informalization, informalization_embedding in cursor:
            if informalization is None or not _is_float32(informalization_embedding):
                continue
            if text_version == EMBEDDED_TEXT_VERSION or not is_structured(
                informalization
            ):
                yield embedded_text(informalization), informalization_embedding


def _is_float32(data: object) -> bool:
    """Whether stored data can be float32 values.

    Anything else is left out of the cache, so the embedding is generated again
    rather than copied, as reading it later would fail.
    """
    return isinstance(data, bytes) and len(data) > 0 and len(data) % 4 == 0


def load_embedding_caches(
    database_files: list[Path], text_version: int = 1
) -> EmbeddingCaches:
    """Load embeddings from all discovered databases.

    Args:
        database_files: List of database file paths to scan
        text_version: The ``EMBEDDED_TEXT_VERSION`` their embeddings were made
            with. The first is safe where it is not known.

    Returns:
        EmbeddingCaches mapping embedded text to raw embedding bytes
    """
    return EmbeddingCaches(
        by_text=load_cache_from_databases(
            database_files,
            partial(_read_cached_embeddings, text_version=text_version),
            "embeddings",
        )
    )
