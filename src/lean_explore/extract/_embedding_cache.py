"""Read the embeddings that earlier extraction databases hold.

An embedding is reused for any declaration with the same informalization.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract._cache import load_cache_from_databases


@dataclass
class EmbeddingCaches:
    """Container for embedding caches.

    Stores embeddings as the raw float32 bytes found in the databases, which
    are written back unchanged.
    """

    by_informalization: dict[str, bytes]


def _read_cached_embeddings(db_path: Path) -> Iterator[tuple[str, bytes]]:
    """Yield embedding cache entries stored in one database.

    Uses sync sqlite3 directly to avoid SQLAlchemy ORM overhead and TypeDecorator
    deserialization; embeddings stay raw bytes until actually used.

    Args:
        db_path: Path to a lean_explore.db file.

    Yields:
        (informalization, raw embedding bytes) for each embedded declaration.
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
            if informalization is not None and _is_float32(informalization_embedding):
                yield informalization, informalization_embedding


def _is_float32(data: object) -> bool:
    """Whether stored data can be float32 values.

    Anything else is left out of the cache, so the embedding is generated again
    rather than copied, as reading it later would fail.
    """
    return isinstance(data, bytes) and len(data) > 0 and len(data) % 4 == 0


def load_embedding_caches(database_files: list[Path]) -> EmbeddingCaches:
    """Load embeddings from all discovered databases.

    Args:
        database_files: List of database file paths to scan

    Returns:
        EmbeddingCaches mapping informalization text to raw embedding bytes
    """
    return EmbeddingCaches(
        by_informalization=load_cache_from_databases(
            database_files, _read_cached_embeddings, "embeddings"
        )
    )
