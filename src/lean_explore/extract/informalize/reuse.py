"""Reuse the descriptions that earlier extraction databases hold.

An earlier description applies to a declaration of the same name whose
prompt inputs have the same fingerprint and whose statement refers to the
same declarations.
"""

import logging
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from lean_explore.extract._cache import (
    chunked,
    load_cache_from_databases,
    split_cache_hits,
)
from lean_explore.extract.informalize.generation import (
    CacheKey,
    InformalizationCache,
    InformalizationResult,
    Target,
    store_informalizations,
)
from lean_explore.extract.informalize.targets import has_table
from lean_explore.extract.informalize.terms import parse_dependencies
from lean_explore.models import Declaration, InformalizationInput

logger = logging.getLogger(__name__)


def _read_cached_informalizations(db_path: Path) -> Iterator[tuple[CacheKey, str]]:
    """Yield informalization cache entries stored in one database.

    Args:
        db_path: Path to a lean_explore.db file.

    Yields:
        (cache key, informalization) for each declaration that was described
        with a recorded fingerprint. The key holds the declarations the
        stored row refers to, which are those the description was made for.
        A database written before fingerprints were recorded yields nothing.
    """
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with Session(engine) as session:
            if not has_table(session.connection(), InformalizationInput.__tablename__):
                return
            statement = select(
                Declaration.name,
                InformalizationInput.fingerprint,
                Declaration.dependencies,
                Declaration.informalization,
            ).join(InformalizationInput, InformalizationInput.name == Declaration.name)
            for name, fingerprint, dependencies, text in session.execute(statement):
                if text is not None:
                    references = tuple(parse_dependencies(dependencies))
                    yield (name, fingerprint, references), text
    finally:
        engine.dispose()


def load_informalization_cache(database_files: list[Path]) -> InformalizationCache:
    """Load informalizations from all discovered databases.

    Args:
        database_files: List of database file paths to scan

    Returns:
        Dictionary mapping each cache key to its informalization
    """
    return load_cache_from_databases(
        database_files, _read_cached_informalizations, "informalizations"
    )


async def apply_cache_to_targets(
    session: AsyncSession,
    targets: list[Target],
    cache: InformalizationCache,
    commit_batch_size: int = 1000,
) -> tuple[int, list[Target]]:
    """Apply cached informalizations to declarations.

    This is a fast first pass that applies all cache hits before any request
    is sent, so the log shows how many requests the run needs.

    Args:
        session: Async database session
        targets: Declarations to check against the cache
        cache: Map of cache key to cached informalizations
        commit_batch_size: Number of updates to batch before committing

    Returns:
        Tuple of (cache_hits_count, list of targets still needing a request)
    """
    hits, remaining = split_cache_hits(targets, cache, key=lambda t: t.cache_key)
    logger.info(
        "Cache matching complete: %d hits, %d misses", len(hits), len(remaining)
    )
    if not hits:
        return 0, remaining

    total_batches = (len(hits) + commit_batch_size - 1) // commit_batch_size
    logger.info(
        "Applying %d cached informalizations in %d batches...",
        len(hits),
        total_batches,
    )
    for batch_number, batch in enumerate(chunked(hits, commit_batch_size), 1):
        await store_informalizations(
            session,
            [
                InformalizationResult(
                    t.id, t.name, informal, t.fingerprint, t.term_names
                )
                for t, informal in batch
            ],
        )
        if batch_number % 10 == 0 or batch_number == total_batches:
            logger.info("Committed batch %d/%d", batch_number, total_batches)

    return len(hits), remaining
