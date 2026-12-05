"""Generate informal natural language descriptions for Lean declarations.

Reads declarations from the database, generates informal descriptions with a
language model, and updates the informalization field.

What the model is shown for a declaration is its statement context when
source extraction recorded one (the statement with the section variables and
included hypotheses it uses), and otherwise its source up to the proof.
Informalizations from previous extraction databases are reused first, keyed by
declaration name and by that text, so a description survives a change to a
proof and is regenerated when the statement or its scope changes. The
remaining declarations are grouped by module and sent to the model several
per request (see ``generation``).
"""

import asyncio
import logging
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import Session

from lean_explore.extract._cache import (
    chunked,
    discover_database_files,
    load_cache_from_databases,
    split_cache_hits,
)
from lean_explore.extract.informalize.generation import (
    InformalizationCache,
    InformalizationResult,
    InformalizationRun,
    Target,
    process_groups,
)
from lean_explore.extract.informalize.grouping import plan_groups
from lean_explore.extract.informalize.statement import statement_text
from lean_explore.extract.informalize.terms import TermIndex, parse_dependencies
from lean_explore.models import Declaration, StatementContext
from lean_explore.util.text_generation import TextGenerator, create_text_generator

__all__ = [
    "InformalizationResult",
    "Target",
    "informalize_declarations",
]

logger = logging.getLogger(__name__)

DEFAULT_GROUP_SIZE = 8
"""Declarations asked for in one request.

Eight to sixteen measured as accurate as one per request with a model that
follows the output format, at a fraction of the cost.
"""


# --- Database Loading ---


def _has_statement_contexts(connection) -> bool:
    """Whether a database has the statement context table.

    Databases written before source extraction recorded contexts lack it.
    """
    return inspect(connection).has_table(StatementContext.__tablename__)


async def _load_statement_contexts(
    session: AsyncSession,
) -> dict[str, tuple[str, str | None]]:
    """Load every recorded statement context and note, by declaration name."""
    connection = await session.connection()
    if not await connection.run_sync(_has_statement_contexts):
        return {}
    result = await session.execute(
        select(StatementContext.name, StatementContext.context, StatementContext.note)
    )
    return {name: (context, note) for name, context, note in result}


def _target(
    declaration: Declaration, contexts: dict[str, tuple[str, str | None]]
) -> Target:
    """Build what the model is shown for one declaration."""
    context, note = contexts.get(declaration.name, (None, None))
    return Target(
        id=declaration.id,
        name=declaration.name,
        module=declaration.module,
        statement=context or statement_text(declaration.source_text),
        note=note,
        dependencies=tuple(parse_dependencies(declaration.dependencies)),
    )


async def _load_term_index(session: AsyncSession) -> TermIndex:
    """Index the stored source of every declaration for term definitions."""
    result = await session.execute(
        select(Declaration.name, Declaration.source_text, Declaration.dependencies)
    )
    return TermIndex.from_rows(
        (name, source_text, dependencies) for name, source_text, dependencies in result
    )


async def _get_declarations_to_process(
    session: AsyncSession, limit: int | None
) -> list[Declaration]:
    """Query and return declarations that need informalization."""
    stmt = select(Declaration).where(Declaration.informalization.is_(None))
    if limit:
        stmt = stmt.limit(limit)
    result = await session.execute(stmt)
    return list(result.scalars().all())


# --- Cross-Database Cache Loading ---


def _read_cached_informalizations(
    db_path: Path,
) -> Iterator[tuple[tuple[str, str], str]]:
    """Yield informalization cache entries stored in one database.

    Args:
        db_path: Path to a lean_explore.db file.

    Yields:
        ((name, statement key), informalization) for each informalized
        declaration. The statement key is what the model was shown, so a
        description survives a change to the proof and is not reused once the
        statement or the scope it relies on changes.
    """
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with Session(engine) as session:
            contexts: dict[str, tuple[str, str | None]] = {}
            if _has_statement_contexts(session.connection()):
                contexts = {
                    name: (context, note)
                    for name, context, note in session.execute(
                        select(
                            StatementContext.name,
                            StatementContext.context,
                            StatementContext.note,
                        )
                    )
                }
            stmt = select(Declaration).where(Declaration.informalization.isnot(None))
            for declaration in session.execute(stmt).scalars():
                if declaration.informalization is not None:
                    key = _target(declaration, contexts).cache_key
                    yield key, declaration.informalization
    finally:
        engine.dispose()


def _load_cache_from_databases(database_files: list[Path]) -> InformalizationCache:
    """Load informalizations from all discovered databases.

    Args:
        database_files: List of database file paths to scan

    Returns:
        Dictionary mapping (name, statement key) -> informalization
    """
    return load_cache_from_databases(
        database_files, _read_cached_informalizations, "informalizations"
    )


async def _apply_cache_to_targets(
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
        cache: Map of (name, statement key) to cached informalizations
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
    # Raw SQL avoids ORM overhead for what can be hundreds of thousands of rows
    stmt = text("UPDATE declarations SET informalization = :inf WHERE id = :id")
    for batch_num, batch in enumerate(chunked(hits, commit_batch_size), 1):
        params = [{"id": target.id, "inf": informal} for target, informal in batch]
        connection = await session.connection()
        await connection.execute(stmt, params)
        await session.commit()
        if batch_num % 10 == 0 or batch_num == total_batches:
            logger.info("Committed batch %d/%d", batch_num, total_batches)

    return len(hits), remaining


# --- Pipeline Phases ---


async def _apply_cache_phase(
    session: AsyncSession,
    cache: InformalizationCache,
    limit: int | None,
    commit_batch_size: int,
) -> list[Target]:
    """Find declarations needing informalization and fill in cache hits.

    Args:
        session: Async database session for the search database.
        cache: Map of (name, statement key) to cached informalizations.
        limit: Maximum number of declarations to process (None for all).
        commit_batch_size: Number of updates to batch before committing.

    Returns:
        Declarations that still need a request, in file order by module.
    """
    declarations = await _get_declarations_to_process(session, limit)
    logger.info("Found %d declarations needing informalization", len(declarations))
    if not declarations:
        logger.info("No declarations to process")
        return []

    contexts = await _load_statement_contexts(session)
    logger.info("Loaded %d statement contexts", len(contexts))
    targets = [_target(declaration, contexts) for declaration in declarations]

    logger.info("Phase 1: Applying cached informalizations...")
    cache_hits, remaining = await _apply_cache_to_targets(
        session, targets, cache, commit_batch_size
    )
    logger.info(
        "Applied %d informalizations from cache, %d remaining need requests",
        cache_hits,
        len(remaining),
    )
    if not remaining:
        logger.info("All declarations served from cache, no requests needed")
    # Rows are inserted in file order, so the id orders a module's declarations.
    return sorted(remaining, key=lambda target: (target.module, target.id))


async def _generate_phase(
    session: AsyncSession,
    remaining: list[Target],
    generator: TextGenerator,
    *,
    group_size: int,
    max_concurrent: int,
    commit_batch_size: int,
) -> None:
    """Generate informalizations for cache misses with the model.

    Args:
        session: Async database session for the search database.
        remaining: Declarations that still need informalization.
        generator: Model that answers the requests.
        group_size: Largest number of declarations in one request.
        max_concurrent: Maximum number of concurrent requests.
        commit_batch_size: Number of updates to batch before committing.
    """
    logger.info("Phase 2: Sending requests for remaining declarations...")
    run = InformalizationRun(
        session=session,
        generator=generator,
        terms=await _load_term_index(session),
        semaphore=asyncio.Semaphore(max_concurrent),
        commit_batch_size=commit_batch_size,
    )
    groups = plan_groups(remaining, group_size)
    logger.info("Planned %d requests for %d declarations", len(groups), len(remaining))
    processed = await process_groups(run, groups)
    logger.info(
        "Informalization complete. Described %d/%d remaining declarations",
        processed,
        len(remaining),
    )


# --- Public API ---


async def informalize_declarations(
    search_db_engine: AsyncEngine,
    *,
    provider: str = "openrouter",
    model: str | None = None,
    reasoning_effort: str | None = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    commit_batch_size: int = 1000,
    max_concurrent: int = 10,
    limit: int | None = None,
    generator: TextGenerator | None = None,
) -> None:
    """Generate informalizations for declarations missing them.

    Args:
        search_db_engine: Async database engine for search database (Declaration table)
        provider: Model provider: ``openrouter``, ``codex`` or ``claude``.
        model: Model to use; None selects the provider's default.
        reasoning_effort: Reasoning effort to request; None selects the
            provider's default.
        group_size: Largest number of declarations asked for in one request.
        commit_batch_size: Number of updates to batch before committing to database
        max_concurrent: Maximum number of concurrent requests
        limit: Maximum number of declarations to process (None for all)
        generator: Model to send requests to, in place of the one that
            ``provider``, ``model`` and ``reasoning_effort`` select.
    """
    logger.info("Starting informalization process...")
    logger.info(
        "Provider: %s, Model: %s, Group size: %d, Max concurrent: %d",
        provider,
        model or "provider default",
        group_size,
        max_concurrent,
    )

    logger.info("Discovering existing databases for cache...")
    cache = _load_cache_from_databases(discover_database_files())

    async with AsyncSession(search_db_engine, expire_on_commit=False) as session:
        remaining = await _apply_cache_phase(session, cache, limit, commit_batch_size)
        if remaining:
            if generator is None:
                generator = create_text_generator(provider, model, reasoning_effort)
            await _generate_phase(
                session,
                remaining,
                generator,
                group_size=group_size,
                max_concurrent=max_concurrent,
                commit_batch_size=commit_batch_size,
            )
