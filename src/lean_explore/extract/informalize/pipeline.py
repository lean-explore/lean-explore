"""Generate informal natural language descriptions for Lean declarations.

Reads declarations from the database, generates informal descriptions with a
language model, and updates the informalization field.

What the model is shown for a declaration is its statement context when
source extraction recorded one (the statement with the section variables and
included hypotheses it uses, or the signature Lean printed when a statement
export was given), and otherwise its source up to the proof with
its stored docstring; with either come the definitions of the terms the
statement uses. A fingerprint of all of it is stored with each description.

Informalizations from previous extraction databases are reused first, when a
declaration of the same name was described from inputs with the same
fingerprint. A description therefore survives a change to a proof and is
regenerated when the statement, the scope it relies on, or a definition it
quotes changes. Descriptions stored without a fingerprint, by earlier
versions, are not reused. The remaining declarations are grouped by module
and sent to the model several per request (see ``generation``).
"""

import logging
import re
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import Connection, create_engine, inspect, select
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
    store_informalizations,
)
from lean_explore.extract.informalize.grouping import plan_groups
from lean_explore.extract.informalize.prompt import (
    PromptDeclaration,
    input_fingerprint,
)
from lean_explore.extract.informalize.statement import statement_text
from lean_explore.extract.informalize.terms import TermIndex, parse_dependencies
from lean_explore.extract.source.comments import blank_comments, comment_spans
from lean_explore.extract.source.scope import mask_strings
from lean_explore.models import (
    Declaration,
    InformalizationInput,
    StatementContext,
    create_table_if_missing,
)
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

_INNERMOST_BRACKETS = re.compile(r"\[[^\[\]]*\]")

Contexts = dict[str, tuple[str, str | None]]
"""Statement context and note of each declaration that has one, by name."""

DeclarationRow = tuple[int, str, str, str, str | None, str | None]
"""Id, name, module, source text, docstring and dependencies."""


# --- Database Loading ---


def _has_table(connection: Connection, table: str) -> bool:
    """Whether a database has a table that older extractions lack."""
    return inspect(connection).has_table(table)


async def _load_statement_contexts(session: AsyncSession) -> Contexts:
    """Load every recorded statement context and note, by declaration name."""
    connection = await session.connection()
    if not await connection.run_sync(_has_table, StatementContext.__tablename__):
        return {}
    result = await session.execute(
        select(StatementContext.name, StatementContext.context, StatementContext.note)
    )
    return {name: (context, note) for name, context, note in result}


async def _ensure_fingerprint_table(session: AsyncSession) -> None:
    """Create the fingerprint table in a database made before it existed."""
    connection = await session.connection()
    await connection.run_sync(create_table_if_missing, InformalizationInput)
    await session.commit()


def _own_doc_comment(statement: str) -> str:
    """Find the doc comment that documents a declaration.

    Args:
        statement: The declaration's source.

    Returns:
        The first doc comment, if only attributes, other comments and
        wrappers such as ``open Nat in`` stand before it; otherwise nothing.
        ``/-- … -/`` inside a string literal or after the declaration has
        begun is not its doc comment.
    """
    code = mask_strings(blank_comments(statement))
    for start, end in comment_spans(statement):
        if not statement.startswith("/--", start):
            continue
        before = code[:start]
        while _INNERMOST_BRACKETS.search(before):
            before = _INNERMOST_BRACKETS.sub("", before)
        before = before.strip("@ \n\t")
        is_own = not before or before.split()[-1] == "in"
        return statement[start + 3 : end - 2] if is_own else ""
    return ""


def _statement(source_text: str, docstring: str | None) -> str:
    """Write what is shown for a declaration without a statement context.

    The stored docstring is added when the source does not hold it, as for a
    docstring that doc-gen4 reports from elsewhere.
    """
    statement = statement_text(source_text)
    documentation = " ".join((docstring or "").split())
    # Only the declaration's doc comment counts: the words can also occur in
    # the code itself.
    comment = " ".join(_own_doc_comment(statement).split())
    if documentation and documentation not in comment:
        return f"/-- {(docstring or '').strip()} -/\n{statement}"
    return statement


def _target(row: DeclarationRow, contexts: Contexts, terms: TermIndex) -> Target:
    """Build what the model is shown for one declaration."""
    identifier, name, module, source_text, docstring, dependencies = row
    context, note = contexts.get(name, (None, None))
    statement = context or _statement(source_text, docstring)
    quoted = tuple(terms.terms_for([parse_dependencies(dependencies)]))
    fingerprint = input_fingerprint(PromptDeclaration(name, statement, note), quoted)
    return Target(identifier, name, module, statement, note, quoted, fingerprint)


async def _load_term_index(session: AsyncSession, contexts: Contexts) -> TermIndex:
    """Index every declaration's definition for quoting in prompts."""
    result = await session.execute(
        select(Declaration.name, Declaration.source_text, Declaration.dependencies)
    )
    rows = ((name, source, dependencies) for name, source, dependencies in result)
    return TermIndex.from_rows(rows, contexts)


async def _get_rows_to_process(
    session: AsyncSession, limit: int | None
) -> list[DeclarationRow]:
    """Query the declarations that need informalization.

    Only the columns a prompt needs are read, which leaves embeddings out.
    """
    statement = select(
        Declaration.id,
        Declaration.name,
        Declaration.module,
        Declaration.source_text,
        Declaration.docstring,
        Declaration.dependencies,
    ).where(Declaration.informalization.is_(None))
    if limit:
        statement = statement.limit(limit)
    result = await session.execute(statement)
    return [tuple(row) for row in result]  # type: ignore[misc]


# --- Cross-Database Cache Loading ---


def _read_cached_informalizations(
    db_path: Path,
) -> Iterator[tuple[tuple[str, str], str]]:
    """Yield informalization cache entries stored in one database.

    Args:
        db_path: Path to a lean_explore.db file.

    Yields:
        ((name, input fingerprint), informalization) for each declaration
        that was described with a recorded fingerprint. A database written
        before fingerprints were recorded yields nothing.
    """
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with Session(engine) as session:
            if not _has_table(session.connection(), InformalizationInput.__tablename__):
                return
            statement = select(
                Declaration.name,
                InformalizationInput.fingerprint,
                Declaration.informalization,
            ).join(InformalizationInput, InformalizationInput.name == Declaration.name)
            for name, fingerprint, informalization in session.execute(statement):
                if informalization is not None:
                    yield (name, fingerprint), informalization
    finally:
        engine.dispose()


def _load_cache_from_databases(database_files: list[Path]) -> InformalizationCache:
    """Load informalizations from all discovered databases.

    Args:
        database_files: List of database file paths to scan

    Returns:
        Dictionary mapping (name, input fingerprint) -> informalization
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
        cache: Map of (name, input fingerprint) to cached informalizations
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
                InformalizationResult(t.id, t.name, informal, t.fingerprint)
                for t, informal in batch
            ],
        )
        if batch_number % 10 == 0 or batch_number == total_batches:
            logger.info("Committed batch %d/%d", batch_number, total_batches)

    return len(hits), remaining


# --- Pipeline Phases ---


async def _apply_cache_phase(
    session: AsyncSession,
    targets: list[Target],
    cache: InformalizationCache,
    commit_batch_size: int,
) -> list[Target]:
    """Fill in cache hits.

    Args:
        session: Async database session for the search database.
        targets: Declarations that need an informalization.
        cache: Map of (name, input fingerprint) to cached informalizations.
        commit_batch_size: Number of updates to batch before committing.

    Returns:
        Declarations that still need a request, in file order by module.
    """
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
        max_concurrent=max_concurrent,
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


async def _load_targets(session: AsyncSession, limit: int | None) -> list[Target]:
    """Find the declarations to describe and what the model is shown for each."""
    rows = await _get_rows_to_process(session, limit)
    logger.info("Found %d declarations needing informalization", len(rows))
    if not rows:
        logger.info("No declarations to process")
        return []
    contexts = await _load_statement_contexts(session)
    logger.info("Loaded %d statement contexts", len(contexts))
    terms = await _load_term_index(session, contexts)
    return [_target(row, contexts, terms) for row in rows]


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

    Raises:
        ValueError: If the provider is unknown or ``group_size`` is not
            positive.
        RuntimeError: If the provider cannot be set up, rejects the requests
            for a reason no retry can fix, or describes none of the
            declarations.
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
        targets = await _load_targets(session, limit)
        if not targets:
            return
        await _ensure_fingerprint_table(session)
        remaining = await _apply_cache_phase(session, targets, cache, commit_batch_size)
        if remaining:
            own = generator is None
            if generator is None:
                generator = create_text_generator(provider, model, reasoning_effort)
            try:
                await _generate_phase(
                    session,
                    remaining,
                    generator,
                    group_size=group_size,
                    max_concurrent=max_concurrent,
                    commit_batch_size=commit_batch_size,
                )
            finally:
                # A provider that keeps a server running is stopped here; one
                # passed in belongs to the caller.
                close = getattr(generator, "close", None)
                if own and close is not None:
                    await close()
