"""Generate informal natural language descriptions for Lean declarations.

Reads declarations from the database, generates informal descriptions with a
language model, and updates the informalization field.

What the model is shown for a declaration is its statement context when
source extraction recorded one (the statement with the section variables and
included hypotheses it uses), and otherwise its source up to the proof with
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
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path

from sqlalchemy import ColumnElement, and_, case, create_engine, or_, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import Session

from lean_explore.extract._cache import (
    chunked,
    discover_database_files,
    load_cache_from_databases,
    split_cache_hits,
)
from lean_explore.extract.informalize.generation import (
    CacheKey,
    InformalizationCache,
    InformalizationResult,
    InformalizationRun,
    Target,
    process_groups,
    store_informalizations,
)
from lean_explore.extract.informalize.grouping import plan_groups
from lean_explore.extract.informalize.targets import (
    DECLARATION_COLUMNS,
    DeclarationRow,
    has_table,
    load_targets,
)
from lean_explore.extract.informalize.terms import parse_dependencies
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.models import (
    Declaration,
    InformalizationInput,
    add_column_if_missing,
    create_table_if_missing,
)
from lean_explore.util.text_generation import TextGenerator, create_text_generator

__all__ = [
    "InformalizationBudgetError",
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


class InformalizationBudgetError(RuntimeError):
    """More declarations need a description than a run may send to the model.

    Attributes:
        needed: Declarations that need a request.
        allowed: Most declarations the run may send.
    """

    def __init__(self, needed: int, allowed: int) -> None:
        """Record the two counts and say what to do about them."""
        self.needed = needed
        self.allowed = allowed
        super().__init__(
            f"{needed} declarations need a description, more than the "
            f"{allowed} this run may send to the model; nothing was sent. "
            "Raise the limit to describe them"
        )


async def _ensure_fingerprint_table(session: AsyncSession) -> None:
    """Create the fingerprint table, or its newer column, in an older database."""
    connection = await session.connection()
    await connection.run_sync(create_table_if_missing, InformalizationInput)
    await connection.run_sync(add_column_if_missing, InformalizationInput, "terms")
    await session.commit()


def _package_ranks(packages: Sequence[str]) -> dict[str, int]:
    """Give each selected package its place in the order it was named in.

    Raises:
        ValueError: If a name is not a registered package, or the package
            has no module prefixes, which are what selects its declarations.
    """
    unknown = [name for name in packages if name not in PACKAGE_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown package(s) {', '.join(unknown)}; "
            f"registered: {', '.join(PACKAGE_REGISTRY)}"
        )
    unselectable = [
        name for name in packages if not PACKAGE_REGISTRY[name].module_prefixes
    ]
    if unselectable:
        raise ValueError(
            f"Package(s) {', '.join(unselectable)} have no module prefixes "
            "and cannot be selected by name"
        )
    ranks: dict[str, int] = {}
    for name in packages:
        ranks.setdefault(name, len(ranks))
    return ranks


def _rank(module: str, ranks: dict[str, int]) -> int | None:
    """Return the place of a module's package among the selected ones."""
    for name, rank in ranks.items():
        if PACKAGE_REGISTRY[name].should_include_module(module):
            return rank
    return None


def _in_package(name: str) -> ColumnElement[bool]:
    """Write a package's ``should_include_module`` as a condition in SQL."""
    return or_(
        *(
            or_(
                Declaration.module == prefix,
                # The modules below the prefix, compared as the bytes they
                # are: "/" is the character after ".". ``LIKE`` would ignore
                # case and miss the index.
                and_(
                    Declaration.module >= f"{prefix}.",
                    Declaration.module < f"{prefix}/",
                ),
            )
            for prefix in PACKAGE_REGISTRY[name].module_prefixes
        )
    )


async def _get_rows_to_process(
    session: AsyncSession, limit: int | None, ranks: dict[str, int]
) -> list[DeclarationRow]:
    """Query the declarations that need informalization.

    Only the columns a prompt needs are read, which leaves embeddings out.
    With packages selected, only their declarations are read, those of the
    package named first coming first, and the limit counts among them.
    """
    statement = select(*DECLARATION_COLUMNS).where(
        Declaration.informalization.is_(None)
    )
    if ranks:
        # The conditions select, so that the index on the module is used;
        # the same conditions as a column order the packages.
        rank = case(*((_in_package(name), rank) for name, rank in ranks.items()))
        selected = or_(*(_in_package(name) for name in ranks))
        statement = statement.where(selected).order_by(rank, Declaration.id)
    if limit:
        statement = statement.limit(limit)
    result = await session.execute(statement)
    return [tuple(row) for row in result]  # type: ignore[misc]


# --- Cross-Database Cache Loading ---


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


def _load_cache_from_databases(database_files: list[Path]) -> InformalizationCache:
    """Load informalizations from all discovered databases.

    Args:
        database_files: List of database file paths to scan

    Returns:
        Dictionary mapping each cache key to its informalization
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


# --- Pipeline Phases ---


async def _apply_cache_phase(
    session: AsyncSession,
    targets: list[Target],
    cache: InformalizationCache,
    commit_batch_size: int,
    ranks: dict[str, int],
) -> list[Target]:
    """Fill in cache hits.

    Args:
        session: Async database session for the search database.
        targets: Declarations that need an informalization.
        cache: Map of cache key to cached informalizations.
        commit_batch_size: Number of updates to batch before committing.
        ranks: Place of each selected package in the order to describe them
            in; empty when no packages were selected.

    Returns:
        Declarations that still need a request, in file order by module,
        the selected packages one after the other.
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
    # The sort is stable, so the packages keep the order they were selected in.
    remaining.sort(key=lambda target: (target.module, target.id))
    return sorted(
        remaining,
        key=lambda target: _rank(target.module, ranks) or 0,
    )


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


async def _load_targets(
    session: AsyncSession, limit: int | None, ranks: dict[str, int]
) -> list[Target]:
    """Find the declarations to describe and what the model is shown for each."""
    rows = await _get_rows_to_process(session, limit, ranks)
    logger.info("Found %d declarations needing informalization", len(rows))
    if not rows:
        logger.info("No declarations to process")
        return []
    return await load_targets(session, rows)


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
    packages: Sequence[str] = (),
    max_generated: int | None = None,
    exclude: Collection[str] = (),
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
        packages: Registry names of the packages to describe. The first
            request for each group of declarations is sent in the order the
            packages are named in. With several requests in flight the last
            of one package and the first of the next overlap, and a request
            that is repeated, for a failure or for names missing from an
            answer, can follow requests of a later package. Empty describes
            every declaration.
        max_generated: Most declarations that may be sent to the model. It
            is checked once the reused descriptions are stored and before
            the first request, so a run that would exceed it sends nothing.
            None sets no limit.
        exclude: Names of declarations to leave without a description, such
            as those the model has failed on too often.

    Raises:
        ValueError: If the provider or a package is unknown or ``group_size``
            is not positive.
        InformalizationBudgetError: If more declarations need a request than
            ``max_generated`` allows.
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

    ranks = _package_ranks(packages)
    logger.info("Discovering existing databases for cache...")
    cache = _load_cache_from_databases(discover_database_files())

    async with AsyncSession(search_db_engine, expire_on_commit=False) as session:
        targets = await _load_targets(session, limit, ranks)
        targets = [target for target in targets if target.name not in exclude]
        if not targets:
            return
        await _ensure_fingerprint_table(session)
        remaining = await _apply_cache_phase(
            session, targets, cache, commit_batch_size, ranks
        )
        if max_generated is not None and len(remaining) > max_generated:
            raise InformalizationBudgetError(len(remaining), max_generated)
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
