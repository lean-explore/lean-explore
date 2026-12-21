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
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace

from sqlalchemy import ColumnElement, and_, case, false, or_, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract._cache import discover_database_files
from lean_explore.extract.informalize.generation import (
    InformalizationCache,
    InformalizationResult,
    InformalizationRun,
    Target,
    process_groups,
)
from lean_explore.extract.informalize.grouping import plan_groups
from lean_explore.extract.informalize.reuse import (
    apply_cache_to_targets,
    load_informalization_cache,
)
from lean_explore.extract.informalize.targets import (
    DECLARATION_COLUMNS,
    DeclarationRow,
    load_targets,
)
from lean_explore.extract.ownership import load_owners, packages_of_rows
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.models import (
    Declaration,
    DeclarationPackage,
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
        ValueError: If a name is not a registered package.
    """
    unknown = [name for name in packages if name not in PACKAGE_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown package(s) {', '.join(unknown)}; "
            f"registered: {', '.join(PACKAGE_REGISTRY)}"
        )
    ranks: dict[str, int] = {}
    for name in packages:
        ranks.setdefault(name, len(ranks))
    return ranks


def _in_package(name: str) -> ColumnElement[bool]:
    """Select a package's rows, as ``packages_of_rows`` tells whose they are.

    These are the rows recorded for it and, for a curated package, those
    without a record whose module has one of its prefixes.
    """
    recorded = select(DeclarationPackage.name).where(DeclarationPackage.package == name)
    configuration = PACKAGE_REGISTRY[name]
    if not configuration.curated:
        return Declaration.name.in_(recorded)
    by_prefix = or_(
        false(),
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
            for prefix in configuration.module_prefixes
        ),
    )
    unrecorded = Declaration.name.notin_(select(DeclarationPackage.name))
    return or_(Declaration.name.in_(recorded), and_(by_prefix, unrecorded))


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
    cache_hits, remaining = await apply_cache_to_targets(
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
    return sorted(
        remaining,
        key=lambda target: (
            ranks.get(target.package or "", 0),
            target.module,
            target.package or "",
            target.id,
        ),
    )


async def _generate_phase(
    session: AsyncSession,
    remaining: list[Target],
    generator: TextGenerator,
    *,
    group_size: int,
    max_concurrent: int,
    commit_batch_size: int,
    on_request: Callable[[Sequence[str], bool], None] | None,
) -> None:
    """Generate informalizations for cache misses with the model.

    Args:
        session: Async database session for the search database.
        remaining: Declarations that still need informalization.
        generator: Model that answers the requests.
        group_size: Largest number of declarations in one request.
        max_concurrent: Maximum number of concurrent requests.
        commit_batch_size: Number of updates to batch before committing.
        on_request: Told of each request, as in ``informalize_declarations``.
    """
    logger.info("Phase 2: Sending requests for remaining declarations...")
    run = InformalizationRun(
        session=session,
        generator=generator,
        max_concurrent=max_concurrent,
        commit_batch_size=commit_batch_size,
        on_request=on_request,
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
    owners = await packages_of_rows(session, await load_owners(session))
    rows = await _get_rows_to_process(session, limit, ranks)
    logger.info("Found %d declarations needing informalization", len(rows))
    if not rows:
        logger.info("No declarations to process")
        return []
    targets = await load_targets(session, rows)
    return [replace(target, package=owners[target.name]) for target in targets]


@asynccontextmanager
async def _generator_for_run(
    generator: TextGenerator | None,
    provider: str,
    model: str | None,
    reasoning_effort: str | None,
) -> AsyncIterator[TextGenerator]:
    """Yield the model of a run, creating it unless the caller passed one.

    A provider that keeps a server running is stopped when the block ends if
    it was created here; one passed in belongs to the caller.

    Args:
        generator: The caller's model, or None to create one.
        provider: Model provider to create one for.
        model: Model to use; None selects the provider's default.
        reasoning_effort: Reasoning effort to request; None selects the
            provider's default.

    Raises:
        ValueError: If the provider is unknown.
        RuntimeError: If the provider cannot be set up.
    """
    own = generator is None
    if generator is None:
        generator = create_text_generator(provider, model, reasoning_effort)
    try:
        yield generator
    finally:
        close = getattr(generator, "close", None)
        if own and close is not None:
            await close()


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
    on_request: Callable[[Sequence[str], bool], None] | None = None,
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
        on_request: Called after each request with the names it asked for and
            whether the model answered at all. It is not called for a request
            that the provider rejects for a reason no retry can fix.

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
    cache = load_informalization_cache(discover_database_files())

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
            async with _generator_for_run(
                generator, provider, model, reasoning_effort
            ) as run_generator:
                await _generate_phase(
                    session,
                    remaining,
                    run_generator,
                    group_size=group_size,
                    max_concurrent=max_concurrent,
                    commit_batch_size=commit_batch_size,
                    on_request=on_request,
                )
