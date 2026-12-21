"""Describe what lacks a description, within limits, and remember failures.

A scheduled run must not spend without bound, and must not ask for the same
description for ever. Three things keep it from that:

- two limits on how many declarations may be sent to the model, one for a
  run and one for the runs of the last days together, both checked before
  the first request and before an update clears any description;
- a count, kept in the working database, of the runs that asked for each
  declaration's description without getting one; a declaration at the limit
  is left out of later runs until its source changes or a person asks again;
- an outcome that says how many declarations were asked for and how many
  the model has been given up on, which the version's manifest records.

A model that answers nothing does not stop the run: the declarations are up
to date either way, and whether a version with that many declarations
undescribed is made is decided afterwards (see ``build``).
"""

import hashlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract.daily.builder.state import BuildState, generated_since
from lean_explore.extract.daily.settings import InformalizeOptions
from lean_explore.extract.informalize.pipeline import (
    InformalizationBudgetError,
    informalize_declarations,
)
from lean_explore.util.text_generation import TextGenerator

logger = logging.getLogger(__name__)

_CREATE = (
    "CREATE TABLE IF NOT EXISTS description_attempts ("
    "name TEXT PRIMARY KEY, source_hash TEXT NOT NULL, attempts INTEGER NOT NULL)"
)
_UNDESCRIBED = (
    "SELECT name, source_text FROM declarations WHERE informalization IS NULL"
)
_UNDESCRIBED_COUNT = "SELECT count(*) FROM declarations WHERE informalization IS NULL"
_UPSERT = (
    "INSERT INTO description_attempts (name, source_hash, attempts) "
    "VALUES (:name, :source_hash, :attempts) ON CONFLICT (name) DO UPDATE "
    "SET source_hash = excluded.source_hash, attempts = excluded.attempts"
)


@dataclass(frozen=True)
class Described:
    """What one run's description step did.

    Attributes:
        sent: Declarations the model was asked to describe.
        given_up: Declarations left out because earlier runs asked too often.
        failure: Why the model stopped answering, if it did.
    """

    sent: int = 0
    given_up: int = 0
    failure: str | None = None


def allowed_now(
    options: InformalizeOptions, state: BuildState, today: date
) -> int | None:
    """Return how many declarations this run may still send, or None for any."""
    limits = []
    if options.max_generated is not None:
        limits.append(options.max_generated)
    if options.max_generated_in_window is not None:
        first_day = today - timedelta(days=options.window_days - 1)
        used = generated_since(state, first_day)
        limits.append(max(options.max_generated_in_window - used, 0))
    return min(limits) if limits else None


async def _waiting(engine: AsyncEngine) -> dict[str, str]:
    """Return a digest of the source of each declaration without a description."""
    async with engine.connect() as connection:
        await connection.execute(text(_CREATE))
        await connection.commit()
        rows = await connection.execute(text(_UNDESCRIBED))
        return {
            name: hashlib.sha256((source or "").encode()).hexdigest()[:16]
            for name, source in rows
        }


async def _attempts(engine: AsyncEngine) -> dict[str, tuple[str, int]]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text("SELECT name, source_hash, attempts FROM description_attempts")
        )
        return {name: (source_hash, attempts) for name, source_hash, attempts in rows}


async def exhausted(engine: AsyncEngine, max_attempts: int) -> set[str]:
    """Return the declarations whose description was asked for too often.

    A declaration whose source changed since is asked for again.
    """
    waiting, attempts = await _waiting(engine), await _attempts(engine)
    return {
        name
        for name, (source_hash, made) in attempts.items()
        if made >= max_attempts and waiting.get(name) == source_hash
    }


async def reset_attempts(engine: AsyncEngine) -> None:
    """Forget every failed attempt, so each declaration is asked for again."""
    async with engine.begin() as connection:
        await connection.execute(text(_CREATE))
        await connection.execute(text("DELETE FROM description_attempts"))


async def _record_attempts(engine: AsyncEngine, asked: dict[str, str]) -> None:
    """Count an attempt for what was asked for and is still not described."""
    waiting, attempts = await _waiting(engine), await _attempts(engine)
    rows = []
    for name, source_hash in asked.items():
        if name in waiting:
            recorded, made = attempts.get(name, (source_hash, 0))
            made = made if recorded == source_hash else 0
            rows.append(
                {"name": name, "source_hash": source_hash, "attempts": made + 1}
            )
    gone = [{"name": name} for name in attempts if name not in waiting]
    async with engine.begin() as connection:
        if rows:
            await connection.execute(text(_UPSERT), rows)
        if gone:
            await connection.execute(
                text("DELETE FROM description_attempts WHERE name = :name"), gone
            )


def limit_check(
    allowed: int | None, given_up: int
) -> Callable[[AsyncSession], Awaitable[None]]:
    """Return a check of the limit to run inside the update's transaction.

    An update clears the descriptions whose inputs changed. Raising here,
    before it commits, keeps them when more would need describing than the
    run may send, so the index does not lose descriptions it cannot replace.

    Args:
        allowed: How many declarations the run may send, or None for any.
        given_up: Declarations without a description that will not be sent.
    """

    async def check(session: AsyncSession) -> None:
        if allowed is None:
            return
        waiting = (await session.execute(text(_UNDESCRIBED_COUNT))).scalar_one()
        if waiting - given_up > allowed:
            raise InformalizationBudgetError(waiting - given_up, allowed)

    return check


async def describe(
    engine: AsyncEngine,
    options: InformalizeOptions,
    allowed: int | None,
    generator: TextGenerator | None,
    record_sent: Callable[[int], None],
) -> Described:
    """Describe the declarations that have no description, within the limit.

    Args:
        engine: Engine of the working database.
        options: Informalization options.
        allowed: How many declarations may be sent, or None for any.
        generator: Model to send requests to in place of the configured one.
        record_sent: Called with the number about to be sent, before the
            first request, so that a run that dies has still been counted.

    Returns:
        What was sent and what was left out.

    Raises:
        InformalizationBudgetError: If more declarations need a description
            than ``allowed``; nothing was sent.
    """
    skipped = await exhausted(engine, options.max_attempts)
    waiting = await _waiting(engine)
    asked = {name: digest for name, digest in waiting.items() if name not in skipped}
    if allowed is not None and len(asked) > allowed:
        raise InformalizationBudgetError(len(asked), allowed)
    if not asked:
        return Described(given_up=len(skipped))
    record_sent(len(asked))
    failure = None
    try:
        await informalize_declarations(
            engine,
            provider=options.provider,
            model=options.resolved_model,
            reasoning_effort=options.reasoning_effort,
            group_size=options.group_size,
            max_concurrent=options.max_concurrent,
            generator=generator,
            exclude=skipped,
        )
    except RuntimeError as error:
        failure = str(error)
        logger.error("The descriptions are incomplete: %s", error)
    await _record_attempts(engine, asked)
    return Described(
        len(asked), len(await exhausted(engine, options.max_attempts)), failure
    )
