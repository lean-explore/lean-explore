"""Describe what lacks a description, within limits, and remember failures.

A scheduled run must not spend without bound, must not throw away a
description it cannot replace, and must not ask for the same one for ever.
Four things keep it from that:

- two limits on how many declarations may be sent to the model, one for a
  run and one for the runs of the last days together, both checked before
  the first request and before an update clears any description;
- a check that an update clears no description while the settings let none
  be made;
- a count of the runs in which the model was asked for a declaration's
  description and gave none; a declaration at the limit is left out of later
  runs until its source changes or a person asks again;
- an outcome that says how many declarations were asked for, how many the
  model has been given up on and why it failed, for the version's manifest.

What was sent and what failed is kept in the working database, beside the
descriptions it is about, so neither can be lost without the other.

A model that answers nothing does not stop the run: the declarations are up
to date either way, and whether a version with that many declarations
undescribed is made is decided afterwards (see ``run``).
"""

import contextlib
import hashlib
import logging
from collections.abc import Awaitable, Callable, Collection, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession

from lean_explore.extract.daily.settings import InformalizeOptions
from lean_explore.extract.informalize.pipeline import (
    generator_for_run,
    informalize_declarations,
)
from lean_explore.extract.informalize.structured import (
    Outcome,
    rewrite_long_descriptions,
)
from lean_explore.extract.update import UpdateSummary
from lean_explore.util.text_generation import ProviderConfigurationError, TextGenerator

logger = logging.getLogger(__name__)

_CREATE_ATTEMPTS = (
    "CREATE TABLE IF NOT EXISTS description_attempts ("
    "name TEXT PRIMARY KEY, source_hash TEXT NOT NULL, attempts INTEGER NOT NULL)"
)
_CREATE_REQUESTS = (
    "CREATE TABLE IF NOT EXISTS description_requests ("
    "id INTEGER PRIMARY KEY, day TEXT NOT NULL, sent INTEGER NOT NULL)"
)
_UNDESCRIBED = (
    "SELECT name, source_text FROM declarations WHERE informalization IS NULL"
)
_UPSERT = (
    "INSERT INTO description_attempts (name, source_hash, attempts) "
    "VALUES (:name, :source_hash, :attempts) ON CONFLICT (name) DO UPDATE "
    "SET source_hash = excluded.source_hash, attempts = excluded.attempts"
)

_CONTROL_PROMPT = (
    "Say in one short English sentence what this Lean 4 theorem states: "
    "theorem two : 1 + 1 = 2"
)
"""A question that any working model answers."""

_CONFIRMED_AT_ONCE = 20
"""Most declarations that one run asks for again to tell who is at fault."""

_MAX_REWRITES_AT_ONCE = 100
"""Descriptions rewritten at a time; each prompt is long, and hosts slow down."""

Database = AsyncConnection | AsyncSession
"""What a query is run on: a connection, or an update's open transaction."""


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


class DescriptionsDisabledError(RuntimeError):
    """An update would clear descriptions that the settings let nobody make."""


@dataclass(frozen=True)
class Described:
    """What one run's description step did.

    Attributes:
        sent: Declarations the model was asked to describe.
        given_up: Declarations left out because earlier runs asked too often.
        failure: Why the model stopped answering, if it did.
        rewritten: Long descriptions that a second pass put in the structured
            form. The others stay paragraphs.
        rewrite_failure: Why that pass did not get through, if it did not.
    """

    sent: int = 0
    given_up: int = 0
    failure: str | None = None
    rewritten: int = 0
    rewrite_failure: str | None = None


@dataclass
class _Requests:
    """The requests of one run, and which declarations they were about."""

    count: int = 0
    answered: int = 0
    asked: set[str] = field(default_factory=set)
    in_answered: set[str] = field(default_factory=set)

    def add(self, names: Sequence[str], answered: bool) -> None:
        """Record a request that was sent."""
        self.count += 1
        self.asked.update(names)
        if answered:
            self.answered += 1
            self.in_answered.update(names)

    def doubtful(self) -> set[str]:
        """Return the declarations that the provider may have failed on.

        A request without an answer says something about its declarations
        only while the model answers others. When most requests fail, it may
        be the provider that failed.
        """
        if self.answered * 2 >= self.count:
            return set()
        return self.asked - self.in_answered


async def prepare_records(engine: AsyncEngine) -> None:
    """Create the tables that this module keeps, if they do not exist."""
    async with engine.begin() as connection:
        await connection.execute(text(_CREATE_ATTEMPTS))
        await connection.execute(text(_CREATE_REQUESTS))


async def allowed_now(
    database: Database, options: InformalizeOptions, today: date
) -> int | None:
    """Return how many declarations this run may still send, or None for any."""
    limits = []
    if options.max_generated is not None:
        limits.append(options.max_generated)
    if options.max_generated_in_window is not None:
        first_day = today - timedelta(days=options.window_days - 1)
        used = await database.execute(
            text(
                "SELECT coalesce(sum(sent), 0) FROM description_requests "
                "WHERE day >= :first_day"
            ),
            {"first_day": first_day.isoformat()},
        )
        limits.append(max(options.max_generated_in_window - used.scalar_one(), 0))
    return min(limits) if limits else None


async def _waiting(database: Database) -> dict[str, str]:
    """Return a digest of the source of each declaration without a description."""
    rows = await database.execute(text(_UNDESCRIBED))
    return {
        name: hashlib.sha256((source or "").encode()).hexdigest()[:16]
        for name, source in rows
    }


async def _attempts(database: Database) -> dict[str, tuple[str, int]]:
    rows = await database.execute(
        text("SELECT name, source_hash, attempts FROM description_attempts")
    )
    return {name: (source_hash, attempts) for name, source_hash, attempts in rows}


async def exhausted(
    database: Database, waiting: dict[str, str], max_attempts: int
) -> set[str]:
    """Return the declarations whose description was asked for too often.

    A declaration whose source changed since is asked for again.

    Args:
        database: Where the attempts are recorded.
        waiting: Source digest of each declaration without a description.
        max_attempts: How many attempts are too many.
    """
    return {
        name
        for name, (source_hash, made) in (await _attempts(database)).items()
        if made >= max_attempts and waiting.get(name) == source_hash
    }


async def reset_attempts(engine: AsyncEngine) -> None:
    """Forget every failed attempt, so each declaration is asked for again."""
    async with engine.begin() as connection:
        await connection.execute(text("DELETE FROM description_attempts"))


async def _start_requests(engine: AsyncEngine, today: date, count: int) -> int:
    """Count declarations as sent before the first request.

    Returns:
        The number of the record, to correct once the run is over.
    """
    async with engine.begin() as connection:
        await connection.execute(
            text("INSERT INTO description_requests (day, sent) VALUES (:day, :sent)"),
            {"day": today.isoformat(), "sent": count},
        )
        number = await connection.execute(text("SELECT last_insert_rowid()"))
        return int(number.scalar_one())


async def _finish_requests(
    engine: AsyncEngine, number: int, sent: int, attempted: dict[str, str]
) -> None:
    """Correct the count of a run, and count an attempt for what it did not get."""
    async with engine.begin() as connection:
        await connection.execute(
            text("UPDATE description_requests SET sent = :sent WHERE id = :id"),
            {"sent": sent, "id": number},
        )
        waiting, attempts = await _waiting(connection), await _attempts(connection)
        rows = []
        for name in attempted.keys() & waiting.keys():
            recorded, made = attempts.get(name, ("", 0))
            made = made if recorded == attempted[name] else 0
            rows.append(
                {"name": name, "source_hash": attempted[name], "attempts": made + 1}
            )
        gone = [{"name": name} for name in attempts if name not in waiting]
        if rows:
            await connection.execute(text(_UPSERT), rows)
        if gone:
            await connection.execute(
                text("DELETE FROM description_attempts WHERE name = :name"), gone
            )


def limit_check(
    options: InformalizeOptions, today: date
) -> Callable[[AsyncSession, UpdateSummary], Awaitable[None]]:
    """Return a check of the limits to run inside the update's transaction.

    An update clears the descriptions whose inputs changed. Raising here,
    before it commits, keeps them when more would need describing than the
    run may send, or when none may be made at all, so the index does not lose
    descriptions it cannot replace.

    Args:
        options: Informalization options.
        today: The day the run counts for.
    """

    async def check(session: AsyncSession, summary: UpdateSummary) -> None:
        if not options.enabled:
            if summary.stale:
                raise DescriptionsDisabledError(
                    f"The update would clear {summary.stale} descriptions, and "
                    "informalize.enabled is false, so they would not be made "
                    "again; nothing was changed"
                )
            return
        allowed = await allowed_now(session, options, today)
        waiting = await _waiting(session)
        given_up = await exhausted(session, waiting, options.max_attempts)
        if allowed is not None and len(waiting) - len(given_up) > allowed:
            raise InformalizationBudgetError(len(waiting) - len(given_up), allowed)

    return check


async def _ask(
    engine: AsyncEngine,
    options: InformalizeOptions,
    generator: TextGenerator | None,
    skipped: Collection[str],
    requests: _Requests,
) -> str | None:
    """Ask the model for what is missing; return why it failed, if it did."""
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
            on_request=requests.add,
        )
    except RuntimeError as error:
        logger.error("The descriptions are incomplete: %s", error)
        return str(error)
    return None


@dataclass(frozen=True)
class _CheckedGenerator:
    """A model that must prove it works whenever it gives no answer."""

    model: TextGenerator

    async def generate(self, prompt: str) -> str | None:
        """Answer a prompt.

        Raises:
            ProviderConfigurationError: If there is no answer to this prompt
                nor to one that any working model answers. It ends the run.
        """
        answer = await self._ask(prompt)
        if not answer and not await self._ask(_CONTROL_PROMPT):
            raise ProviderConfigurationError("The provider does not answer")
        return answer

    async def _ask(self, prompt: str) -> str | None:
        try:
            return await self.model.generate(prompt)
        except ProviderConfigurationError:
            raise
        except Exception as error:  # Whatever it is, it is no answer.
            logger.warning("A request that was repeated alone failed: %s", error)
            return None


async def _confirm(
    engine: AsyncEngine,
    options: InformalizeOptions,
    generator: TextGenerator | None,
    doubtful: set[str],
    others: set[str],
) -> set[str]:
    """Ask again for declarations, to tell their fault from the provider's.

    They are asked for one at a time. After each that gets no answer the
    model is asked something that it can answer, and unless it does, nothing
    is held against that declaration and no other is asked for.

    Args:
        engine: Engine of the working database.
        options: Informalization options.
        generator: Model to use in place of the configured one.
        doubtful: The declarations that got no answer.
        others: Every other declaration without a description.

    Returns:
        Those that were asked for while the provider worked.
    """
    if not doubtful:
        return set()
    left_for_later = set(sorted(doubtful)[_CONFIRMED_AT_ONCE:])
    alone = replace(options, group_size=1, max_concurrent=1)
    requests = _Requests()
    try:
        async with generator_for_run(
            generator,
            options.provider,
            options.resolved_model,
            options.reasoning_effort,
        ) as model:
            checked = _CheckedGenerator(model)
            await _ask(engine, alone, checked, others | left_for_later, requests)
    except RuntimeError as error:
        logger.error("The provider cannot be asked again: %s", error)
    return requests.asked


async def _rewrite(
    engine: AsyncEngine,
    options: InformalizeOptions,
    generator: TextGenerator | None,
    names: set[str],
) -> tuple[int, str | None]:
    """Rewrite the long ones among new descriptions.

    Returns:
        How many were rewritten, and why not all were tried, if so. The
        descriptions are complete without this, so no failure ends the build.
    """
    if not options.rewrite_long or generator is None:
        return 0, None
    workers = min(options.max_concurrent, _MAX_REWRITES_AT_ONCE)
    try:
        done = await rewrite_long_descriptions(
            engine, generator, names=names, max_concurrent=workers
        )
    except Exception as error:
        logger.exception("The long descriptions were not rewritten")
        return 0, str(error)
    return done.outcomes[Outcome.REWRITTEN], done.failure


async def describe(
    engine: AsyncEngine,
    options: InformalizeOptions,
    today: date,
    generator: TextGenerator | None = None,
) -> Described:
    """Describe the declarations that have no description, within the limits.

    One model serves every request, so that they share a spending limit.

    Args:
        engine: Engine of the working database.
        options: Informalization options.
        today: The day the run counts for.
        generator: Model to send requests to in place of the configured one.

    Returns:
        What was sent and what was left out.

    Raises:
        InformalizationBudgetError: If more declarations need a description
            than may be sent; nothing was sent.
    """
    limit = options.max_attempts
    async with engine.connect() as connection:
        allowed = await allowed_now(connection, options, today)
        waiting = await _waiting(connection)
        skipped = await exhausted(connection, waiting, limit)
    wanted = {name: digest for name, digest in waiting.items() if name not in skipped}
    if allowed is not None and len(wanted) > allowed:
        raise InformalizationBudgetError(len(wanted), allowed)
    if not wanted:
        return Described(given_up=len(skipped))
    async with AsyncExitStack() as stack:
        # A provider that cannot be set up is reported when it is asked.
        with contextlib.suppress(RuntimeError):
            generator = await stack.enter_async_context(
                generator_for_run(
                    generator,
                    options.provider,
                    options.resolved_model,
                    options.reasoning_effort,
                )
            )
        return await _describe(engine, options, today, generator, wanted, skipped)


async def _describe(
    engine: AsyncEngine,
    options: InformalizeOptions,
    today: date,
    generator: TextGenerator | None,
    wanted: dict[str, str],
    skipped: set[str],
) -> Described:
    """Ask for the wanted descriptions, and record what came of it."""
    # Counted in full first, so that a run that dies has still been counted.
    number = await _start_requests(engine, today, len(wanted))
    requests = _Requests()
    failure = await _ask(engine, options, generator, skipped, requests)
    doubtful = requests.doubtful()
    others = skipped | wanted.keys() - doubtful
    confirmed = await _confirm(engine, options, generator, doubtful, others)
    counted = requests.asked - doubtful | confirmed
    attempted = {name: wanted[name] for name in counted}
    await _finish_requests(engine, number, len(requests.asked), attempted)
    async with engine.connect() as connection:
        waiting = await _waiting(connection)
        given_up = await exhausted(connection, waiting, options.max_attempts)
    rewritten = await _rewrite(engine, options, generator, requests.asked)
    return Described(len(requests.asked), len(given_up), failure, *rewritten)
