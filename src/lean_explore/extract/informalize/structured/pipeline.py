"""Rewrite the long descriptions of a database.

What became of each description is recorded with a digest of the text it was
about, so that one that stays a paragraph is not asked for again until it
changes, and a run that stops goes on where it was.
"""

import asyncio
import hashlib
import logging
from collections import Counter
from collections.abc import Collection, Iterator
from copy import copy
from dataclasses import dataclass

from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract.informalize.structured.entry import (
    is_structured,
    without_title,
    word_count,
)
from lean_explore.extract.informalize.structured.library import Library
from lean_explore.extract.informalize.structured.material import (
    Material,
    gather_material,
)
from lean_explore.extract.informalize.structured.rewriting import (
    Models,
    Outcome,
    rewrite,
)
from lean_explore.models import Declaration
from lean_explore.util.text_generation import (
    OpenRouterGenerator,
    ProviderConfigurationError,
    TextGenerator,
)

logger = logging.getLogger(__name__)

LONG_WORDS = 80
"""A description with more words than this, a formula counting as one, is long."""

_WRITING_EFFORT, _COMPARING_EFFORT = "medium", "low"
_ENTRIES_PER_REPORT = 500

_CREATE = (
    "CREATE TABLE IF NOT EXISTS description_rewrites ("
    "name TEXT PRIMARY KEY, digest TEXT NOT NULL, outcome TEXT NOT NULL)"
)
_RECORD = (
    "INSERT INTO description_rewrites (name, digest, outcome) "
    "VALUES (:name, :digest, :outcome) ON CONFLICT (name) DO UPDATE "
    "SET digest = excluded.digest, outcome = excluded.outcome"
)


@dataclass(frozen=True)
class Rewritten:
    """What a run did.

    Attributes:
        outcomes: How many descriptions ended in which way.
        left: Long descriptions that the run did not get to.
        failure: Why it stopped early, if it did.
    """

    outcomes: Counter[Outcome]
    left: int = 0
    failure: str | None = None


def _with_effort(generator: TextGenerator, effort: str) -> TextGenerator:
    """Have a model think more or less, if its provider allows it.

    The copy shares the client and the spending limit of the original. It has
    the model's usual temperature, at which these prompts were tested.
    """
    if not isinstance(generator, OpenRouterGenerator):
        return generator
    other = copy(generator)
    other.reasoning_effort, other.temperature = effort, 1.0
    return other


def _digest(description: str) -> str:
    return hashlib.sha256(description.encode()).hexdigest()[:16]


async def long_descriptions(
    session: AsyncSession, names: Collection[str] | None = None
) -> list[str]:
    """Return the declarations whose description is long and not yet settled.

    Args:
        session: Session of the database.
        names: The declarations to choose from; None chooses from all.
    """
    await session.execute(text(_CREATE))
    settled = dict(
        (await session.execute(text("SELECT name, digest FROM description_rewrites")))
        .tuples()
        .all()
    )
    rows = await session.execute(
        select(Declaration.name, Declaration.informalization)
        .where(func.length(Declaration.informalization) > 2 * LONG_WORDS)
        .order_by(Declaration.id)
    )
    chosen = []
    for name, description in rows.tuples():
        if names is not None and name not in names or description is None:
            continue
        if word_count(without_title(description)) <= LONG_WORDS:
            continue
        if not is_structured(description) and settled.get(name) != _digest(description):
            chosen.append(name)
    await session.commit()
    return chosen


@dataclass
class _Run:
    """What the workers of a run share."""

    session: AsyncSession
    library: Library
    models: Models
    waiting: Iterator[str]
    outcomes: Counter[Outcome]
    database: asyncio.Lock
    """Held while the session is used, which allows one use at a time."""

    failure: str | None = None

    async def _material(self, name: str) -> Material | None:
        async with self.database:
            connection = await self.session.connection()
            return await connection.run_sync(
                lambda sync: gather_material(self.library, sync, name)
            )

    async def _store(
        self, material: Material, outcome: Outcome, description: str | None
    ) -> None:
        """Record an outcome, with the new description if there is one."""
        stored = description or material.description
        async with self.database:
            if description:
                await self.session.execute(
                    update(Declaration)
                    .where(Declaration.name == material.name)
                    .values(informalization=description)
                )
            row = {"name": material.name, "digest": _digest(stored), "outcome": outcome}
            await self.session.execute(text(_RECORD), row)
            await self.session.commit()

    async def _rewrite(self, name: str) -> Outcome:
        material = await self._material(name)
        if material is None:
            return Outcome.UNANSWERED
        outcome, entry = await rewrite(self.models, material)
        if outcome is not Outcome.UNANSWERED:
            description = entry.as_markdown() if entry else None
            await self._store(material, outcome, description)
        return outcome

    async def work(self) -> None:
        """Rewrite descriptions until none is left or the provider ends the run."""
        for name in self.waiting:
            if self.failure:
                return
            try:
                outcome = await self._rewrite(name)
            except ProviderConfigurationError as error:
                self.failure = str(error)
                return
            except Exception:
                logger.exception("The description of %s was not rewritten", name)
                outcome = Outcome.UNANSWERED
            self.outcomes[outcome] += 1
            if self.outcomes.total() % _ENTRIES_PER_REPORT == 0:
                logger.info("Rewriting: %s", _summary(self.outcomes))


def _summary(outcomes: Counter[Outcome]) -> str:
    return ", ".join(f"{outcomes[each]} {each.value}" for each in Outcome)


async def rewrite_long_descriptions(
    engine: AsyncEngine,
    generator: TextGenerator,
    *,
    names: Collection[str] | None = None,
    limit: int | None = None,
    max_concurrent: int = 10,
) -> Rewritten:
    """Rewrite long descriptions into a statement, notation and hypotheses.

    A description that is not rewritten stays as it is. Its fingerprint is
    not touched either way, as it is still a description of the same inputs.

    Args:
        engine: Engine of the working database.
        generator: The model to ask.
        names: The declarations to choose from; None chooses from all.
        limit: Most descriptions to rewrite; None sets no limit.
        max_concurrent: Descriptions worked on at a time.

    Returns:
        What became of them.
    """
    models = Models(
        _with_effort(generator, _WRITING_EFFORT),
        _with_effort(generator, _COMPARING_EFFORT),
    )
    async with AsyncSession(engine, expire_on_commit=False) as session:
        chosen = (await long_descriptions(session, names))[:limit]
        logger.info("Rewriting %d long descriptions", len(chosen))
        if not chosen:
            return Rewritten(Counter())
        library = await (await session.connection()).run_sync(Library.load)
        run = _Run(session, library, models, iter(chosen), Counter(), asyncio.Lock())
        workers = range(min(max_concurrent, len(chosen)))
        await asyncio.gather(*(run.work() for _ in workers))
    logger.info("Rewriting ended: %s", _summary(run.outcomes))
    if run.failure:
        logger.warning("Rewriting stopped early: %s", run.failure)
    left = len(chosen) - run.outcomes.total()
    return Rewritten(run.outcomes, left, run.failure)
