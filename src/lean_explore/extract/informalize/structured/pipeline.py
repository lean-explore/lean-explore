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

from sqlalchemy import text, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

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
_MAX_UNANSWERED_IN_A_ROW = 20
"""After so many descriptions without an answer the provider is tested."""

_TEST_PROMPT = "Answer with the word yes."

_CREATE = (
    "CREATE TABLE IF NOT EXISTS description_rewrites ("
    "name TEXT PRIMARY KEY, digest TEXT NOT NULL, outcome TEXT NOT NULL)"
)
_LONG = (
    "SELECT name, informalization, digest FROM declarations "
    "LEFT JOIN description_rewrites USING (name) "
    "WHERE length(informalization) > :length ORDER BY id"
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
    engine: AsyncEngine,
    names: Collection[str] | None = None,
    limit: int | None = None,
) -> list[str]:
    """Return declarations whose description is long and not yet settled.

    Args:
        engine: Engine of the working database.
        names: The declarations to choose from; None chooses from all.
        limit: Most declarations to return; None sets no limit.
    """
    async with engine.begin() as connection:
        await connection.execute(text(_CREATE))
    chosen: list[str] = []
    async with engine.connect() as connection:
        # Read piece by piece: all descriptions together are over a gigabyte.
        rows = await connection.stream(text(_LONG), {"length": 2 * LONG_WORDS})
        async for name, description, digest in rows:
            if limit is not None and len(chosen) >= limit:
                break
            if names is not None and name not in names or is_structured(description):
                continue
            if word_count(without_title(description)) <= LONG_WORDS:
                continue
            if digest != _digest(description):
                chosen.append(name)
    return chosen


@dataclass
class _Run:
    """What the workers of a run share."""

    engine: AsyncEngine
    library: Library
    models: Models
    waiting: Iterator[str]
    outcomes: Counter[Outcome]
    database: asyncio.Lock
    """Held while the database is used: SQLite allows one writer at a time."""

    unanswered: int = 0
    """How many descriptions in a row got no answer."""

    failure: str | None = None

    async def _material(self, name: str) -> Material | None:
        async with self.database, self.engine.connect() as connection:
            return await connection.run_sync(
                lambda sync: gather_material(self.library, sync, name)
            )

    async def _store(
        self, material: Material, outcome: Outcome, description: str | None
    ) -> bool:
        """Record an outcome, with the new description if there is one.

        Returns:
            Whether the declaration still had the description that was
            rewritten; if not, nothing is stored.
        """
        before = material.description
        after = description or before
        row = {"name": material.name, "digest": _digest(after), "outcome": outcome}
        async with self.database, self.engine.begin() as connection:
            stored = await connection.execute(
                update(Declaration)
                .where(Declaration.name == material.name)
                .where(Declaration.informalization == before)
                .where(Declaration.source_text == material.source)
                .values(informalization=after)
            )
            if not stored.rowcount:
                return False
            await connection.execute(text(_RECORD), row)
        return True

    async def _rewrite(self, name: str) -> Outcome:
        material = await self._material(name)
        if material is None:
            return Outcome.UNSETTLED
        outcome, entry = await rewrite(self.models, material)
        if outcome is Outcome.UNANSWERED:
            return outcome
        description = entry.as_markdown() if entry else None
        if not await self._store(material, outcome, description):
            logger.warning("%s changed while it was described; left as it is", name)
            return Outcome.UNSETTLED
        return outcome

    async def _count(self, outcome: Outcome) -> None:
        self.outcomes[outcome] += 1
        if self.outcomes.total() % _ENTRIES_PER_REPORT == 0:
            logger.info("Rewriting: %s", _summary(self.outcomes))
        if outcome is not Outcome.UNANSWERED:
            self.unanswered = 0
            return
        self.unanswered += 1
        if self.unanswered < _MAX_UNANSWERED_IN_A_ROW:
            return
        # Failures are quick, so many can end before the first good answer.
        self.unanswered = 0
        answered = self._answered()
        if not await self._is_answering() and self._answered() == answered:
            self.failure = "The provider does not answer"

    def _answered(self) -> int:
        return self.outcomes.total() - self.outcomes[Outcome.UNANSWERED]

    async def _is_answering(self) -> bool:
        try:
            return bool(await self.models.comparer.generate(_TEST_PROMPT))
        except ProviderConfigurationError:
            raise
        except Exception as error:  # Whatever it is, it is no answer.
            logger.warning("The provider failed a test: %s", error)
            return False

    async def work(self) -> None:
        """Rewrite descriptions until none is left or something ends the run."""
        while not self.failure and (name := next(self.waiting, None)):
            try:
                await self._count(await self._rewrite(name))
            except ProviderConfigurationError as error:
                self.failure = str(error)
            except SQLAlchemyError as error:
                # Going on would pay for texts that cannot be stored.
                logger.exception("The database failed at %s", name)
                self.failure = f"The database failed: {error}"
            except Exception:
                logger.exception("The description of %s was not rewritten", name)
                self.outcomes[Outcome.UNSETTLED] += 1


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
    chosen = await long_descriptions(engine, names, limit)
    logger.info("Rewriting %d long descriptions", len(chosen))
    if not chosen:
        return Rewritten(Counter())
    async with engine.connect() as connection:
        library = await connection.run_sync(Library.load)
    run = _Run(engine, library, models, iter(chosen), Counter(), asyncio.Lock())
    workers = range(min(max_concurrent, len(chosen)))
    await asyncio.gather(*(run.work() for _ in workers))
    logger.info("Rewriting ended: %s", _summary(run.outcomes))
    if run.failure:
        logger.warning("Rewriting stopped early: %s", run.failure)
    left = len(chosen) - run.outcomes.total()
    return Rewritten(run.outcomes, left, run.failure)
