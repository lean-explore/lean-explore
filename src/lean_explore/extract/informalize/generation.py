"""Generate informalizations with a language model, one request per group.

Each request asks for the declarations of one group (see ``grouping``) and
quotes the definitions of the terms they use (see ``terms``). A declaration
that a grouped answer leaves out is asked for again on its own, so a request
that goes wrong costs one group, and the run ends with every declaration
either described or reported.

A fixed number of workers take groups in order, so no more requests are
prepared than can be sent, and a failure in one worker stops the others.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

from rich.progress import Progress, TaskID
from sqlalchemy import update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.grouping import parse_group_answer
from lean_explore.extract.informalize.prompt import PromptDeclaration, render_prompt
from lean_explore.extract.informalize.terms import Term
from lean_explore.extract.progress import create_progress
from lean_explore.models import Declaration, InformalizationInput
from lean_explore.util.text_generation import (
    ProviderConfigurationError,
    TextGenerator,
)

logger = logging.getLogger(__name__)

CacheKey = tuple[str, str, tuple[str, ...]]
"""Declaration name, input fingerprint and the declarations it refers to."""

InformalizationCache = dict[CacheKey, str]
"""Map of a declaration's cache key to an earlier description of it."""

MAX_INITIAL_FAILURES = 3
"""Requests that may fail before any succeeds; one more ends the run."""


class ProviderUnavailableError(RuntimeError):
    """The model answered none of the first requests of a run."""


@dataclass(frozen=True)
class Target:
    """A declaration to describe, with what the model is shown for it."""

    id: int
    name: str
    module: str
    statement: str
    """The statement with its section scope when extraction recorded one,
    and otherwise the declaration's source up to its proof."""

    note: str | None = None
    """How the declaration differs from the statement shown, if it does."""

    terms: tuple[Term, ...] = ()
    """Definitions of the terms the statement uses."""

    fingerprint: str = ""
    """Digest of what the model is shown; see ``prompt.input_fingerprint``."""

    references: tuple[str, ...] = ()
    """The declarations the statement refers to, in order of first use.

    The same text can refer to other declarations than it did, as when a
    notation changes meaning, and then says something else. An earlier
    description is reused only if it was made for the same references in
    the same order: two notations that swap meanings refer to the same
    declarations the other way round.
    """

    package: str | None = None
    """Registry name of the package the declaration is stored for, if any."""

    @property
    def term_names(self) -> tuple[str, ...]:
        """Names of the quoted definitions, in the order shown."""
        return tuple(term.name for term in self.terms)

    @property
    def cache_key(self) -> CacheKey:
        """Key of this declaration in an ``InformalizationCache``."""
        return (self.name, self.fingerprint, self.references)

    @property
    def shown(self) -> PromptDeclaration:
        """The declaration as a prompt presents it."""
        names = tuple(term.name for term in self.terms)
        return PromptDeclaration(self.name, self.statement, self.note, names)


@dataclass
class InformalizationResult:
    """Result of processing a single declaration."""

    declaration_id: int
    declaration_name: str
    informalization: str | None
    fingerprint: str = ""
    terms: tuple[str, ...] = ()
    """Names of the definitions quoted for the declaration, in the order shown."""


@dataclass
class RunProgress:
    """Total and per-commit-batch progress bars."""

    progress: Progress
    total_task: TaskID
    batch_task: TaskID

    def advance(self, count: int = 1) -> None:
        """Record processed declarations."""
        self.progress.update(self.total_task, advance=count)
        self.progress.update(self.batch_task, advance=count)

    def reset_batch(self) -> None:
        """Restart the batch bar after a commit."""
        self.progress.reset(self.batch_task)


async def store_informalizations(
    session: AsyncSession, results: Sequence[InformalizationResult]
) -> None:
    """Write descriptions with the fingerprints of their inputs and commit.

    Args:
        session: Async database session.
        results: Results that have an informalization.
    """
    await session.execute(
        update(Declaration),
        [
            {"id": result.declaration_id, "informalization": result.informalization}
            for result in results
        ],
    )
    fingerprints = insert(InformalizationInput)
    await session.execute(
        fingerprints.on_conflict_do_update(
            index_elements=["name"],
            set_={
                "fingerprint": fingerprints.excluded.fingerprint,
                "terms": fingerprints.excluded.terms,
            },
        ),
        [
            {
                "name": result.declaration_name,
                "fingerprint": result.fingerprint,
                "terms": json.dumps(list(result.terms)),
            }
            for result in results
        ],
    )
    await session.commit()


@dataclass
class InformalizationRun:
    """Shared state for generating informalizations."""

    session: AsyncSession
    generator: TextGenerator
    max_concurrent: int
    commit_batch_size: int
    on_request: Callable[[Sequence[str], bool], None] | None = None
    """Called after each request with the names asked for and whether the
    model answered at all; not for a request the provider rejected for good."""
    answered: int = 0
    unanswered: int = 0
    processed: int = 0
    _pending: list[InformalizationResult] = field(default_factory=list)
    _in_flight: int = 0
    _write_failed: bool = False
    _semaphore: asyncio.Semaphore = field(init=False)
    _store_lock: asyncio.Lock = field(init=False)
    _open: asyncio.Event = field(init=False)

    def __post_init__(self) -> None:
        """Create the limits that depend on the settings."""
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._store_lock = asyncio.Lock()
        self._open = asyncio.Event()
        self._open.set()

    def _count(self, answered: bool) -> None:
        """Track group outcomes, and stop a run whose provider never answers.

        Once more groups than ``MAX_INITIAL_FAILURES`` have failed with none
        answered, no new group starts. The groups already in flight are left
        to finish: if one of them is answered the run goes on, and if none is
        the run ends.
        """
        if answered:
            self.answered += 1
            self._open.set()
            return
        self.unanswered += 1
        if self.answered or self.unanswered <= MAX_INITIAL_FAILURES:
            return
        self._open.clear()
        if not self._in_flight:
            raise ProviderUnavailableError(
                f"The first {self.unanswered} requests got no usable answer; "
                "check the provider, the model name and the credentials"
            )

    async def describe(self, group: Sequence[Target]) -> dict[str, str]:
        """Send one request and read the descriptions it returns.

        Args:
            group: The declarations to ask for, at least one.

        Returns:
            The description of each declaration the answer covers, by name.
            A request that fails is logged and returns nothing.

        Raises:
            ProviderConfigurationError: If the provider rejects the request
                for a reason that no retry can fix, such as a bad credential.
        """
        answer = None
        async with self._semaphore:
            shared = {term.name: term for target in group for term in target.terms}
            prompt = render_prompt(
                [target.shown for target in group], list(shared.values())
            )
            try:
                answer = await self.generator.generate(prompt)
            except ProviderConfigurationError:
                raise
            except Exception as error:  # One bad request must not end the run.
                logger.warning("Request for %s failed: %s", group[0].name, error)
        if self.on_request is not None:
            self.on_request([target.name for target in group], bool(answer))
        if len(group) > 1:
            return parse_group_answer(answer, [target.name for target in group])
        return {group[0].name: answer.strip()} if answer and answer.strip() else {}

    async def _retry_alone(self, missing: Sequence[Target]) -> dict[str, str]:
        """Ask for each declaration on its own.

        If one request fails for good, the others are cancelled and awaited
        before the failure is passed on, so none outlives the run.
        """
        tasks = [asyncio.create_task(self.describe([target])) for target in missing]
        try:
            answers = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return {name: text for answer in answers for name, text in answer.items()}

    async def informalize(self, group: Sequence[Target]) -> list[InformalizationResult]:
        """Describe a group, asking again alone for what the answer left out.

        Args:
            group: The declarations of one request.

        Returns:
            One result per declaration, with no informalization for a
            declaration that could not be described.

        Raises:
            ProviderConfigurationError: If the provider rejects the request
                for a reason that no retry can fix.
            ProviderUnavailableError: If the run's first groups all failed.
        """
        await self._open.wait()
        self._in_flight += 1
        try:
            described = await self.describe(group)
            missing = [target for target in group if target.name not in described]
            if missing and len(group) > 1:
                logger.info(
                    "%d of %d declarations missing from a grouped answer; retrying",
                    len(missing),
                    len(group),
                )
                try:
                    described.update(await self._retry_alone(missing))
                except ProviderConfigurationError:
                    # The run is ending; what the group did get is kept.
                    self._pending.extend(
                        result
                        for result in self._results(group, described)
                        if result.informalization
                    )
                    raise
        finally:
            self._in_flight -= 1
        self._count(bool(described))
        for target in group:
            if target.name not in described:
                logger.warning("No description for declaration %s", target.name)
        return self._results(group, described)

    @staticmethod
    def _results(
        group: Sequence[Target], described: dict[str, str]
    ) -> list[InformalizationResult]:
        """Pair each declaration of a group with its description, if any."""
        return [
            InformalizationResult(
                target.id,
                target.name,
                described.get(target.name),
                target.fingerprint,
                target.term_names,
            )
            for target in group
        ]

    async def record(
        self, results: Sequence[InformalizationResult], progress: RunProgress
    ) -> None:
        """Queue a group's results and commit when a batch is full."""
        async with self._store_lock:
            if self._write_failed:
                # Another worker's write failed; the run is ending.
                return
            self._pending.extend(r for r in results if r.informalization)
            progress.advance(len(results))
            if len(self._pending) >= self.commit_batch_size:
                await self.flush(progress)

    async def _fail_write(self) -> None:
        """Undo a failed write and stop every later one."""
        self._write_failed = True
        await self.session.rollback()

    async def flush(self, progress: RunProgress) -> None:
        """Commit the queued results.

        A failed write is rolled back and raised; the batch is not written
        again. A write that is under way when the run is cancelled, as when
        another worker's provider fails, is left to finish.
        """
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        write = asyncio.ensure_future(store_informalizations(self.session, batch))
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            # Cancelled from outside: the write itself goes on to its end,
            # and the run does not return before it has, however often the
            # run is cancelled meanwhile.
            while not write.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait([write])
            if write.exception() is None:
                self.processed += len(batch)
            else:
                await self._fail_write()
            raise
        except BaseException:
            await self._fail_write()
            raise
        logger.info("Committed batch of %d updates", len(batch))
        self.processed += len(batch)
        progress.reset_batch()


async def _work(
    run: InformalizationRun, groups: Iterator[Sequence[Target]], progress: RunProgress
) -> None:
    """Take groups in order until none is left."""
    for group in groups:
        await run.record(await run.informalize(group), progress)


async def _keep_finished(run: InformalizationRun, progress: RunProgress) -> None:
    """Write the descriptions already made when a run ends on a failure.

    Nothing is written after a failed write, and a failure here does not
    replace the one that ended the run.
    """
    if run._write_failed:
        return
    try:
        async with run._store_lock:
            await run.flush(progress)
    except Exception:
        logger.exception("Could not save the descriptions made before the failure")


async def _process_groups(
    run: InformalizationRun, groups: Sequence[Sequence[Target]], progress: RunProgress
) -> None:
    """Run the workers; if one fails, stop the rest before raising."""
    remaining = iter(groups)
    workers = [
        asyncio.create_task(_work(run, remaining, progress))
        for _ in range(min(run.max_concurrent, len(groups)))
    ]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await _keep_finished(run, progress)
        raise
    async with run._store_lock:
        await run.flush(progress)


async def process_groups(
    run: InformalizationRun, groups: Sequence[Sequence[Target]]
) -> int:
    """Describe every group with progress tracking.

    Args:
        run: Shared informalization state.
        groups: The requests to send, from ``plan_groups``.

    Returns:
        Number of declarations informalized.

    Raises:
        ProviderConfigurationError: If the provider rejects the requests for
            a reason that no retry can fix.
        ProviderUnavailableError: If the run's first requests all failed.
        RuntimeError: If there were declarations to describe and the model
            described none of them.
    """
    total = sum(len(group) for group in groups)
    with create_progress() as progress:
        run_progress = RunProgress(
            progress=progress,
            total_task=progress.add_task(f"[cyan]Total ({total:,})", total=total),
            batch_task=progress.add_task(
                f"[green]Batch ({run.commit_batch_size:,})",
                total=run.commit_batch_size,
            ),
        )
        await _process_groups(run, groups, run_progress)
    if total and not run.processed:
        raise RuntimeError(
            "The model described none of the declarations; check the provider, "
            "the model name and the credentials"
        )
    return run.processed
