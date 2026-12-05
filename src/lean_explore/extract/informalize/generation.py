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
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from rich.progress import Progress, TaskID
from sqlalchemy import update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.grouping import parse_group_answer
from lean_explore.extract.informalize.prompt import PromptDeclaration, render_prompt
from lean_explore.extract.informalize.terms import TermIndex
from lean_explore.extract.progress import create_progress
from lean_explore.models import Declaration, InformalizationInput
from lean_explore.util.text_generation import (
    ProviderConfigurationError,
    TextGenerator,
)

logger = logging.getLogger(__name__)

InformalizationCache = dict[tuple[str, str], str]
"""Map of (declaration name, input fingerprint) to an earlier description."""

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

    dependencies: tuple[str, ...] = ()
    """Names the statement refers to."""

    fingerprint: str = ""
    """Digest of what the model is shown; see ``prompt.input_fingerprint``."""

    @property
    def cache_key(self) -> tuple[str, str]:
        """Key of this declaration in an ``InformalizationCache``."""
        return (self.name, self.fingerprint)

    @property
    def shown(self) -> PromptDeclaration:
        """The declaration as a prompt presents it."""
        return PromptDeclaration(self.name, self.statement, self.note)


@dataclass
class InformalizationResult:
    """Result of processing a single declaration."""

    declaration_id: int
    declaration_name: str
    informalization: str | None
    fingerprint: str = ""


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
            set_={"fingerprint": fingerprints.excluded.fingerprint},
        ),
        [
            {"name": result.declaration_name, "fingerprint": result.fingerprint}
            for result in results
        ],
    )
    await session.commit()


@dataclass
class InformalizationRun:
    """Shared state for generating informalizations."""

    session: AsyncSession
    generator: TextGenerator
    terms: TermIndex
    max_concurrent: int
    commit_batch_size: int
    answered: int = 0
    unanswered: int = 0
    processed: int = 0
    _pending: list[InformalizationResult] = field(default_factory=list)
    _semaphore: asyncio.Semaphore = field(init=False)
    _store_lock: asyncio.Lock = field(init=False)

    def __post_init__(self) -> None:
        """Create the limits that depend on the settings."""
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._store_lock = asyncio.Lock()

    def _count(self, answered: bool) -> None:
        """Track answers, and stop a run whose provider never answers."""
        if answered:
            self.answered += 1
            return
        self.unanswered += 1
        if not self.answered and self.unanswered > MAX_INITIAL_FAILURES:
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
            ProviderUnavailableError: If the run's first requests all failed.
        """
        answer = None
        async with self._semaphore:
            prompt = render_prompt(
                [target.shown for target in group],
                self.terms.terms_for(target.dependencies for target in group),
            )
            try:
                answer = await self.generator.generate(prompt)
            except ProviderConfigurationError:
                raise
            except Exception as error:  # One bad request must not end the run.
                logger.warning("Request for %s failed: %s", group[0].name, error)
        if len(group) > 1:
            described = parse_group_answer(answer, [target.name for target in group])
        else:
            described = (
                {group[0].name: answer.strip()} if answer and answer.strip() else {}
            )
        self._count(bool(described))
        return described

    async def informalize(self, group: Sequence[Target]) -> list[InformalizationResult]:
        """Describe a group, asking again alone for what the answer left out.

        Args:
            group: The declarations of one request.

        Returns:
            One result per declaration, with no informalization for a
            declaration that could not be described.
        """
        described = await self.describe(group)
        missing = [target for target in group if target.name not in described]
        if missing and len(group) > 1:
            logger.info(
                "%d of %d declarations missing from a grouped answer; retrying",
                len(missing),
                len(group),
            )
            for retried in await asyncio.gather(*(self.describe([t]) for t in missing)):
                described.update(retried)
        for target in group:
            if target.name not in described:
                logger.warning("No description for declaration %s", target.name)
        return [
            InformalizationResult(
                target.id, target.name, described.get(target.name), target.fingerprint
            )
            for target in group
        ]

    async def record(
        self, results: Sequence[InformalizationResult], progress: RunProgress
    ) -> None:
        """Queue a group's results and commit when a batch is full."""
        async with self._store_lock:
            self._pending.extend(r for r in results if r.informalization)
            progress.advance(len(results))
            if len(self._pending) >= self.commit_batch_size:
                await self.flush(progress)

    async def flush(self, progress: RunProgress) -> None:
        """Commit the queued results."""
        if not self._pending:
            return
        await store_informalizations(self.session, self._pending)
        logger.info("Committed batch of %d updates", len(self._pending))
        self.processed += len(self._pending)
        self._pending.clear()
        progress.reset_batch()


async def _work(
    run: InformalizationRun, groups: Iterator[Sequence[Target]], progress: RunProgress
) -> None:
    """Take groups in order until none is left."""
    for group in groups:
        await run.record(await run.informalize(group), progress)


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
        raise
    finally:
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
