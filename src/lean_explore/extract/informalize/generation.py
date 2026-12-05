"""Generate informalizations with a language model, one request per group.

Each request asks for the declarations of one group (see ``grouping``) and
quotes the definitions of the terms they use (see ``terms``). A declaration
that a grouped answer leaves out is asked for again on its own, so a request
that goes wrong costs one group, and the run ends with every declaration
either described or reported.
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from rich.progress import Progress, TaskID
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from lean_explore.extract.informalize.grouping import parse_group_answer
from lean_explore.extract.informalize.prompt import PromptDeclaration, render_prompt
from lean_explore.extract.informalize.terms import TermIndex
from lean_explore.extract.progress import create_progress
from lean_explore.models import Declaration
from lean_explore.util.text_generation import TextGenerator

logger = logging.getLogger(__name__)

InformalizationCache = dict[tuple[str, str], str]
"""Map of (declaration name, statement key) to an earlier description.

The statement key is what the model was shown; see ``Target.statement_key``.
"""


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

    @property
    def statement_key(self) -> str:
        """Everything a description depends on, for matching earlier ones."""
        return f"{self.note}\n\n{self.statement}" if self.note else self.statement

    @property
    def cache_key(self) -> tuple[str, str]:
        """Key of this declaration in an ``InformalizationCache``."""
        return (self.name, self.statement_key)


@dataclass
class InformalizationResult:
    """Result of processing a single declaration."""

    declaration_id: int
    declaration_name: str
    informalization: str | None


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


@dataclass
class InformalizationRun:
    """Shared state for generating informalizations."""

    session: AsyncSession
    generator: TextGenerator
    terms: TermIndex
    semaphore: asyncio.Semaphore
    commit_batch_size: int

    async def describe(self, group: Sequence[Target]) -> dict[str, str]:
        """Send one request and read the descriptions it returns.

        Args:
            group: The declarations to ask for, at least one.

        Returns:
            The description of each declaration the answer covers, by name.
            A request that fails is logged and returns nothing.
        """
        prompt = render_prompt(
            [PromptDeclaration(t.name, t.statement, t.note) for t in group],
            self.terms.terms_for(target.dependencies for target in group),
        )
        try:
            async with self.semaphore:
                answer = await self.generator.generate(prompt)
        except Exception as error:  # One bad request must not end the run.
            logger.warning("Request for %s failed: %s", group[0].name, error)
            return {}
        if len(group) > 1:
            return parse_group_answer(answer, [target.name for target in group])
        return {group[0].name: answer.strip()} if answer and answer.strip() else {}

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
            InformalizationResult(target.id, target.name, described.get(target.name))
            for target in group
        ]

    async def commit(self, pending_updates: list[dict]) -> None:
        """Write a batch of informalization updates and commit."""
        await self.session.execute(update(Declaration), pending_updates)
        await self.session.commit()
        logger.info("Committed batch of %d updates", len(pending_updates))


async def _process_groups(
    run: InformalizationRun, groups: Sequence[Sequence[Target]], progress: RunProgress
) -> int:
    """Run every group concurrently and commit the results in batches."""
    processed = 0
    pending_updates: list[dict] = []
    tasks = [asyncio.create_task(run.informalize(group)) for group in groups]
    for completed in asyncio.as_completed(tasks):
        results = await completed
        for result in results:
            if result.informalization:
                pending_updates.append(
                    {
                        "id": result.declaration_id,
                        "informalization": result.informalization,
                    }
                )
                processed += 1
        progress.advance(len(results))
        if len(pending_updates) >= run.commit_batch_size:
            await run.commit(pending_updates)
            pending_updates.clear()
            progress.reset_batch()
    if pending_updates:
        await run.commit(pending_updates)
        progress.reset_batch()
    return processed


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
        RuntimeError: If there were declarations to describe and the model
            described none of them, which means the provider is not working.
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
        processed = await _process_groups(run, groups, run_progress)
    if total and not processed:
        raise RuntimeError(
            "The model described none of the declarations; check the provider, "
            "the model name and the credentials"
        )
    return processed
