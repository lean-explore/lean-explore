"""Run the sources stage: parse the candidates in parallel.

Every result is saved as soon as it is ready. A failure is recorded against the
one repository it concerns, and the stage stops early only when failures follow
one another without a success.
"""

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import TypeAdapter

from lean_explore.extract.discovery.candidates import ProbedRepository, package_name
from lean_explore.extract.discovery.records import SourceSummary
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources.declarations import current_summary
from lean_explore.extract.discovery.sources.git_runner import GitRunner
from lean_explore.extract.discovery.sources.repository import (
    SourceFailure,
    inspect_repository,
)
from lean_explore.extract.discovery.storage import (
    SYSTEMIC_FAILURE_STREAK,
    DiscoveryStore,
    FailureLog,
    Stage,
    StageOutcome,
)
from lean_explore.extract.discovery.workers import finished_work

logger = logging.getLogger(__name__)


SOURCES = Stage("sources", TypeAdapter(SourceSummary))
"""Cached source summaries, computed from the commit of the probe."""


def _inspect_candidate(
    candidate: ProbedRepository,
    log: FailureLog,
    inspect: Callable[[ProbedRepository], SourceSummary],
) -> SourceSummary | SourceFailure | None:
    """Parse one candidate; return its summary, its failure or None if stopped."""
    if log.aborted:
        return None
    try:
        return inspect(candidate)
    except SourceFailure as failure:
        return failure
    except Exception as error:  # noqa: BLE001 - one repository must not end the stage
        logger.warning("Parsing %s raised %r", candidate.repository.key, error)
        return SourceFailure("inspect-error", repr(error))


def _unparsed_candidates(
    store: DiscoveryStore,
    log: FailureLog,
    candidates: list[ProbedRepository],
    settings: DiscoverySettings,
) -> list[ProbedRepository]:
    """Select the candidates whose current commit is due to be parsed.

    A candidate is due when the cache holds no current summary of its commit
    and the failure log allows an attempt.
    """
    cached = store.results(SOURCES)
    return [
        candidate
        for candidate in candidates
        if current_summary(
            cached.get(candidate.repository.key), candidate.commit, settings
        )
        is None
        and log.may_attempt(candidate.repository.key, candidate.commit)
    ]


def run_sources(
    store: DiscoveryStore,
    candidates: list[ProbedRepository],
    settings: DiscoverySettings,
    work_directory: Path,
    jobs: int = 4,
    keep: bool = False,
    limit: int | None = None,
    runner: GitRunner | None = None,
    worker_command: list[str] | None = None,
    abort_after: int = SYSTEMIC_FAILURE_STREAK,
    now: datetime | None = None,
) -> StageOutcome:
    """Parse the candidates whose current commit has not been parsed yet.

    A commit whose fetch, read or parse failed is tried again after a backoff,
    up to ``max_attempts`` times.

    Args:
        store: Discovery cache; each summary is saved as soon as it is ready.
        candidates: Repositories that passed the probe filters.
        settings: Discovery settings.
        work_directory: Directory for the temporary clones.
        jobs: Number of repositories fetched and parsed at once.
        keep: Keep the clones instead of deleting them.
        limit: Most repositories to parse of those that are due; None for all.
        runner: Hardened git runner, for tests.
        worker_command: Command that starts the parse worker, for tests.
        abort_after: Repositories that fail in a row and so stop the stage.
        now: Time of the run; defaults to the current time.

    Returns:
        How many repositories were parsed and how many of them failed.
    """
    now = now or datetime.now(timezone.utc)
    log = FailureLog(store, "sources", settings, now, abort_after)
    pending = _unparsed_candidates(store, log, candidates, settings)[:limit]
    logger.info("Parsing %d of %d candidates", len(pending), len(candidates))

    def inspect(candidate: ProbedRepository) -> SourceSummary:
        return inspect_repository(
            candidate.repository.clone_url,
            candidate.commit,
            work_directory / package_name(candidate.repository.full_name),
            settings,
            keep=keep,
            runner=runner,
            worker_command=worker_command,
        )

    started = time.monotonic()
    with finished_work(
        lambda candidate: _inspect_candidate(candidate, log, inspect), pending, jobs
    ) as finished:
        for done, (candidate, result) in enumerate(finished, start=1):
            _save_summary(store, log, candidate, result)
            if done % 100 == 0:
                elapsed = time.monotonic() - started
                logger.info("Parsed %d of %d in %.0f s", done, len(pending), elapsed)
    return log.close()


def _save_summary(
    store: DiscoveryStore,
    log: FailureLog,
    candidate: ProbedRepository,
    result: SourceSummary | SourceFailure | None,
) -> None:
    """Store a summary, or count the failure of one candidate."""
    key, commit = candidate.repository.key, candidate.commit
    if isinstance(result, SourceFailure):
        logger.debug("Sources failed for %s: %s", key, result)
        log.failed(key, commit, result.reason, str(result), result.external)
    elif result is not None:
        store.save_result(SOURCES, key, commit, result)
        log.succeeded()
