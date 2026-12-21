"""Count failed attempts, space out retries and stop a stage that keeps failing.

A failure is never stored as a result. It is counted per repository with the
input it failed on, and the next attempt waits for a backoff that doubles each
time. After ``max_attempts`` failures on the same input the repository is
parked: the stage leaves it alone until its input changes, and the report
counts it as ``gave-up-<reason>``.

Failures that follow one another without a success in between usually mean
that the network, the credentials or a tool is broken, not the repositories.
Such a streak is not counted against the repositories: once it holds enough
repositories that had not failed before, the stage stops and exits with an
error.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage.store import DiscoveryStore, Failure

logger = logging.getLogger(__name__)

MAX_BACKOFF = timedelta(days=30)
SYSTEMIC_FAILURE_STREAK = 15
"""First failures in a row, with no success between them, that stop a stage."""

MIN_FAILURES_FOR_ERROR = 10
"""Fewest failures of one run that can make its failure share an error."""


class StageError(RuntimeError):
    """A stage that failed as a whole, as opposed to on single repositories."""


@dataclass
class StageOutcome:
    """What one run of a stage did.

    Attributes:
        attempted: Repositories the stage worked on.
        failed: Repositories whose attempt failed.
        aborted: Whether the stage stopped early on a streak of failures.
    """

    attempted: int = 0
    failed: int = 0
    aborted: bool = False

    def check(self, stage: str, settings: DiscoverySettings) -> None:
        """Raise when the stage stopped early or too much of it failed.

        Raises:
            StageError: If the stage was aborted, or the share of failed
                repositories exceeds ``max_stage_failure_share``.
        """
        if self.aborted:
            raise StageError(
                f"{stage} stopped after a streak of failures; nothing was "
                "recorded against the repositories of the streak"
            )
        if self.failed >= MIN_FAILURES_FOR_ERROR:
            share = self.failed / self.attempted
            if share > settings.max_stage_failure_share:
                raise StageError(
                    f"{stage} failed for {self.failed} of {self.attempted} "
                    f"repositories ({share:.0%})"
                )


def is_parked(failure: Failure, settings: DiscoverySettings) -> bool:
    """Tell whether a repository used up its attempts on its last input."""
    return failure.attempts >= settings.max_attempts


def failure_reason(failure: Failure, settings: DiscoverySettings) -> str:
    """Return the reason the report counts for a failure."""
    if is_parked(failure, settings):
        return f"gave-up-{failure.reason}"
    return failure.reason


def should_attempt(
    failure: Failure | None,
    input_key: str | None,
    now: datetime,
    settings: DiscoverySettings,
) -> bool:
    """Decide whether a stage may work on a repository now.

    Args:
        failure: Earlier failed attempts, if any.
        input_key: Input the stage would work on now.
        now: Current time, with a time zone.
        settings: Discovery settings (``max_attempts``).

    Returns:
        False while the backoff of the last failure runs, and for a parked
        repository whose input has not changed.
    """
    if failure is None:
        return True
    if now < datetime.fromisoformat(failure.retry_at):
        return False
    return not (is_parked(failure, settings) and failure.input == input_key)


def next_failure(
    previous: Failure | None,
    input_key: str | None,
    reason: str,
    detail: str,
    now: datetime,
    settings: DiscoverySettings,
) -> Failure:
    """Count one more failed attempt and set the time of the next one.

    The count carries over to a new input, so a repository that fails on every
    commit it pushes is retried less and less often.
    """
    attempts = (previous.attempts if previous else 0) + 1
    backoff = timedelta(hours=settings.retry_backoff_hours) * 2 ** min(attempts - 1, 16)
    retry_at = now + min(backoff, MAX_BACKOFF)
    return Failure(input_key, attempts, retry_at.isoformat(), reason, detail[:300])


class FailureLog:
    """Record the failures of one stage run and detect a systemic streak.

    Failures are held back until a success follows them, so that a streak that
    stops the stage leaves no mark on the repositories it hit.
    """

    def __init__(
        self,
        store: DiscoveryStore,
        stage: str,
        settings: DiscoverySettings,
        now: datetime,
        abort_after: int = SYSTEMIC_FAILURE_STREAK,
    ):
        """Bind the log to a stage of the cache.

        Args:
            store: Discovery cache.
            stage: Stage table the failures belong to.
            settings: Discovery settings (attempts and backoff).
            now: Time of the run, with a time zone.
            abort_after: Failures in a row, of repositories that had not
                failed before, that stop the stage.
        """
        self.store = store
        self.stage = stage
        self.settings = settings
        self.now = now
        self.abort_after = abort_after
        self.known = store.failures(stage)
        self.outcome = StageOutcome()
        self._first_failures = 0
        self._streak: list[tuple[list[tuple[str, str | None]], str, str]] = []

    @property
    def aborted(self) -> bool:
        """Whether a streak of failures has stopped the stage."""
        return self.outcome.aborted

    def may_attempt(self, name: str, input_key: str | None) -> bool:
        """Tell whether the stage may work on a repository in this run."""
        return should_attempt(self.known.get(name), input_key, self.now, self.settings)

    def succeeded(self, count: int = 1) -> None:
        """Count successes; the failures held back before them are recorded."""
        self.outcome.attempted += count
        if not self.outcome.aborted:
            self._flush()

    def failed(
        self,
        repositories: list[tuple[str, str | None]],
        reason: str,
        detail: str,
        systemic: bool = True,
    ) -> None:
        """Count one failed unit of work.

        Args:
            repositories: Name and input of every repository the unit covered.
            reason: Short identifier of the failure.
            detail: Message of the failure.
            systemic: Whether the failure may have a cause outside the
                repository. A failure that cannot, such as an answer the model
                gave in the wrong format, is recorded at once and does not
                count towards a streak.
        """
        self.outcome.attempted += len(repositories)
        self.outcome.failed += len(repositories)
        if not systemic:
            self._record(repositories, reason, detail)
            return
        self._streak.append((repositories, reason, detail))
        # A repository that failed before probably fails for its own reasons,
        # so only first failures can make a streak systemic.
        self._first_failures += any(name not in self.known for name, _ in repositories)
        if self._first_failures >= self.abort_after and not self.outcome.aborted:
            logger.error(
                "%s: %d failures in a row, stopping. Last: %s (%s)",
                self.stage,
                self._first_failures,
                reason,
                detail[:300],
            )
            self.outcome.aborted = True

    def close(self) -> StageOutcome:
        """Record the failures still held back, unless the stage was stopped."""
        if not self.outcome.aborted:
            self._flush()
        return self.outcome

    def _flush(self) -> None:
        """Record every failure held back."""
        for repositories, reason, detail in self._streak:
            self._record(repositories, reason, detail)
        self._streak = []
        self._first_failures = 0

    def _record(
        self, repositories: list[tuple[str, str | None]], reason: str, detail: str
    ) -> None:
        """Store one more failed attempt for each repository."""
        for name, input_key in repositories:
            failure = next_failure(
                self.known.get(name), input_key, reason, detail, self.now, self.settings
            )
            self.known[name] = failure
            self.store.save_failure(self.stage, name, failure)
