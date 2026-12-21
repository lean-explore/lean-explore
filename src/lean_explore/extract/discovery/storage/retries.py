"""Count failed attempts, space out retries and stop a stage that keeps failing.

A failure is never stored as a result. It is counted per repository with the
input it failed on, and the next attempt on that input waits for a backoff that
doubles each time. After ``max_attempts`` failures on the same input the
repository is parked: the stage leaves it alone until its input changes, and
the report counts it as ``gave-up-<reason>``. A new input starts again from
nothing.

Not every failure is about a repository. One that the caller knows to be
external, such as a network that is down or a disk that is full, is never
recorded. The others are held back until a success shows that the stage works:

- a run of failures long enough to mean a broken service or tool stops the
  stage. None of them counts as an attempt, but the repositories are noted, so
  that broken ones that stand next to each other stop the stage only once;
- failures of a run in which nothing succeeded are counted, so that one
  repository cannot fail every run for ever, but the next run may try again
  at once.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

from lean_explore.extract.discovery.sanitise import clean_line
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage.store import (
    DiscoveryStore,
    Failure,
    StageName,
)

logger = logging.getLogger(__name__)

MAX_BACKOFF = timedelta(days=30)
MAX_DETAIL_CHARACTERS = 300
SYSTEMIC_FAILURE_STREAK = 15
"""Repositories that fail in a row, with no success between them, and thereby
stop a stage. Only failures that are external or a repository's first count."""

UNUSABLE_ANSWER_STREAK = 5
"""Unusable answers in a row, with no usable one between them, that stop a
stage. Each has been paid for, so the limit is low."""

MIN_FAILURES_FOR_ERROR = 10
"""Fewest failures of a run with successes that can make their share an error."""


class StageError(RuntimeError):
    """A stage that failed as a whole, as opposed to on single repositories."""


@dataclass
class StageOutcome:
    """What one run of a stage did.

    Attributes:
        attempted: Repositories the stage worked on.
        failed: Repositories whose attempt failed.
        stop_reason: Why the stage stopped early; empty when it did not.
    """

    attempted: int = 0
    failed: int = 0
    stop_reason: str = ""

    @property
    def aborted(self) -> bool:
        """Whether the stage stopped before it had tried every repository."""
        return bool(self.stop_reason)

    def check(self, stage: str, settings: DiscoverySettings) -> None:
        """Raise when the stage stopped early or too much of it failed.

        Raises:
            StageError: If the stage stopped early, if nothing it attempted
                succeeded, or if the share of failed repositories exceeds
                ``max_stage_failure_share``.
        """
        if self.aborted:
            raise StageError(f"{stage} stopped early: {self.stop_reason}")
        if not self.failed:
            return
        share = self.failed / self.attempted
        too_many = (
            self.failed >= MIN_FAILURES_FOR_ERROR
            and share > settings.max_stage_failure_share
        )
        if too_many or self.failed == self.attempted:
            raise StageError(
                f"{stage} failed for {self.failed} of {self.attempted} "
                f"repositories ({share:.0%})"
            )


def is_parked(failure: Failure, settings: DiscoverySettings) -> bool:
    """Tell whether a repository used up its attempts on its last input."""
    return failure.attempts >= settings.max_attempts


def failure_reason(
    failure: Failure | None,
    input_key: str | None,
    not_reached: str,
    settings: DiscoverySettings,
) -> str:
    """Name why a stage has no result for the current input of a repository.

    Args:
        failure: Failed attempts of the stage on the repository, if any.
        input_key: Input the stage needs a result for.
        not_reached: Reason to give when the stage has not tried this input.
        settings: Discovery settings (``max_attempts``).

    Returns:
        The reason the report counts.
    """
    if failure is None or failure.input != input_key:
        return not_reached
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
        False for an input that failed before while its backoff runs, and once
        the repository is parked on it. An input that has not failed is
        always attempted.
    """
    if failure is None or failure.input != input_key:
        return True
    waited = now >= datetime.fromisoformat(failure.retry_at)
    return waited and not is_parked(failure, settings)


def next_failure(
    previous: Failure | None,
    input_key: str | None,
    reason: str,
    detail: str,
    now: datetime,
    settings: DiscoverySettings,
    wait: bool = True,
) -> Failure:
    """Count one more failed attempt and set the time of the next one.

    Args:
        previous: Earlier failed attempts, if any; those on another input do
            not count.
        input_key: Input of the failed attempt.
        reason: Short identifier of the failure.
        detail: Message of the failure.
        now: Time of the attempt, with a time zone.
        settings: Discovery settings (``retry_backoff_hours``).
        wait: Whether the next attempt waits for the backoff.
    """
    repeated = previous is not None and previous.input == input_key
    attempts = (previous.attempts if previous and repeated else 0) + 1
    backoff = timedelta(hours=settings.retry_backoff_hours) * 2 ** min(attempts - 1, 16)
    retry_at = now + min(backoff, MAX_BACKOFF) if wait else now
    return Failure(
        input_key,
        attempts,
        retry_at.isoformat(),
        reason,
        clean_line(detail, MAX_DETAIL_CHARACTERS),
    )


@dataclass(frozen=True)
class _HeldFailure:
    """A failure that is not recorded yet."""

    name: str
    input_key: str | None
    reason: str
    detail: str


class FailureLog:
    """Record the failures of one stage run and detect a systemic streak."""

    def __init__(
        self,
        store: DiscoveryStore,
        stage: StageName,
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
            abort_after: Repositories in a row whose failure stops the stage.
        """
        self.store = store
        self.stage = stage
        self.settings = settings
        self.now = now
        self.abort_after = abort_after
        self.known = store.failures(stage)
        self.outcome = StageOutcome()
        self._streak = 0
        self._unusable_streak = 0
        self._service_works = False
        self._held: list[_HeldFailure] = []

    @property
    def aborted(self) -> bool:
        """Whether the stage has stopped early."""
        return self.outcome.aborted

    def may_attempt(self, name: str, input_key: str | None) -> bool:
        """Tell whether the stage may work on a repository in this run."""
        return should_attempt(self.known.get(name), input_key, self.now, self.settings)

    def succeeded(self) -> None:
        """Count a success; the failures held back before it are recorded."""
        self.outcome.attempted += 1
        self._unusable_streak = 0
        self._confirm()

    def failed(
        self,
        name: str,
        input_key: str | None,
        reason: str,
        detail: str,
        external: bool = False,
    ) -> None:
        """Count a failed attempt.

        Args:
            name: Lowercase ``owner/name`` of the repository.
            input_key: Input the attempt worked on.
            reason: Short identifier of the failure.
            detail: Message of the failure.
            external: Whether the cause is known to lie outside the
                repository. Such a failure is never recorded against it.
        """
        self.outcome.attempted += 1
        self.outcome.failed += 1
        if not external:
            self._held.append(_HeldFailure(name, input_key, reason, detail))
        # A repository that failed before probably fails for its own reasons.
        self._streak += external or name not in self.known
        if self._streak >= self.abort_after:
            self._stop(
                f"{self._streak} repositories failed in a row, last: {reason} "
                f"({clean_line(detail, MAX_DETAIL_CHARACTERS)}); none of these "
                "failures counts as an attempt"
            )

    def unusable(
        self, name: str, input_key: str | None, reason: str, detail: str
    ) -> None:
        """Count an attempt that the service answered with nothing usable.

        The answer shows that the service works, so the failure is recorded at
        once, and so are those held back before it.
        """
        self.outcome.attempted += 1
        self.outcome.failed += 1
        self._confirm()
        self._record(_HeldFailure(name, input_key, reason, detail))
        self._unusable_streak += 1
        if self._unusable_streak >= UNUSABLE_ANSWER_STREAK:
            self._stop(
                f"{self._unusable_streak} answers in a row were unusable, last: "
                f"{clean_line(detail, MAX_DETAIL_CHARACTERS)}"
            )

    def close(self) -> StageOutcome:
        """Record the failures still held back; without an attempt after a stop."""
        if self.aborted:
            self._note_held()
        else:
            self._record_held()
        return self.outcome

    def _stop(self, reason: str) -> None:
        """Stop the stage, keeping the first reason."""
        if not self.aborted:
            logger.error("Stopping %s: %s", self.stage, reason)
            self.outcome.stop_reason = reason

    def _confirm(self) -> None:
        """Note that the service works and record what was held back."""
        self._service_works = True
        if not self.aborted:
            self._record_held()

    def _record_held(self) -> None:
        """Record every failure held back and end the streak."""
        for failure in self._held:
            self._record(failure)
        self._held = []
        self._streak = 0

    def _note_held(self) -> None:
        """Make the repositories of a streak known, without counting an attempt.

        The next run tries them again at once, and a repository that is known
        does not count towards a streak.
        """
        for held in self._held:
            if held.name in self.known:
                continue
            failure = Failure(
                held.input_key,
                0,
                self.now.isoformat(),
                held.reason,
                clean_line(held.detail, MAX_DETAIL_CHARACTERS),
            )
            self.known[held.name] = failure
            self.store.save_failure(self.stage, held.name, failure)
        self._held = []

    def _record(self, held: _HeldFailure) -> None:
        """Store one more failed attempt of a repository."""
        failure = next_failure(
            self.known.get(held.name),
            held.input_key,
            held.reason,
            held.detail,
            self.now,
            self.settings,
            wait=self._service_works,
        )
        self.known[held.name] = failure
        self.store.save_failure(self.stage, held.name, failure)
