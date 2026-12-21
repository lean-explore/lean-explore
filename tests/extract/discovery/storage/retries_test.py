"""Tests for attempt counts, backoff and the stop on a streak of failures."""

from datetime import datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SOURCES
from lean_explore.extract.discovery.storage import (
    MAX_BACKOFF,
    UNUSABLE_ANSWER_STREAK,
    DiscoveryStore,
    FailureLog,
    StageError,
    StageOutcome,
    failure_reason,
    next_failure,
    should_attempt,
)
from tests.extract.discovery.helpers import sources_record

SETTINGS = DiscoverySettings(max_attempts=3, retry_backoff_hours=12)
NOW = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)


def test_backoff_doubles_and_is_capped():
    """Each failure waits twice as long as the one before, up to a month."""
    first = next_failure(None, "c1", "fetch-failed", "boom", NOW, SETTINGS)
    assert (first.attempts, first.input, first.reason) == (1, "c1", "fetch-failed")
    assert datetime.fromisoformat(first.retry_at) == NOW + timedelta(hours=12)
    second = next_failure(first, "c1", "fetch-failed", "boom", NOW, SETTINGS)
    assert datetime.fromisoformat(second.retry_at) == NOW + timedelta(hours=24)
    failure = second
    for _ in range(40):
        failure = next_failure(failure, "c1", "fetch-failed", "x" * 999, NOW, SETTINGS)
    assert datetime.fromisoformat(failure.retry_at) == NOW + MAX_BACKOFF
    assert len(failure.detail) == 300


def test_backoff_and_parking_apply_to_one_input():
    """An input that failed waits, then is parked; a new input starts afresh."""
    assert should_attempt(None, "c1", NOW, SETTINGS)
    failure = next_failure(None, "c1", "fetch-failed", "", NOW, SETTINGS)
    assert not should_attempt(failure, "c1", NOW + timedelta(hours=11), SETTINGS)
    assert should_attempt(failure, "c1", NOW + timedelta(hours=13), SETTINGS)
    assert should_attempt(failure, "c2", NOW, SETTINGS), "no wait for a new input"
    for _ in range(2):
        failure = next_failure(failure, "c1", "fetch-failed", "", NOW, SETTINGS)
    assert failure.attempts == 3
    assert not should_attempt(failure, "c1", NOW + timedelta(days=365), SETTINGS)
    assert should_attempt(failure, "c2", NOW, SETTINGS)
    afresh = next_failure(failure, "c2", "fetch-failed", "", NOW, SETTINGS)
    assert afresh.attempts == 1


def test_failure_reason():
    """The report names a failure only for the input it happened on."""
    failure = next_failure(None, "c1", "fetch-failed", "", NOW, SETTINGS)
    assert failure_reason(None, "c1", "not-parsed", SETTINGS) == "not-parsed"
    assert failure_reason(failure, "c1", "not-parsed", SETTINGS) == "fetch-failed"
    assert failure_reason(failure, "c2", "not-parsed", SETTINGS) == "not-parsed"
    for _ in range(2):
        failure = next_failure(failure, "c1", "fetch-failed", "", NOW, SETTINGS)
    parked = failure_reason(failure, "c1", "not-parsed", SETTINGS)
    assert parked == "gave-up-fetch-failed"


@pytest.fixture
def store(tmp_path) -> DiscoveryStore:
    """An empty cache."""
    return DiscoveryStore(tmp_path / "cache.sqlite")


def test_failures_are_recorded_once_a_success_follows(store):
    """A failure is held back until the stage shows it still works."""
    log = FailureLog(store, "sources", SETTINGS, NOW, abort_after=3)
    log.failed("a/one", "c1", "fetch-failed", "boom")
    assert store.failures("sources") == {}
    log.succeeded()
    assert store.failures("sources")["a/one"].attempts == 1
    log.failed("a/two", "c1", "fetch-failed", "boom")
    outcome = log.close()
    assert set(store.failures("sources")) == {"a/one", "a/two"}
    assert (outcome.attempted, outcome.failed, outcome.aborted) == (3, 2, False)


def test_streak_stops_the_stage_and_counts_no_attempt(store):
    """Failures in a row abort the stage; none of them counts as an attempt."""
    log = FailureLog(store, "sources", SETTINGS, NOW, abort_after=3)
    log.failed("a/early", "c1", "fetch-failed", "boom")
    log.succeeded()
    for name in ("a/one", "a/two", "a/three"):
        assert not log.aborted
        log.failed(name, "c1", "fetch-failed", "network down")
    assert log.aborted
    log.succeeded()
    outcome = log.close()
    attempts = {name: f.attempts for name, f in store.failures("sources").items()}
    assert attempts == {"a/early": 1, "a/one": 0, "a/two": 0, "a/three": 0}
    with pytest.raises(StageError, match="3 repositories failed in a row"):
        outcome.check("sources", SETTINGS)


def test_broken_neighbours_stop_the_stage_only_once(store):
    """The next run gets past repositories that ended the last one."""
    broken = ("a/one", "a/two", "a/three")

    def run(day: int) -> FailureLog:
        now = NOW + timedelta(days=day)
        log = FailureLog(store, "sources", SETTINGS, now, abort_after=2)
        for name in (*broken, "b/healthy"):
            if log.aborted or not log.may_attempt(name, "c1"):
                continue
            if name in broken:
                log.failed(name, "c1", "fetch-failed", "gone")
            else:
                log.succeeded()
        log.close()
        return log

    assert run(0).aborted
    second = run(1)
    assert not second.aborted
    assert second.outcome.attempted == 4
    assert store.failures("sources")["a/one"].attempts == 1


def test_repeated_failures_of_known_repositories_do_not_stop_the_stage(store):
    """Repositories that failed before are counted again, not taken for an outage."""
    first = FailureLog(store, "sources", SETTINGS, NOW, abort_after=2)
    for name in ("a/one", "a/two"):
        first.failed(name, "c1", "fetch-failed", "boom")
        first.succeeded()
    later = NOW + timedelta(days=2)
    second = FailureLog(store, "sources", SETTINGS, later, abort_after=2)
    assert second.may_attempt("a/one", "c1")
    assert not FailureLog(store, "sources", SETTINGS, NOW).may_attempt("a/one", "c1")
    for name in ("a/one", "a/two"):
        second.failed(name, "c1", "fetch-failed", "boom")
    assert not second.aborted
    second.close()
    assert store.failures("sources")["a/one"].attempts == 2


def test_external_failures_are_never_recorded(store):
    """A cause outside the repositories counts for the run but not against them."""
    log = FailureLog(store, "sources", SETTINGS, NOW, abort_after=3)
    log.failed("a/one", "c1", "fetch-failed", "no network", external=True)
    log.succeeded()
    log.failed("a/two", "c1", "local-error", "disk full", external=True)
    outcome = log.close()
    assert store.failures("sources") == {}
    assert (outcome.attempted, outcome.failed) == (3, 2)
    again = FailureLog(store, "sources", SETTINGS, NOW, abort_after=2)
    again.failed("a/one", "c1", "fetch-failed", "no network", external=True)
    again.failed("a/two", "c1", "fetch-failed", "no network", external=True)
    assert again.aborted


def test_failures_of_a_run_without_success_do_not_delay_the_next(store):
    """They count, so that no repository fails every run for ever, but do not wait."""
    for attempt in range(1, SETTINGS.max_attempts + 1):
        log = FailureLog(store, "sources", SETTINGS, NOW)
        assert log.may_attempt("a/one", "c1")
        log.failed("a/one", "c1", "parse-crashed", "signal 6")
        with pytest.raises(StageError, match="1 of 1"):
            log.close().check("sources", SETTINGS)
        assert store.failures("sources")["a/one"].attempts == attempt
    last = FailureLog(store, "sources", SETTINGS, NOW)
    assert not last.may_attempt("a/one", "c1")
    last.close().check("sources", SETTINGS)


def test_unusable_answers_are_recorded_and_soon_stop_the_stage(store):
    """Each was paid for, so few of them in a row are enough."""
    log = FailureLog(store, "classifications", SETTINGS, NOW)
    for index in range(UNUSABLE_ANSWER_STREAK - 1):
        log.unusable(f"a/r{index}", "f1", "answer-invalid", "not JSON")
    log.succeeded()
    for index in range(UNUSABLE_ANSWER_STREAK):
        assert not log.aborted
        log.unusable(f"b/r{index}", "f1", "answer-invalid", "not JSON")
    assert log.aborted
    outcome = log.close()
    assert len(store.failures("classifications")) == 2 * UNUSABLE_ANSWER_STREAK - 1
    assert outcome.failed == 2 * UNUSABLE_ANSWER_STREAK - 1
    with pytest.raises(StageError, match="answers in a row were unusable"):
        outcome.check("classify", SETTINGS)


def test_details_a_database_cannot_store_are_cleaned(store):
    """Text that is not valid Unicode ends neither the stage nor the record."""
    log = FailureLog(store, "sources", SETTINGS, NOW)
    log.failed("a/one", "c1", "fetch-failed", "bad \ud800 text")
    log.close()
    assert store.failures("sources")["a/one"].detail == "bad text"


def test_a_result_clears_the_failures(store):
    """Storing a result ends the count of failed attempts."""
    log = FailureLog(store, "sources", SETTINGS, NOW)
    log.failed("a/one", "c1", "fetch-failed", "boom")
    log.close()
    assert "a/one" in store.failures("sources")
    store.save_result(SOURCES, "a/one", "c1", sources_record("c1", 40))
    assert store.failures("sources") == {}


def test_outcome_check():
    """No success, or a large share of failures, is an error; a few are not."""
    StageOutcome().check("probe", SETTINGS)
    StageOutcome(attempted=100, failed=15).check("probe", SETTINGS)
    StageOutcome(attempted=9, failed=8).check("probe", SETTINGS)
    with pytest.raises(StageError, match="30 of 100"):
        StageOutcome(attempted=100, failed=30).check("probe", SETTINGS)
    with pytest.raises(StageError, match="9 of 9"):
        StageOutcome(attempted=9, failed=9).check("probe", SETTINGS)
