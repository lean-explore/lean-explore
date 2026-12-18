"""Tests for attempt counts, backoff and the stop on a streak of failures."""

from datetime import datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery.retries import (
    MAX_BACKOFF,
    FailureLog,
    StageError,
    StageOutcome,
    failure_reason,
    next_failure,
    should_attempt,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.store import DiscoveryStore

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


def test_should_attempt():
    """Backoff applies to any input; parking only to the input that failed."""
    assert should_attempt(None, "c1", NOW, SETTINGS)
    failure = next_failure(None, "c1", "fetch-failed", "", NOW, SETTINGS)
    assert not should_attempt(failure, "c1", NOW + timedelta(hours=11), SETTINGS)
    assert not should_attempt(failure, "c2", NOW + timedelta(hours=11), SETTINGS)
    assert should_attempt(failure, "c1", NOW + timedelta(hours=13), SETTINGS)
    for _ in range(2):
        failure = next_failure(failure, "c1", "fetch-failed", "", NOW, SETTINGS)
    later = NOW + timedelta(days=365)
    assert failure.attempts == 3
    assert not should_attempt(failure, "c1", later, SETTINGS)
    assert should_attempt(failure, "c2", later, SETTINGS)
    assert failure_reason(failure, SETTINGS) == "gave-up-fetch-failed"
    carried = next_failure(failure, "c2", "fetch-failed", "", NOW, SETTINGS)
    assert carried.attempts == 4


@pytest.fixture
def store(tmp_path) -> DiscoveryStore:
    """An empty cache."""
    return DiscoveryStore(tmp_path / "cache.sqlite")


def test_failures_are_recorded_once_a_success_follows(store):
    """A failure is held back until the stage shows it still works."""
    log = FailureLog(store, "sources", SETTINGS, NOW, abort_after=3)
    log.failed([("a/one", "c1")], "fetch-failed", "boom")
    assert store.failures("sources") == {}
    log.succeeded()
    assert store.failures("sources")["a/one"].attempts == 1
    log.failed([("a/two", "c1")], "fetch-failed", "boom")
    outcome = log.close()
    assert set(store.failures("sources")) == {"a/one", "a/two"}
    assert (outcome.attempted, outcome.failed, outcome.aborted) == (3, 2, False)


def test_streak_stops_the_stage_and_leaves_no_mark(store):
    """Failures in a row abort the stage; none of them counts as an attempt."""
    log = FailureLog(store, "sources", SETTINGS, NOW, abort_after=3)
    log.failed([("a/early", "c1")], "fetch-failed", "boom")
    log.succeeded()
    for name in ("a/one", "a/two", "a/three"):
        assert not log.aborted
        log.failed([(name, "c1")], "fetch-failed", "network down")
    assert log.aborted
    log.succeeded()
    outcome = log.close()
    assert set(store.failures("sources")) == {"a/early"}
    with pytest.raises(StageError, match="streak"):
        outcome.check("sources", SETTINGS)


def test_repeated_failures_of_known_repositories_do_not_stop_the_stage(store):
    """Repositories that failed before are counted again, not taken for an outage."""
    first = FailureLog(store, "sources", SETTINGS, NOW, abort_after=2)
    for name in ("a/one", "a/two"):
        first.failed([(name, "c1")], "fetch-failed", "boom")
        first.succeeded()
    later = NOW + timedelta(days=2)
    second = FailureLog(store, "sources", SETTINGS, later, abort_after=2)
    assert second.may_attempt("a/one", "c1")
    assert not FailureLog(store, "sources", SETTINGS, NOW).may_attempt("a/one", "c1")
    for name in ("a/one", "a/two"):
        second.failed([(name, "c1")], "fetch-failed", "boom")
    assert not second.aborted
    second.close()
    assert store.failures("sources")["a/one"].attempts == 2


def test_answer_failures_are_recorded_at_once(store):
    """A failure that cannot be systemic never joins a streak."""
    log = FailureLog(store, "classifications", SETTINGS, NOW, abort_after=2)
    for name in ("a/one", "a/two", "a/three"):
        log.failed([(name, "f1")], "answer-invalid", "not JSON", systemic=False)
    assert not log.aborted
    assert len(store.failures("classifications")) == 3


def test_a_result_clears_the_failures(store):
    """Storing a result ends the count of failed attempts."""
    log = FailureLog(store, "sources", SETTINGS, NOW)
    log.failed([("a/one", "c1")], "fetch-failed", "boom")
    log.close()
    assert "a/one" in store.failures("sources")
    store.save_stage("sources", "a/one", "c1", {"revision": "c1"})
    assert store.failures("sources") == {}


def test_outcome_check():
    """A large share of failures is an error; a few failures are not."""
    StageOutcome(attempted=100, failed=15).check("probe", SETTINGS)
    StageOutcome(attempted=5, failed=5).check("probe", SETTINGS)
    StageOutcome().check("probe", SETTINGS)
    with pytest.raises(StageError, match="30 of 100"):
        StageOutcome(attempted=100, failed=30).check("probe", SETTINGS)
