"""Tests for the sources stage: isolation of failures."""

import time
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery.candidates import ProbedRepository
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.records import SUMMARY_VERSION, Refusal
from lean_explore.extract.discovery.selection import evaluate
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import (
    SOURCES,
    SourceFailure,
    run_sources,
    source_limits,
    stage,
)
from lean_explore.extract.discovery.storage import DiscoveryStore, StageError
from tests.extract.discovery.helpers import (
    commit_id,
    probe_record,
    probed_candidates,
    repository_record,
    sources_record,
)

SETTINGS = DiscoverySettings(min_declarations=10, model="model-under-test")
NOW = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)
TODAY = date(2026, 12, 18)


def _pushed(candidate: ProbedRepository, commit: str) -> ProbedRepository:
    """Return the candidate as probed at another commit."""
    return replace(candidate, probe=replace(candidate.probe, commit=commit))


def _fake_inspect(failing: dict[str, Exception], seen: list[str]):
    def inspect(clone_url, revision, directory, settings, **options):
        seen.append(clone_url)
        for name, error in failing.items():
            if clone_url.endswith(f"{name}.git"):
                raise error
        return sources_record(revision, 40)

    return inspect


class TestSources:
    """Parsing candidates in parallel."""

    def test_only_new_commits_and_versions_are_parsed(self, tmp_path, monkeypatch):
        """Candidates parsed at their commit by this summary version are skipped."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        seen: list[str] = []
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect({}, seen))
        candidates = probed_candidates(3)
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 3
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 0
        older = sources_record(commit_id("c"), 40, version=SUMMARY_VERSION - 1)
        store.save_result(SOURCES, "o/r001", commit_id("c"), older)
        candidates[2] = _pushed(candidates[2], commit_id("d"))
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 2
        assert len(seen) == 5
        assert store.results(SOURCES)["o/r002"].input_key == commit_id("d")

    def test_one_failing_repository_does_not_stop_the_others(
        self, tmp_path, monkeypatch
    ):
        """Any exception is recorded against its repository; the rest are saved."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        seen: list[str] = []
        failing = {
            "r003": RuntimeError("the parser module is missing"),
            "r007": SourceFailure("parse-crashed", "the parser died of signal 6"),
        }
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect(failing, seen))
        outcome = run_sources(
            store, probed_candidates(40), SETTINGS, tmp_path, jobs=4, now=NOW
        )
        assert (outcome.attempted, outcome.failed, outcome.aborted) == (40, 2, False)
        assert len(store.results(SOURCES)) == 38
        failures = store.failures("sources")
        assert failures["o/r003"].reason == "inspect-error"
        assert "parser module is missing" in failures["o/r003"].detail
        assert failures["o/r007"].reason == "parse-crashed"
        assert failures["o/r007"].attempts == 1
        outcome.check("sources", SETTINGS)

    def test_new_commit_starts_afresh(self, tmp_path, monkeypatch):
        """After parking, a push is tried at once and has all its attempts."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        failing = {"r000": SourceFailure("fetch-failed", "boom")}
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect(failing, []))
        settings = DiscoverySettings(max_attempts=1)
        candidates = probed_candidates(1)
        run_sources(store, candidates, settings, tmp_path, now=NOW)
        assert run_sources(store, candidates, settings, tmp_path).attempted == 0
        candidates[0] = _pushed(candidates[0], commit_id("d"))
        outcome = run_sources(store, candidates, SETTINGS, tmp_path, now=NOW)
        assert outcome.attempted == 1
        assert store.failures("sources")["o/r000"].attempts == 1

    def test_limit_counts_only_what_is_due(self, tmp_path, monkeypatch):
        """Each run with a limit goes on where the last one stopped."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        seen: list[str] = []
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect({}, seen))
        candidates = probed_candidates(5)
        attempted = [
            run_sources(store, candidates, SETTINGS, tmp_path, limit=2).attempted
            for _ in range(4)
        ]
        assert attempted == [2, 2, 1, 0] and len(set(seen)) == 5

    def test_raised_limit_admits_a_refused_commit(self, tmp_path, monkeypatch):
        """A refused repository is parsed again once a limit is higher."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        seen: list[str] = []
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect({}, seen))
        refused = sources_record(
            commit_id("c"),
            0,
            refusal=Refusal("too-many-files", "", source_limits(SETTINGS)),
        )
        store.save_result(SOURCES, "o/r000", commit_id("c"), refused)
        candidates = probed_candidates(1)
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 0
        raised = replace(SETTINGS, max_lean_files=SETTINGS.max_lean_files * 2)
        assert run_sources(store, candidates, raised, tmp_path).attempted == 1
        assert store.results(SOURCES)["o/r000"].record.refusal is None

    def test_local_errors_are_not_held_against_repositories(
        self, tmp_path, monkeypatch
    ):
        """A full disk is an error of the run; the next one tries again at once."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        failing = {
            f"r{index:03d}": SourceFailure("local-error", "disk full", external=True)
            for index in range(3)
        }
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect(failing, []))
        candidates = probed_candidates(3)
        outcome = run_sources(store, candidates, SETTINGS, tmp_path, now=NOW)
        with pytest.raises(StageError):
            outcome.check("sources", SETTINGS)
        assert store.failures("sources") == {} and store.results(SOURCES) == {}
        failing.clear()
        again = run_sources(store, candidates, SETTINGS, tmp_path, now=NOW)
        assert (again.attempted, again.failed) == (3, 0)

    def test_failures_back_off_then_park(self, tmp_path, monkeypatch):
        """A repository that always fails is tried a bounded number of times.

        It is the only one there is, so it fails as many runs, and no more.
        """
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        store.save_repositories([repository_record("o/r000")], "run")
        store.save_result(
            PROBES, "o/r000", "2026-12-01T00:00:00Z", probe_record(commit_id("c"))
        )
        seen: list[str] = []
        failing = {"r000": SourceFailure("fetch-failed", "git fetch timed out")}
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect(failing, seen))
        settings = DiscoverySettings(max_attempts=3, retry_backoff_hours=12)
        candidates = probed_candidates(1)
        when = NOW
        for day in range(60):
            run_sources(store, candidates, settings, tmp_path, now=when)
            when += timedelta(days=1)
        assert len(seen) == 3, "three attempts in sixty daily runs"
        failure = store.failures("sources")["o/r000"]
        assert (failure.attempts, failure.reason) == (3, "fetch-failed")
        funnel, _ = evaluate(store, settings)
        assert funnel.steps[-1].rejected == {"gave-up-fetch-failed": 1}
        candidates[0] = _pushed(candidates[0], commit_id("d"))
        del failing["r000"]
        assert run_sources(store, candidates, settings, tmp_path, now=when).failed == 0
        assert store.failures("sources") == {}

    def test_failure_in_backoff_is_reported_by_its_reason(self, tmp_path, monkeypatch):
        """The funnel names the failure instead of saying the stage has not run."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        store.save_repositories([repository_record("o/r000")], "run")
        store.save_result(
            PROBES, "o/r000", "2026-12-01T00:00:00Z", probe_record(commit_id("c"))
        )
        failing = {"r000": SourceFailure("fetch-failed", "boom")}
        monkeypatch.setattr(stage, "inspect_repository", _fake_inspect(failing, []))
        run_sources(store, probed_candidates(1), SETTINGS, tmp_path, now=NOW)
        funnel, _ = evaluate(store, SETTINGS)
        assert funnel.steps[-1].rejected == {"fetch-failed": 1}
        assert store.results(SOURCES) == {}, "a failure is never stored as a summary"

    def test_streak_of_failures_stops_the_stage(self, tmp_path, monkeypatch):
        """When everything fails, the stage stops and blames no repository."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        seen: list[str] = []

        def offline(clone_url, revision, directory, settings, **options):
            seen.append(clone_url)
            time.sleep(0.02)
            raise SourceFailure("fetch-failed", "could not resolve host")

        monkeypatch.setattr(stage, "inspect_repository", offline)
        outcome = run_sources(
            store, probed_candidates(200), SETTINGS, tmp_path, jobs=2, abort_after=5
        )
        assert outcome.aborted
        assert len(seen) < 30, "the remaining repositories are not fetched"
        failures = store.failures("sources").values()
        assert failures and all(failure.attempts == 0 for failure in failures)
        with pytest.raises(StageError):
            outcome.check("sources", SETTINGS)
