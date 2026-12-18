"""Tests for the sources and classification stages: isolation of failures."""

import time
from datetime import date, datetime, timedelta, timezone

import pytest

from lean_explore.extract.discovery import stages
from lean_explore.extract.discovery.declarations import SUMMARY_VERSION
from lean_explore.extract.discovery.funnel import Candidate, evaluate
from lean_explore.extract.discovery.retries import StageError
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SourceFailure
from lean_explore.extract.discovery.stages import (
    Prompt,
    build_prompts,
    classify_prompts,
    is_current,
    refresh_delay_days,
    run_sources,
)
from lean_explore.extract.discovery.store import DiscoveryStore
from tests.extract.discovery.helpers import (
    FakeChat,
    commit_id,
    probe_record,
    repository_record,
    sources_record,
)

SETTINGS = DiscoverySettings(min_declarations=10, model="model-under-test")
NOW = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)
TODAY = date(2026, 12, 18)


def _candidates(count: int) -> list[Candidate]:
    return [
        Candidate(repository_record(f"o/r{index:03d}"), probe_record(commit_id("c")))
        for index in range(count)
    ]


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
        monkeypatch.setattr(stages, "inspect_repository", _fake_inspect({}, seen))
        candidates = _candidates(3)
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 3
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 0
        older = {
            **sources_record(commit_id("c"), 40),
            "summary_version": SUMMARY_VERSION - 1,
        }
        store.save_stage("sources", "o/r001", commit_id("c"), older)
        candidates[2].probe["commit"] = commit_id("d")
        assert run_sources(store, candidates, SETTINGS, tmp_path).attempted == 2
        assert len(seen) == 5
        assert store.stage("sources")["o/r002"][0] == commit_id("d")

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
        monkeypatch.setattr(stages, "inspect_repository", _fake_inspect(failing, seen))
        outcome = run_sources(
            store, _candidates(40), SETTINGS, tmp_path, jobs=4, now=NOW
        )
        assert (outcome.attempted, outcome.failed, outcome.aborted) == (40, 2, False)
        assert len(store.stage("sources")) == 38
        failures = store.failures("sources")
        assert failures["o/r003"].reason == "inspect-error"
        assert "parser module is missing" in failures["o/r003"].detail
        assert failures["o/r007"].reason == "parse-crashed"
        assert failures["o/r007"].attempts == 1
        outcome.check("sources", SETTINGS)

    def test_failures_back_off_then_park(self, tmp_path, monkeypatch):
        """A repository that always fails is tried a bounded number of times."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        store.save_repositories([repository_record("o/r000")], "run")
        store.save_stage(
            "probes", "o/r000", "2026-12-01T00:00:00Z", probe_record(commit_id("c"))
        )
        seen: list[str] = []
        failing = {"r000": SourceFailure("fetch-failed", "git fetch timed out")}
        monkeypatch.setattr(stages, "inspect_repository", _fake_inspect(failing, seen))
        settings = DiscoverySettings(max_attempts=3, retry_backoff_hours=12)
        candidates = _candidates(1)
        when = NOW
        for day in range(60):
            run_sources(store, candidates, settings, tmp_path, now=when)
            when += timedelta(days=1)
        assert len(seen) == 3, "three attempts in sixty daily runs"
        failure = store.failures("sources")["o/r000"]
        assert (failure.attempts, failure.reason) == (3, "fetch-failed")
        funnel, _ = evaluate(store, settings)
        assert funnel.steps[-1].rejected == {"gave-up-fetch-failed": 1}
        candidates[0].probe["commit"] = commit_id("d")
        del failing["r000"]
        assert run_sources(store, candidates, settings, tmp_path, now=when).failed == 0
        assert store.failures("sources") == {}

    def test_failure_in_backoff_is_reported_by_its_reason(self, tmp_path, monkeypatch):
        """The funnel names the failure instead of saying the stage has not run."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        store.save_repositories([repository_record("o/r000")], "run")
        store.save_stage(
            "probes", "o/r000", "2026-12-01T00:00:00Z", probe_record(commit_id("c"))
        )
        failing = {"r000": SourceFailure("fetch-failed", "boom")}
        monkeypatch.setattr(stages, "inspect_repository", _fake_inspect(failing, []))
        run_sources(store, _candidates(1), SETTINGS, tmp_path, now=NOW)
        funnel, _ = evaluate(store, SETTINGS)
        assert funnel.steps[-1].rejected == {"fetch-failed": 1}
        assert store.stage("sources") == {}, "a failure is never stored as a summary"

    def test_streak_of_failures_stops_the_stage(self, tmp_path, monkeypatch):
        """When everything fails, the stage stops and blames no repository."""
        store = DiscoveryStore(tmp_path / "cache.sqlite")
        seen: list[str] = []

        def offline(clone_url, revision, directory, settings, **options):
            seen.append(clone_url)
            time.sleep(0.02)
            raise SourceFailure("fetch-failed", "could not resolve host")

        monkeypatch.setattr(stages, "inspect_repository", offline)
        outcome = run_sources(
            store, _candidates(200), SETTINGS, tmp_path, jobs=2, abort_after=5
        )
        assert outcome.aborted
        assert len(seen) < 30, "the remaining repositories are not fetched"
        assert store.failures("sources") == {}
        with pytest.raises(StageError):
            outcome.check("sources", SETTINGS)


def _classified_store(tmp_path, count: int) -> tuple[DiscoveryStore, list[Prompt]]:
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    names = [f"o/r{index:03d}" for index in range(count)]
    store.save_repositories([repository_record(name) for name in names], "run")
    for name in names:
        store.save_stage(
            "probes", name, "2026-12-01T00:00:00Z", probe_record(commit_id("c"))
        )
        store.save_stage(
            "sources", name, commit_id("c"), sources_record(commit_id("c"), 100)
        )
    _, candidates = evaluate(store, SETTINGS)
    return store, build_prompts(candidates, SETTINGS, TODAY)


class TestClassify:
    """Classification requests and their failures."""

    async def test_requires_a_model(self, tmp_path):
        """Classification refuses to run without a configured model."""
        store, prompts = _classified_store(tmp_path, 1)
        with pytest.raises(ValueError, match="model"):
            await classify_prompts(store, prompts, DiscoverySettings(), FakeChat())

    async def test_verdicts_carry_the_judged_commit_and_model(self, tmp_path):
        """Each verdict records what it was given for; a rerun asks nothing."""
        store, prompts = _classified_store(tmp_path, 3)
        chat = FakeChat()
        outcome = await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        assert (outcome.attempted, outcome.failed) == (3, 0)
        fingerprint, record = store.stage("classifications")["o/r000"]
        assert fingerprint == prompts[0].fingerprint
        assert record["revision"] == commit_id("c")
        assert record["model"] == "model-under-test"
        assert record["category"] == "library"
        again = await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        assert again.attempted == 0 and len(chat.requests) == 3

    async def test_one_failing_request_loses_no_other_verdict(self, tmp_path):
        """A refused prompt and an empty answer are recorded; the rest is saved."""
        store, prompts = _classified_store(tmp_path, 40)
        chat = FakeChat(
            {
                "o/r005": RuntimeError("403 moderation: prompt flagged"),
                "o/r009": None,
                "o/r011": "I will not answer in JSON.",
            }
        )
        outcome = await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        assert (outcome.attempted, outcome.failed, outcome.aborted) == (40, 3, False)
        assert len(store.stage("classifications")) == 37
        failures = store.failures("classifications")
        assert failures["o/r005"].reason == "request-failed"
        assert "moderation" in failures["o/r005"].detail
        assert failures["o/r009"].reason == "answer-invalid"
        assert failures["o/r011"].reason == "answer-invalid"
        assert len(chat.requests) == 37 + 1 + 3 + 3

    async def test_malformed_answers_are_paid_a_bounded_number_of_times(self, tmp_path):
        """A repository the model never answers properly is parked."""
        store, prompts = _classified_store(tmp_path, 1)
        chat = FakeChat({"o/r000": "not json"})
        settings = DiscoverySettings(
            min_declarations=10, model="model-under-test", max_attempts=2
        )
        prompts = build_prompts(evaluate(store, settings)[1], settings, TODAY)
        when = NOW
        for _ in range(90):
            await classify_prompts(store, prompts, settings, chat, now=when)
            when += timedelta(days=1)
        assert len(chat.requests) == 2 * 3, "two runs of three answers each"
        assert store.failures("classifications")["o/r000"].attempts == 2

    async def test_streak_of_failures_stops_requests(self, tmp_path):
        """When the service refuses everything, the stage stops asking."""
        store, prompts = _classified_store(tmp_path, 100)
        chat = FakeChat(
            {f"o/r{index:03d}": RuntimeError("401 no credit") for index in range(100)}
        )
        outcome = await classify_prompts(
            store, prompts, SETTINGS, chat, concurrency=2, abort_after=5, now=NOW
        )
        assert outcome.aborted and len(chat.requests) < 20
        assert store.failures("classifications") == {}

    async def test_changing_the_model_asks_again(self, tmp_path):
        """A verdict of another model is not current."""
        store, prompts = _classified_store(tmp_path, 2)
        chat = FakeChat()
        await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        other = DiscoverySettings(min_declarations=10, model="another-model")
        changed = build_prompts(evaluate(store, other)[1], other, TODAY)
        outcome = await classify_prompts(store, changed, other, chat, now=NOW)
        assert outcome.attempted == 2
        assert store.stage("classifications")["o/r000"][1]["model"] == "another-model"


def test_refresh_is_spread_over_days():
    """Verdicts of the same day come due on different days, fixed per repository."""
    settings = DiscoverySettings(reclassify_after_days=30, reclassify_spread_days=14)
    delays = {refresh_delay_days(f"o/r{index}", settings) for index in range(300)}
    assert delays == set(range(30, 45))
    assert refresh_delay_days("o/r1", settings) == refresh_delay_days("o/r1", settings)
    flat = DiscoverySettings(reclassify_after_days=30, reclassify_spread_days=0)
    assert refresh_delay_days("o/r1", flat) == 30


def test_is_current():
    """Verdicts expire with a new fingerprint or with age."""
    settings = DiscoverySettings(reclassify_after_days=30, reclassify_spread_days=0)
    prompt = Prompt("a/b", "stable", "volatile", "f1", "c1")
    fresh = ("f1", {"classified_at": "2026-12-10T00:00:00+00:00"})
    stale = ("f1", {"classified_at": "2026-10-01T00:00:00+00:00"})
    assert is_current(fresh, prompt, settings, NOW)
    assert not is_current(stale, prompt, settings, NOW)
    assert not is_current(("f2", fresh[1]), prompt, settings, NOW)
    assert not is_current(None, prompt, settings, NOW)
