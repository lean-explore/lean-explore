"""Tests for the classification stage: isolation of failures and cached verdicts."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import httpx
import openai
import pytest

from lean_explore.extract.discovery.classify import (
    CLASSIFICATIONS,
    Prompt,
    build_prompts,
    classify_prompts,
    is_current,
    refresh_delay_days,
)
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.selection import evaluate
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SOURCES
from lean_explore.extract.discovery.storage import (
    UNUSABLE_ANSWER_STREAK,
    DiscoveryStore,
    StageError,
    StageResult,
)
from tests.extract.discovery.helpers import (
    FakeChat,
    classification_record,
    commit_id,
    probe_record,
    repository_record,
    sources_record,
)

SETTINGS = DiscoverySettings(min_declarations=10, model="model-under-test")
NOW = datetime(2026, 12, 18, 12, tzinfo=timezone.utc)
TODAY = date(2026, 12, 18)


def _classified_store(tmp_path, count: int) -> tuple[DiscoveryStore, list[Prompt]]:
    store = DiscoveryStore(tmp_path / "cache.sqlite")
    names = [f"o/r{index:03d}" for index in range(count)]
    store.save_repositories([repository_record(name) for name in names], "run")
    for name in names:
        store.save_result(
            PROBES, name, "2026-12-01T00:00:00Z", probe_record(commit_id("c"))
        )
        store.save_result(
            SOURCES, name, commit_id("c"), sources_record(commit_id("c"), 100)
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
        result = store.results(CLASSIFICATIONS)["o/r000"]
        assert result.input_key == prompts[0].fingerprint
        assert result.record == classification_record(classified_at=NOW)
        again = await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        assert again.attempted == 0 and len(chat.requests) == 3

    async def test_an_unreachable_service_is_not_held_against_anyone(self, tmp_path):
        """An outage of many runs parks no repository."""
        store, prompts = _classified_store(tmp_path, 3)
        request = httpx.Request("POST", "https://service.invalid")
        busy = openai.APIStatusError(
            "busy", response=httpx.Response(503, request=request), body=None
        )
        down = openai.APIConnectionError(request=request)
        chat = FakeChat({"o/r000": busy, "o/r001": down, "o/r002": busy})
        for day in range(SETTINGS.max_attempts + 1):
            now = NOW + timedelta(days=day)
            outcome = await classify_prompts(store, prompts, SETTINGS, chat, now=now)
            assert outcome.failed == 3
            with pytest.raises(StageError):
                outcome.check("classify", SETTINGS)
        assert store.failures("classifications") == {}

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
        assert len(store.results(CLASSIFICATIONS)) == 37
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

    async def test_a_model_that_never_answers_validly_is_paid_little(self, tmp_path):
        """A handful of invalid answers in a row stops the run, which fails."""
        store, prompts = _classified_store(tmp_path, 200)
        chat = FakeChat({prompt.key: "" for prompt in prompts})
        outcome = await classify_prompts(
            store, prompts, SETTINGS, chat, concurrency=2, now=NOW
        )
        assert outcome.aborted and outcome.failed == outcome.attempted
        # Three answers for each of five repositories, and one still in flight.
        assert len(chat.requests) <= 3 * (UNUSABLE_ANSWER_STREAK + 1)
        with pytest.raises(StageError, match="unusable"):
            outcome.check("classify", SETTINGS)

    @pytest.mark.parametrize(
        "change", [{"model": "another-model"}, {"max_answer_tokens": 4000}]
    )
    async def test_corrected_settings_are_tried_at_once(self, tmp_path, change):
        """After invalid answers, another model or answer limit waits for nothing."""
        store, prompts = _classified_store(tmp_path, 4)
        bad = FakeChat({prompt.key: "" for prompt in prompts})
        await classify_prompts(store, prompts, SETTINGS, bad, now=NOW)
        same = await classify_prompts(store, prompts, SETTINGS, FakeChat(), now=NOW)
        assert same.attempted == 0, "nothing changed, so the backoff holds"
        corrected = replace(SETTINGS, **change)
        prompts = build_prompts(evaluate(store, corrected)[1], corrected, TODAY)
        outcome = await classify_prompts(store, prompts, corrected, FakeChat(), now=NOW)
        assert (outcome.attempted, outcome.failed) == (4, 0)

    async def test_a_higher_answer_limit_keeps_the_verdicts(self, tmp_path):
        """A verdict does not depend on the limit, so none is paid for again."""
        store, prompts = _classified_store(tmp_path, 3)
        await classify_prompts(store, prompts, SETTINGS, FakeChat(), now=NOW)
        higher = replace(SETTINGS, max_answer_tokens=4000)
        prompts = build_prompts(evaluate(store, higher)[1], higher, TODAY)
        again = await classify_prompts(store, prompts, higher, FakeChat(), now=NOW)
        assert again.attempted == 0

    async def test_limit_counts_only_what_is_due(self, tmp_path):
        """Each run with a limit goes on where the last one stopped."""
        store, prompts = _classified_store(tmp_path, 5)
        sent = []
        for _ in range(4):
            chat = FakeChat()
            await classify_prompts(store, prompts, SETTINGS, chat, limit=2, now=NOW)
            sent.append(len(chat.requests))
        assert sent == [2, 2, 1, 0]

    async def test_account_refusals_are_not_held_against_repositories(self, tmp_path):
        """Without credit nothing is recorded, however few repositories are due."""
        store, prompts = _classified_store(tmp_path, 2)
        response = httpx.Response(402, request=httpx.Request("POST", "https://x"))
        refusal = openai.APIStatusError("no credit", response=response, body=None)
        chat = FakeChat({prompt.key: refusal for prompt in prompts})
        outcome = await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        with pytest.raises(StageError):
            outcome.check("classify", SETTINGS)
        assert store.failures("classifications") == {}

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
        failures = store.failures("classifications").values()
        assert failures and all(failure.attempts == 0 for failure in failures)

    async def test_changing_the_model_asks_again(self, tmp_path):
        """A verdict of another model is not current."""
        store, prompts = _classified_store(tmp_path, 2)
        chat = FakeChat()
        await classify_prompts(store, prompts, SETTINGS, chat, now=NOW)
        other = DiscoverySettings(min_declarations=10, model="another-model")
        changed = build_prompts(evaluate(store, other)[1], other, TODAY)
        outcome = await classify_prompts(store, changed, other, chat, now=NOW)
        assert outcome.attempted == 2
        assert store.results(CLASSIFICATIONS)["o/r000"].record.model == "another-model"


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
    prompt = Prompt("a/b", "stable", "volatile", "f1", "c1", 300)
    recent = classification_record(classified_at=NOW - timedelta(days=8))
    old = classification_record(classified_at=NOW - timedelta(days=78))
    fresh, stale = StageResult("f1", recent), StageResult("f1", old)
    assert is_current(fresh, prompt, settings, NOW)
    assert not is_current(stale, prompt, settings, NOW)
    assert not is_current(StageResult("f2", recent), prompt, settings, NOW)
    assert not is_current(None, prompt, settings, NOW)
