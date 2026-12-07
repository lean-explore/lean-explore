"""Unusable answers and failed attempts are retried within their bounds."""

import asyncio
import json
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from benchmarks.informalizer_v4.calls import Backoff, JournaledGenerator, Pricing
from benchmarks.informalizer_v4.config import ModelSettings, Price
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.providers import (
    CURRENT_CALL,
    RecordingOpenRouterClient,
    UsageCodexServer,
    codex_usage,
    record,
    transient_reason,
)
from benchmarks.informalizer_v4.tests.openrouter_fakes import (
    APIConnectionError,
    ScriptedClient,
    completion,
    status_error,
)
from benchmarks.informalizer_v4.verdicts import is_verdict
from lean_explore.util.codex_app_server import CodexAppServerGenerator
from lean_explore.util.text_generation import OpenRouterGenerator

VALID = json.dumps({"verdict": "faithful", "issues": [], "summary": "s"})


class Scripted:
    """A provider that returns the given answers in turn, each costing a cent."""

    def __init__(self, answers: Sequence[str | None]) -> None:
        """Create the provider."""
        self.answers = list(answers)
        self.calls = 0

    async def generate(self, prompt: str) -> str | None:
        """Return the next answer."""
        self.calls += 1
        record(
            usage={"prompt_tokens": 1, "completion_tokens": 1, "reported_cost": 0.01}
        )
        return self.answers.pop(0)


def grader(
    directory: Path, inner: Scripted, attempts: int, limit: int
) -> tuple[JournaledGenerator, Ledger]:
    """A journaled grading stage around a scripted provider."""
    settings = ModelSettings(
        label="grader",
        provider="fake",
        model="m",
        price="p",
        output_cap=10_000,
        attempts_per_call=attempts,
        max_attempts_per_prompt=limit,
    )
    ledger = Ledger({"grading:x": 10.0}, 10.0)
    pricing = Pricing(Price(input=1.0, output=1.0), settings)
    generator = JournaledGenerator(
        inner, CallJournal(directory), ledger, "grading:x", pricing, valid=is_verdict
    )
    return generator, ledger


def test_a_malformed_grader_answer_is_retried_and_charged(tmp_path: Path) -> None:
    """Each unusable answer is journaled and paid; the next attempt is kept."""
    inner = Scripted(["no verdict here", '{"verdict": "mostly"}', VALID])
    generator, ledger = grader(tmp_path, inner, attempts=3, limit=4)
    assert asyncio.run(generator.generate("p", key="first:x:0")) == VALID
    assert inner.calls == 3
    assert ledger.committed["grading:x"] == pytest.approx(0.03)
    usable = [finish["usable"] for _, finish in CallJournal(tmp_path).calls() if finish]
    assert usable == [False, False, True]


def test_a_resumed_run_retries_until_the_cross_run_limit(tmp_path: Path) -> None:
    """Malformed answers from an earlier run are not replayed as answers."""
    first, _ = grader(tmp_path, Scripted(["junk", "junk"]), attempts=2, limit=3)
    assert asyncio.run(first.generate("p", key="first:x:0")) is None
    resumed_inner = Scripted([VALID])
    resumed, _ = grader(tmp_path, resumed_inner, attempts=2, limit=3)
    assert asyncio.run(resumed.generate("p", key="first:x:0")) == VALID
    assert resumed_inner.calls == 1
    replay, _ = grader(tmp_path, Scripted([]), attempts=2, limit=3)
    assert asyncio.run(replay.generate("p", key="first:x:0")) == VALID
    exhausted, _ = grader(tmp_path / "other", Scripted(["junk"] * 5), 5, limit=3)
    assert asyncio.run(exhausted.generate("p", key="first:y:0")) is None
    assert CallJournal(tmp_path / "other").attempts("first:y:0") == 3


def openrouter(
    directory: Path,
    outcomes: Sequence[object],
    attempts: int = 1,
    limit: int = 1,
    transient_retries: int = 6,
) -> tuple[JournaledGenerator, list[float]]:
    """A journaled OpenRouter generator over a scripted SDK client."""
    settings = ModelSettings(
        label="arm",
        provider="openrouter",
        model="test/model",
        provider_pin="deepseek",
        price="p",
        output_cap=10_000,
        attempts_per_call=attempts,
        max_attempts_per_prompt=limit,
        transient_retries=transient_retries,
    )
    inner = OpenRouterGenerator(
        "test/model",
        "high",
        client=RecordingOpenRouterClient(settings, ScriptedClient(outcomes)),  # type: ignore[arg-type]
    )
    pauses: list[float] = []

    async def pause(seconds: float) -> None:
        pauses.append(seconds)

    pricing = Pricing(Price(input=1.0, output=1.0), settings)
    generator = JournaledGenerator(
        inner,
        CallJournal(directory),
        Ledger({"arm": 10.0}, 10.0),
        "arm",
        pricing,
        sleep=pause,
        rng=random.Random(0),
    )
    return generator, pauses


def test_transient_failures_back_off_and_do_not_use_up_attempts(
    tmp_path: Path,
) -> None:
    """429, 5xx and a dropped connection are retried; Retry-After is honoured."""
    outcomes = [
        status_error(429, {"retry-after": "30"}),
        status_error(503),
        dropped_connection(),
        completion("an answer"),
    ]
    generator, pauses = openrouter(tmp_path, outcomes, attempts=1, limit=1)
    assert asyncio.run(generator.generate("Declaration name: a\n")) == "an answer"
    assert pauses[0] >= 30 and 2 <= pauses[1] <= 4 and 4 <= pauses[2] <= 8
    finishes = [finish for _, finish in CallJournal(tmp_path).calls() if finish]
    reasons = [finish["transient"] for finish in finishes]
    assert reasons == ["status 429", "status 503", "connection", None]
    assert all(finish["cost_source"] == "reservation" for finish in finishes[:3])


def test_a_resumed_run_retries_a_prompt_that_failed_transiently(
    tmp_path: Path,
) -> None:
    """Transient failures are charged but never count against the prompt."""
    failing = [status_error(502), status_error(502)]
    generator, _ = openrouter(tmp_path, failing, limit=1, transient_retries=1)
    assert asyncio.run(generator.generate("Declaration name: a\n")) is None
    journal = CallJournal(tmp_path)
    key = next(start["key"] for start, _ in journal.calls())
    assert journal.attempts(key) == 2 and journal.counted_attempts(key) == 0
    assert journal.charged() > 0
    resumed, _ = openrouter(tmp_path, [completion("late answer")], limit=1)
    assert asyncio.run(resumed.generate("Declaration name: a\n")) == "late answer"
    refused, _ = openrouter(tmp_path / "x", [status_error(400)], limit=1)
    assert asyncio.run(refused.generate("Declaration name: b\n")) is None
    refusals = CallJournal(tmp_path / "x")
    (start, _), *_ = refusals.calls()
    assert refusals.counted_attempts(start["key"]) == 1


def dropped_connection() -> Exception:
    """The SDK's exception for a connection reset."""
    return APIConnectionError("connection reset")


def test_backoff_doubles_with_jitter_up_to_its_caps() -> None:
    """Waits double from the base, stay in their upper half, and are capped."""
    backoff, rng = Backoff(), random.Random(1)
    for failures, (low, high) in {
        1: (1, 2),
        2: (2, 4),
        6: (30, 60),
        9: (30, 60),
    }.items():
        assert low <= backoff.delay(failures, None, rng) <= high
    assert backoff.delay(1, 90.0, rng) == 90.0
    assert backoff.delay(1, 10_000.0, rng) == backoff.retry_after_cap_seconds


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (status_error(429), "status 429"),
        (status_error(500), "status 500"),
        (status_error(402, {"retry-after": "5"}), "status 402 with retry-after"),
        (status_error(402), None),
        (status_error(400), None),
        (status_error(401), None),
        (TimeoutError(), "timeout"),
        (ConnectionResetError(), "connection"),
        (ValueError("bad"), None),
    ],
)
def test_transient_failures_are_told_apart(
    error: Exception, reason: str | None
) -> None:
    """Only failures that the same request may not meet again are transient."""
    assert transient_reason(error) == reason


def test_a_codex_timeout_is_recorded_as_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production answers a timed-out turn with no text; the record keeps why."""

    async def time_out(self: object, prompt: str) -> None:
        raise asyncio.TimeoutError

    monkeypatch.setattr("shutil.which", lambda program: f"/bin/{program}")
    monkeypatch.setattr(CodexAppServerGenerator, "_answer", time_out)
    server = UsageCodexServer("test-model", "low")
    details: dict[str, object] = {}
    token = CURRENT_CALL.set(details)
    try:
        with pytest.raises(asyncio.TimeoutError):
            asyncio.run(server._answer("prompt"))
    finally:
        CURRENT_CALL.reset(token)
    assert details["transient"] == "timeout"


def test_codex_usage_prefers_the_thread_total() -> None:
    """The last increment may miss earlier model calls of the same turn."""
    notification = {
        "tokenUsage": {
            "total": {"inputTokens": 900, "outputTokens": 300},
            "last": {"inputTokens": 400, "outputTokens": 100},
        }
    }
    usage = codex_usage(notification)
    assert usage is not None
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (900, 300)
    only_last = codex_usage({"tokenUsage": {"last": {"input_tokens": 5}}})
    assert only_last is not None and only_last["prompt_tokens"] == 5
    assert codex_usage({"tokenUsage": {"total": {"unknown": 1}}}) is None
