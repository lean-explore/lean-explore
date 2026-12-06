"""Unusable answers and failed attempts are retried within their bounds."""

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from benchmarks.informalizer_v4.calls import JournaledGenerator, Pricing
from benchmarks.informalizer_v4.config import ModelSettings, Price
from benchmarks.informalizer_v4.journal import CallJournal, Ledger
from benchmarks.informalizer_v4.providers import record
from benchmarks.informalizer_v4.tokens import character_counter
from benchmarks.informalizer_v4.verdicts import is_verdict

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
        attempts_per_call=attempts,
        max_attempts_per_prompt=limit,
    )
    ledger = Ledger({"grading:x": 10.0}, 10.0)
    pricing = Pricing(Price(input=1.0, output=1.0), settings, character_counter())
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
