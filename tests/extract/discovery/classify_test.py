"""Tests for the classification prompt, the answer validator and the retry."""

import json
from datetime import date
from types import SimpleNamespace

import pytest

from lean_explore.extract.discovery.classify import (
    AnswerError,
    Verdict,
    build_messages,
    classify_messages,
    describe_repository,
    estimate_cost,
    fingerprint,
    parse_answer,
    should_index,
    system_prompt,
)
from lean_explore.extract.discovery.settings import DiscoverySettings, Prices

VALID = {
    "category": "library",
    "area": "number-theory",
    "quality": 4,
    "index": True,
    "reason": "Documented lemmas on p-adic valuations, maintained against Mathlib.",
}


def _answer(**overrides) -> str:
    return json.dumps({**VALID, **overrides})


class TestParseAnswer:
    """The answer validator."""

    def test_valid(self):
        """A well-formed answer becomes a verdict."""
        assert parse_answer(_answer()) == Verdict(**VALID)

    def test_code_fence_and_label_spelling(self):
        """Fences are stripped and labels are normalised."""
        text = "```json\n" + _answer(category="Library", area="number theory") + "\n```"
        verdict = parse_answer(text)
        assert (verdict.category, verdict.area) == ("library", "number-theory")

    def test_reason_is_one_line_and_bounded(self):
        """The reason is collapsed to one line and truncated."""
        verdict = parse_answer(_answer(reason="first\nsecond " + "x" * 400))
        assert "\n" not in verdict.reason
        assert len(verdict.reason) == 300

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("not json", "not valid JSON"),
            ("[1, 2]", "must be a JSON object"),
            (json.dumps({"category": "library"}), "missing keys"),
            (_answer(quality="4"), "quality must be an integer"),
            (_answer(quality=True), "quality must be an integer"),
            (_answer(quality=0), "between 1 and 5"),
            (_answer(quality=6), "between 1 and 5"),
            (_answer(index="yes"), "index must be true or false"),
            (_answer(reason="  "), "reason must be a non-empty string"),
            (_answer(category="tutorial"), "category must be one of"),
            (_answer(area=3), "area must be a string"),
        ],
    )
    def test_invalid(self, text, message):
        """Each malformed answer is rejected with a specific message."""
        with pytest.raises(AnswerError, match=message):
            parse_answer(text)


class TestShouldIndex:
    """The selection rule applied to verdicts."""

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            ({}, True),
            ({"index": False}, False),
            ({"quality": 2}, False),
            ({"category": "course"}, False),
            ({"category": "software"}, True),
        ],
    )
    def test_rule(self, overrides, expected):
        """Index flag, quality and category must all allow indexing."""
        verdict = Verdict(**{**VALID, **overrides})
        assert should_index(verdict, DiscoverySettings()) is expected


class FakeChat:
    """Return queued answers and record the conversations sent."""

    def __init__(self, answers: list[str]):
        """Queue the answers to return, in order."""
        self.answers = answers
        self.conversations: list[list] = []

    async def generate(self, model, messages, **kwargs):
        """Return the next answer as a chat completion."""
        self.conversations.append(list(messages))
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20)
        message = SimpleNamespace(content=self.answers.pop(0))
        return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])


class TestClassifyMessages:
    """The retry on malformed answers."""

    async def test_retry_after_malformed_answer(self):
        """A malformed answer is sent back with the error, then accepted."""
        chat = FakeChat(["Sure! Here it is.", _answer()])
        messages = build_messages("Repository: a/b", "Stars: 1")
        verdict, usage = await classify_messages(chat, "model-under-test", messages)
        assert verdict.category == "library"
        assert usage == {"prompt_tokens": 200, "completion_tokens": 40, "attempts": 2}
        retry = chat.conversations[1]
        assert retry[-2] == {"role": "assistant", "content": "Sure! Here it is."}
        assert "not valid JSON" in retry[-1]["content"]

    async def test_gives_up_after_max_attempts(self):
        """Every malformed answer leads to an error after the last attempt."""
        chat = FakeChat(["{}", "{}"])
        with pytest.raises(AnswerError, match="missing keys"):
            await classify_messages(chat, "model-under-test", [], max_attempts=2)


class TestPrompt:
    """Prompt contents, fingerprints and cost estimates."""

    record = {
        "full_name": "someone/Project",
        "description": "Lemmas about primes",
        "topics": ["lean4", "mathlib"],
        "licence": "MIT",
        "stars": 7,
        "forks": 1,
        "created_at": "2025-01-02T00:00:00Z",
        "pushed_at": "2026-12-01T00:00:00Z",
        "archived": False,
    }
    probe = {
        "toolchain": "leanprover/lean4:v4.20.0",
        "mathlib": {"rev": "abc", "input_rev": "v4.20.0"},
        "readme": "A library about primes.",
    }
    sources = {
        "lean_files": 3,
        "declarations": 40,
        "theorems": 30,
        "sorries": 2,
        "documented": 5,
        "samples": ["theorem foo : 1 + 1 = 2", "def bar : Nat"],
    }

    def _describe(self, **record_overrides):
        record = {**self.record, **record_overrides}
        return describe_repository(
            record, self.probe, self.sources, DiscoverySettings(), date(2026, 12, 15)
        )

    def test_contents(self):
        """Metadata, README and statements are in the stable part."""
        stable, volatile = self._describe()
        assert "Repository: someone/Project" in stable
        assert "Mathlib: v4.20.0" in stable
        assert "- theorem foo : 1 + 1 = 2" in stable
        assert "A library about primes." in stable
        assert "last push 14 days ago" in volatile

    def test_fingerprint_ignores_stars(self):
        """Stars and push dates do not change the fingerprint."""
        stable, _ = self._describe()
        starred, volatile = self._describe(stars=500, pushed_at="2026-12-14T00:00:00Z")
        assert fingerprint(stable) == fingerprint(starred)
        assert "Stars: 500" in volatile
        changed, _ = self._describe(description="Something else")
        assert fingerprint(changed) != fingerprint(stable)

    def test_no_mathlib(self):
        """A project without Mathlib says so."""
        probe = {**self.probe, "mathlib": None}
        stable, _ = describe_repository(
            self.record, probe, self.sources, DiscoverySettings(), date(2026, 12, 15)
        )
        assert "Mathlib: not a dependency" in stable

    def test_estimate_cost(self):
        """Cached instructions, user tokens and answers are priced separately."""
        prices = Prices(input=1.0, output=2.0, cached_input=0.1, batch_input=0.5)
        settings = DiscoverySettings(
            prices=prices, characters_per_token=1.0, expected_output_tokens=10
        )
        system = len(system_prompt())
        estimate = estimate_cost(["a" * 100, "b" * 300], settings)
        assert estimate.requests == 2
        assert estimate.user_tokens == 400
        assert estimate.output_tokens == 20
        expected = ((system + 400) * 1.0 + system * 0.1 + 20 * 2.0) / 1e6
        assert estimate.standard_dollars == pytest.approx(expected, abs=1e-4)
        batch = (2 * system + 400) * 0.5 / 1e6
        assert estimate.batch_dollars == pytest.approx(batch, abs=1e-4)
        assert estimate_cost([], settings).standard_dollars == 0.0
