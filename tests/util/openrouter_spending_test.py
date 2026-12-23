"""Tests for choosing OpenRouter hosts and limiting what a run spends."""

from types import SimpleNamespace

import pytest

from lean_explore.util.openrouter_client import OpenRouterClient
from lean_explore.util.openrouter_spending import (
    HOSTS_VARIABLE,
    LIMIT_VARIABLE,
    Spending,
    request_body,
)
from lean_explore.util.text_generation import (
    OpenRouterGenerator,
    ProviderConfigurationError,
)
from tests.extract.builders import llm_response


class PricedClient:
    """Answers every request at a fixed price."""

    def __init__(self, cost: float | None):
        """Remember the price, or that none is named."""
        self.usage = SimpleNamespace(cost=cost)
        self.requests: list[dict] = []

    async def generate(self, **request):
        """Record the request and answer it."""
        self.requests.append(request)
        response = llm_response("Answer.")
        response.usage = self.usage
        return response


async def test_requests_stop_at_the_limit(monkeypatch):
    """The request after the limit is reached is not sent."""
    monkeypatch.setenv(LIMIT_VARIABLE, "0.05")
    client = PricedClient(0.03)
    generator = OpenRouterGenerator("some/model", client=client)

    assert await generator.generate("a") == "Answer."
    assert await generator.generate("b") == "Answer."
    with pytest.raises(ProviderConfigurationError, match=r"\$0\.06 of the \$0\.05"):
        await generator.generate("c")
    assert len(client.requests) == 2


async def test_a_limit_needs_prices(monkeypatch):
    """Without a price nobody can tell when the limit is reached."""
    monkeypatch.setenv(LIMIT_VARIABLE, "5")
    generator = OpenRouterGenerator("some/model", client=PricedClient(None))

    await generator.generate("a")
    with pytest.raises(ProviderConfigurationError, match="without its price"):
        await generator.generate("b")


async def test_no_limit_by_default(monkeypatch):
    """Without the variable requests go on, priced or not."""
    monkeypatch.delenv(LIMIT_VARIABLE, raising=False)
    generator = OpenRouterGenerator("some/model", client=PricedClient(None))

    for _ in range(3):
        assert await generator.generate("a") == "Answer."


@pytest.mark.parametrize("text", ["ten", "0", "-1", "nan", "inf"])
def test_a_limit_that_is_no_amount_is_an_error(monkeypatch, text):
    """A mistyped limit must not mean that there is none."""
    monkeypatch.setenv(LIMIT_VARIABLE, text)

    with pytest.raises(ValueError, match=LIMIT_VARIABLE):
        Spending()


def test_hosts_are_named_in_the_request(monkeypatch):
    """Only the listed hosts may answer; by default any may."""
    monkeypatch.delenv(HOSTS_VARIABLE, raising=False)
    assert request_body(None) == {}

    monkeypatch.setenv(HOSTS_VARIABLE, "deepinfra, ,other")
    assert request_body("high") == {
        "reasoning": {"effort": "high"},
        "provider": {"only": ["deepinfra", "other"]},
    }


def test_time_limit_of_an_attempt(monkeypatch):
    """The time limit can be raised for a model that reasons at length."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    assert OpenRouterClient().timeout == 300

    monkeypatch.setenv("OPENROUTER_TIMEOUT", "900")
    assert OpenRouterClient().timeout == 900
