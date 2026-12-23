"""Tests for the OpenRouter client module.

These tests verify the OpenRouterClient class for interacting with the
OpenRouter API using OpenAI SDK types.
"""

import asyncio
import logging
import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

from lean_explore.util.openrouter_client import (
    OpenRouterClient,
    is_overload,
    is_rejection,
    rejects_every_request,
)


class TestOpenRouterClientInit:
    """Tests for OpenRouterClient initialization."""

    def test_init_requires_api_key(self):
        """Test that initialization fails without API key."""
        # Ensure no API key is set
        with patch.dict(os.environ, {}, clear=True):
            if "OPENROUTER_API_KEY" in os.environ:
                del os.environ["OPENROUTER_API_KEY"]

            with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
                OpenRouterClient()

    def test_init_with_another_service(self):
        """The address of the API can be set to a compatible service."""
        environment = {
            "OPENROUTER_API_KEY": "test-key",
            "OPENROUTER_BASE_URL": "https://api.example.com/v1",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch(
                "lean_explore.util.openrouter_client.AsyncOpenAI"
            ) as mock_openai:
                OpenRouterClient()

                mock_openai.assert_called_once_with(
                    base_url="https://api.example.com/v1",
                    api_key="test-key",
                    timeout=300.0,
                    max_retries=0,
                )

    def test_init_with_api_key(self):
        """Test successful initialization with API key."""
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}, clear=True):
            with patch(
                "lean_explore.util.openrouter_client.AsyncOpenAI"
            ) as mock_openai:
                client = OpenRouterClient()

                mock_openai.assert_called_once_with(
                    base_url="https://openrouter.ai/api/v1",
                    api_key="test-key",
                    timeout=300.0,
                    max_retries=0,
                )
                assert client.client is not None


class TestOpenRouterClientGenerate:
    """Tests for OpenRouterClient.generate method."""

    @pytest.fixture
    def mock_client(self):
        """Create a mock OpenRouter client."""
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            with patch(
                "lean_explore.util.openrouter_client.AsyncOpenAI"
            ) as mock_openai:
                mock_async_client = MagicMock()
                mock_openai.return_value = mock_async_client

                # Mock the chat completions
                mock_completion = MagicMock()
                mock_completion.choices = [
                    MagicMock(message=MagicMock(content="Generated response"))
                ]
                mock_async_client.chat.completions.create = AsyncMock(
                    return_value=mock_completion
                )

                yield OpenRouterClient()

    async def test_generate_basic(self, mock_client):
        """Test basic generation call."""
        messages = [{"role": "user", "content": "Hello"}]

        response = await mock_client.generate(
            model="test-model",
            messages=messages,
        )

        assert response is not None
        mock_client.client.chat.completions.create.assert_called_once()

    async def test_generate_with_parameters(self, mock_client):
        """Test generation with custom parameters."""
        messages = [{"role": "user", "content": "Hello"}]

        await mock_client.generate(
            model="anthropic/claude-3.5-sonnet",
            messages=messages,
            temperature=0.5,
            max_tokens=100,
        )

        call_kwargs = mock_client.client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "anthropic/claude-3.5-sonnet"
        assert call_kwargs["temperature"] == 0.5
        assert call_kwargs["max_tokens"] == 100

    async def test_generate_default_temperature(self, mock_client):
        """Test that default temperature is 0.7."""
        messages = [{"role": "user", "content": "Hello"}]

        await mock_client.generate(
            model="test-model",
            messages=messages,
        )

        call_kwargs = mock_client.client.chat.completions.create.call_args[1]
        assert call_kwargs["temperature"] == 0.7


class TestOpenRouterClientIntegration:
    """Integration tests that call actual API."""

    @pytest.mark.external
    async def test_generate_real_api(self):
        """Test generation with real OpenRouter API."""
        # Skip if no API key
        if not os.getenv("OPENROUTER_API_KEY"):
            pytest.skip("OPENROUTER_API_KEY not set")

        client = OpenRouterClient()

        response = await client.generate(
            model="openai/gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
            max_tokens=10,
        )

        assert response is not None
        assert len(response.choices) > 0
        assert "hello" in response.choices[0].message.content.lower()


class TestRejections:
    """Tests for responses that the same request would get again."""

    @staticmethod
    def _error(status: int, message: str = "no"):
        response = httpx.Response(status, request=httpx.Request("POST", "https://x"))
        return openai.APIStatusError(message, response=response, body=None)

    @pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
    async def test_rejection_is_not_retried(self, status):
        """A refused request is sent once."""
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "key"}):
            client = OpenRouterClient()
        create = AsyncMock(side_effect=self._error(status))
        client.client = MagicMock()
        client.client.chat.completions.create = create

        with pytest.raises(openai.APIStatusError):
            await client.generate(model="m", messages=[])

        assert create.await_count == 1

    @pytest.mark.parametrize(("status", "attempts"), [(503, 8), (429, 8), (418, 3)])
    async def test_busy_service_is_asked_again_more_often(
        self, status, attempts, monkeypatch
    ):
        """An overloaded service gets more attempts than another failure."""
        monkeypatch.setattr(OpenRouterClient.generate.retry, "sleep", AsyncMock())
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "key"}):
            client = OpenRouterClient()
        create = AsyncMock(side_effect=self._error(status))
        client.client = MagicMock()
        client.client.chat.completions.create = create

        with pytest.raises(Exception):  # noqa: B017 - tenacity wraps the error
            await client.generate(model="m", messages=[])

        assert create.await_count == attempts

    @pytest.mark.parametrize(("status", "requests"), [(503, 8), (418, 3), (401, 1)])
    async def test_requests_on_the_wire(self, status, requests, monkeypatch, caplog):
        """Each attempt is one HTTP request: the SDK adds none of its own."""
        monkeypatch.setattr(OpenRouterClient.generate.retry, "sleep", AsyncMock())
        caplog.set_level(logging.WARNING, logger="lean_explore.util.openrouter_client")
        seen = []

        def answer(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(status, json={"error": {"message": "no"}})

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "key"}):
            client = OpenRouterClient()
        client.client = client.client.with_options(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer))
        )

        with pytest.raises(Exception):  # noqa: B017 - tenacity wraps the error
            await client.generate(model="m", messages=[])

        assert len(seen) == requests
        resends = [r for r in caplog.records if "Retrying" in r.getMessage()]
        assert len(resends) == requests - 1, "each resend is logged"

    async def test_attempt_that_never_finishes_is_given_up(self, monkeypatch):
        """An attempt is cut off at the time limit, however it is stalling."""
        from lean_explore.util import openrouter_client

        monkeypatch.setattr(OpenRouterClient.generate.retry, "sleep", AsyncMock())
        monkeypatch.setattr(openrouter_client, "_REQUEST_TIMEOUT_SECONDS", 0.01)
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "key"}):
            client = OpenRouterClient()
        calls = 0

        async def stall(**kwargs):
            nonlocal calls
            calls += 1
            await asyncio.sleep(30)

        client.client = MagicMock()
        client.client.chat.completions.create = stall

        with pytest.raises(Exception):  # noqa: B017 - tenacity wraps the error
            await client.generate(model="m", messages=[])

        assert calls == 8
        assert is_overload(asyncio.TimeoutError())

    @pytest.mark.parametrize(
        ("header", "least"), [("60", 60.0), ("9999", 120.0), ("soon", 0.0), (None, 0.0)]
    )
    async def test_requested_wait_is_followed(self, header, least, monkeypatch):
        """A service that says how long to wait is not asked again sooner."""
        sleep = AsyncMock()
        monkeypatch.setattr(OpenRouterClient.generate.retry, "sleep", sleep)
        headers = {"retry-after": header} if header else {}
        calls = 0

        def answer(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(429, headers=headers, json={"error": {}})
            return httpx.Response(
                200,
                json={
                    "id": "x",
                    "choices": [],
                    "created": 0,
                    "model": "m",
                    "object": "chat.completion",
                },
            )

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "key"}):
            client = OpenRouterClient()
        client.client = client.client.with_options(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer))
        )

        await client.generate(model="m", messages=[])

        waited = sleep.await_args.args[0]
        assert waited >= least
        assert waited <= max(least, 60.0)

    def test_what_counts_as_a_busy_service(self):
        """Overload statuses and unanswered requests; not rejections."""
        assert is_overload(self._error(503))
        assert is_overload(self._error(429))
        assert is_overload(
            openai.APIConnectionError(request=httpx.Request("POST", "https://x"))
        )
        assert not is_overload(self._error(401))
        assert not is_overload(self._error(418))
        assert not is_overload(None)

    def test_which_rejections_concern_every_request(self):
        """The credential, the credits and the model; not one prompt."""
        assert rejects_every_request(self._error(401))
        assert rejects_every_request(self._error(402))
        assert rejects_every_request(self._error(404))
        assert rejects_every_request(self._error(400, "x is not a valid model ID"))
        assert not rejects_every_request(self._error(400, "prompt too long"))
        assert not rejects_every_request(self._error(403))
        assert not rejects_every_request(self._error(500))
        assert not is_rejection(TimeoutError())

    def test_spending_limit_for_requests_in_flight_is_retried(self):
        """A 402 that says to come back is not a rejection."""
        request = httpx.Request("POST", "https://x")
        waiting = httpx.Response(402, request=request, headers={"Retry-After": "2"})
        body = {"metadata": {"limit_source": "openrouter_in_flight_budget"}}
        plain = httpx.Response(402, request=request)

        assert not is_rejection(
            openai.APIStatusError("no", response=waiting, body=None)
        )
        assert not is_rejection(openai.APIStatusError("no", response=plain, body=body))

    def test_refused_prompt_concerns_that_prompt(self):
        """A content-policy 403 is about one prompt."""
        refused = self._error(403, "This prompt is not allowed by the content policy")

        assert not rejects_every_request(refused)
        blocked = self._error(
            403,
            "This prompt was blocked by the content policy: "
            "you are not allowed to use this content.",
        )
        assert not rejects_every_request(blocked)

    def test_exhausted_budget_ends_the_run(self):
        """A guardrail budget that is used up blocks every request."""
        request = httpx.Request("POST", "https://x")
        body = {"metadata": {"limit_source": "workspace_default_key"}}
        error = openai.APIStatusError(
            "Guardrail budget exceeded",
            response=httpx.Response(403, request=request),
            body=body,
        )

        assert rejects_every_request(error)
        nested = openai.APIStatusError(
            "no",
            response=httpx.Response(403, request=request),
            body={"error": {"metadata": {"limit_source": "api_key"}}},
        )
        assert rejects_every_request(nested)

    def test_refusal_that_quotes_the_word_budget(self):
        """What a refusal quotes from the prompt decides nothing."""
        request = httpx.Request("POST", "https://x")
        body = {"metadata": {"flagged_input": "our budget", "label": "Budget"}}
        error = openai.APIStatusError(
            "Input was flagged by moderation",
            response=httpx.Response(403, request=request),
            body=body,
        )

        assert not rejects_every_request(error)
        assert not rejects_every_request(
            self._error(403, "Filter: Confidential Budget")
        )

    def test_refused_account_ends_the_run(self):
        """A 403 about the account concerns every request."""
        assert rejects_every_request(
            self._error(403, "Model is not available in your region")
        )
        assert rejects_every_request(
            self._error(403, "No allowed providers: data policy")
        )
        assert rejects_every_request(
            self._error(403, "This API key is not allowed to access this model")
        )
