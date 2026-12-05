"""OpenRouter API wrapper using OpenAI SDK types.

Provides a client class that wraps OpenRouter's API and returns OpenAI SDK-compatible
types for easy integration.
"""

import os
import re

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

_REJECTED_STATUSES = frozenset({400, 401, 402, 403, 404})
"""Responses that the same request will get again: a malformed request, a
bad credential, no credits, a blocked prompt, a model that does not exist."""

_MODEL_REJECTED = re.compile(
    r"not a valid model|model\b.{0,80}\b(?:not found|does not exist)"
    r"|no endpoints found|unsupported value|not supported",
    re.IGNORECASE,
)


def is_rejection(error: BaseException) -> bool:
    """Whether the API refused a request in a way that will repeat.

    Args:
        error: What a request raised.

    Returns:
        True for a response that sending the same request again would get
        again. Such an error is raised at once instead of being retried.
    """
    return (
        isinstance(error, openai.APIStatusError)
        and error.status_code in _REJECTED_STATUSES
    )


def rejects_every_request(error: BaseException) -> bool:
    """Whether a rejection is about the account or the model, not one prompt.

    Args:
        error: What a request raised.

    Returns:
        True for a bad credential (401), exhausted credits (402), and a model
        or setting that does not exist (404, or 400 saying so). A blocked
        prompt (403) or another malformed request (400) concerns that request
        only.
    """
    if not is_rejection(error):
        return False
    assert isinstance(error, openai.APIStatusError)
    if error.status_code in (401, 402, 404):
        return True
    return error.status_code == 400 and bool(_MODEL_REJECTED.search(str(error)))


class OpenRouterClient:
    """Client for interacting with OpenRouter API using OpenAI SDK types."""

    def __init__(self):
        """Initialize OpenRouter client.

        Reads API key from OPENROUTER_API_KEY environment variable.
        """
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(lambda error: not is_rejection(error)),
    )
    async def generate(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs,
    ) -> ChatCompletion:
        """Generate a chat completion using OpenRouter.

        Args:
            model: Model name (e.g., "anthropic/claude-3.5-sonnet")
            messages: List of message dicts with "role" and "content"
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional parameters to pass to the API

        Returns:
            ChatCompletion object from OpenAI SDK
        """
        return await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
