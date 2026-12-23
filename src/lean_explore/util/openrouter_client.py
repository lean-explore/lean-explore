"""OpenRouter API wrapper using OpenAI SDK types.

Provides a client class that wraps OpenRouter's API and returns OpenAI SDK-compatible
types for easy integration.
"""

import asyncio
import logging
import os
import re

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from tenacity import (
    RetryCallState,
    before_sleep_log,
    retry,
    retry_if_exception,
    wait_exponential,
    wait_random_exponential,
)

logger = logging.getLogger(__name__)

_REJECTED_STATUSES = frozenset({400, 401, 402, 403, 404})
"""Responses that the same request will get again: a malformed request, a
bad credential, no credits, a blocked prompt, a model that does not exist."""

_MODEL_REJECTED = re.compile(
    r"not a valid model|model\b.{0,80}\b(?:not found|does not exist)"
    r"|no endpoints found|unsupported value|not supported",
    re.IGNORECASE,
)

_ACCOUNT_REFUSED = re.compile(
    r"region|country|allowlist|allow list|data policy|privacy"
    r"|provider.{0,40}(?:restrict|ignored|disabled)|key.{0,40}(?:disabled|limit)"
    r"|(?:key|account|organi[sz]ation)\b.{0,60}not allowed",
    re.IGNORECASE,
)
"""What a 403 says when it refuses the account, not the prompt."""

_PROMPT_REFUSED = re.compile(
    r"content.?policy|moderation|guardrail|flagged|\bprompt\b", re.IGNORECASE
)


def is_rejection(error: BaseException) -> bool:
    """Whether the API refused a request in a way that will repeat.

    Args:
        error: What a request raised.

    Returns:
        True for a response that sending the same request again would get
        again. Such an error is raised at once instead of being retried.
    """
    if not isinstance(error, openai.APIStatusError):
        return False
    if error.status_code not in _REJECTED_STATUSES:
        return False
    # A 402 for the budget of requests in flight clears as they settle.
    return not (error.status_code == 402 and _is_passing_limit(error))


def _is_passing_limit(error: openai.APIStatusError) -> bool:
    """Whether a spending-limit response says to try again."""
    return "retry-after" in error.response.headers or "in_flight" in _limit_source(
        error
    )


def _limit_source(error: openai.APIStatusError) -> str:
    """Name the budget that a response says is used up, if it names one.

    OpenRouter reports it in ``error.metadata.limit_source``. Only that field
    is read: the text of a refusal may quote the prompt, which can say
    anything.
    """
    body = error.body if isinstance(error.body, dict) else {}
    inner = body.get("error")
    metadata = (inner if isinstance(inner, dict) else body).get("metadata")
    source = metadata.get("limit_source") if isinstance(metadata, dict) else None
    return source if isinstance(source, str) else ""


def _details(error: openai.APIStatusError) -> str:
    """The error's message and body as one text to search."""
    return f"{error} {error.body}"


def rejects_every_request(error: BaseException) -> bool:
    """Whether a rejection is about the account or the model, not one prompt.

    Args:
        error: What a request raised.

    Returns:
        True for a bad credential (401), exhausted credits (402), a model or
        setting that does not exist (404, or 400 saying so), and an account
        that may not use the model at all (403 naming a region, a provider
        restriction or a data policy). A blocked prompt (other 403) or
        another malformed request (400) concerns that request only.
    """
    if not is_rejection(error):
        return False
    assert isinstance(error, openai.APIStatusError)
    if error.status_code in (401, 402, 404):
        return True
    details = _details(error)
    if error.status_code == 403:
        # An exhausted budget blocks every request until it resets. Otherwise
        # a refusal that names the prompt or its content is about that prompt.
        if _limit_source(error):
            return True
        return not _PROMPT_REFUSED.search(details) and bool(
            _ACCOUNT_REFUSED.search(details)
        )
    return bool(_MODEL_REJECTED.search(details))


_OVERLOADED_STATUSES = frozenset({429, 500, 502, 503, 504, 529})
"""Statuses with which a service says it cannot take the request just now."""

_ATTEMPTS = 3
_OVERLOADED_ATTEMPTS = 8
"""A busy service is asked again more often, and after longer waits."""


def is_overload(error: BaseException | None) -> bool:
    """Say whether a failure means the service was busy or out of reach.

    Args:
        error: What a request raised.

    Returns:
        True for a status that reports overload and for a request that got
        no answer at all or none in time; False for a rejection.
    """
    if error is None or is_rejection(error):
        return False
    if isinstance(error, openai.APIStatusError):
        return error.status_code in _OVERLOADED_STATUSES
    return isinstance(error, (openai.APIConnectionError, asyncio.TimeoutError))


def _give_up(state: RetryCallState) -> bool:
    """Stop asking again once a request has had its attempts."""
    error = state.outcome.exception() if state.outcome else None
    limit = _OVERLOADED_ATTEMPTS if is_overload(error) else _ATTEMPTS
    return state.attempt_number >= limit


_SHORT_WAIT = wait_exponential(multiplier=1, min=2, max=10)
_LONG_WAIT = wait_random_exponential(multiplier=2, max=60)


_LONGEST_REQUESTED_WAIT = 120.0
"""Longest wait that a ``Retry-After`` header is followed for, in seconds."""


def _requested_wait(error: BaseException | None) -> float:
    """Return the seconds a response asked to wait before the next request."""
    if not isinstance(error, openai.APIStatusError):
        return 0.0
    try:
        seconds = float(error.response.headers.get("retry-after", ""))
    except ValueError:
        return 0.0
    return min(max(seconds, 0.0), _LONGEST_REQUESTED_WAIT)


def _wait(state: RetryCallState) -> float:
    """Wait longer, and not in step with other requests, for a busy service.

    A service that says how long to wait is not asked again sooner.
    """
    error = state.outcome.exception() if state.outcome else None
    planned = (_LONG_WAIT if is_overload(error) else _SHORT_WAIT)(state)
    return max(planned, _requested_wait(error))


_REQUEST_TIMEOUT_SECONDS = 300.0
"""Longest one attempt may take from start to finish, unless
``OPENROUTER_TIMEOUT`` says otherwise.

A service that stalls is asked again. The limit is on the whole attempt: an
answer that keeps arriving in pieces would otherwise never run out of time.
"""

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
"""Address of the API when ``OPENROUTER_BASE_URL`` is not set."""


class OpenRouterClient:
    """Client for interacting with OpenRouter API using OpenAI SDK types."""

    def __init__(self) -> None:
        """Initialize OpenRouter client.

        Reads the API key from the ``OPENROUTER_API_KEY`` environment
        variable. ``OPENROUTER_BASE_URL`` names another service that speaks
        the same OpenAI-compatible API, with its own key and model names.
        ``OPENROUTER_TIMEOUT`` is the time in seconds that one attempt may
        take, for a model that reasons at length.
        """
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        self.timeout = float(
            os.getenv("OPENROUTER_TIMEOUT") or _REQUEST_TIMEOUT_SECONDS
        )
        self.client = AsyncOpenAI(
            base_url=os.getenv("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL,
            api_key=api_key,
            timeout=self.timeout,
            # ``generate`` asks again itself; the SDK doing so as well would
            # multiply the attempts.
            max_retries=0,
        )

    @retry(
        stop=_give_up,
        wait=_wait,
        retry=retry_if_exception(lambda error: not is_rejection(error)),
        # A provider may charge for the lost attempt, so it must not go unseen.
        before_sleep=before_sleep_log(logger, logging.WARNING),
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
        return await asyncio.wait_for(
            self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            ),
            self.timeout,
        )
