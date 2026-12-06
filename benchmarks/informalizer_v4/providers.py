"""Providers that record what each call returned and what it used.

Generation goes through production's text generators, so prompts, provider
options and answer handling are exactly the pipeline's. Two additions record
the raw response and token usage, which production discards:

- ``RecordingOpenRouterClient`` is passed to production's
  ``OpenRouterGenerator`` as its client. It sends the same request with usage
  accounting on, the role's provider pin and output cap, and without the
  SDK's hidden retries, so every attempt is journaled. A response from any
  provider but the pinned one stops the run.
- ``UsageCodexServer`` extends production's ``CodexAppServerGenerator`` to
  keep the token-usage notifications of each turn.

Both write into the record of the call in progress, held in ``CURRENT_CALL``
by the journaling wrapper. ``FakeGenerator`` and ``FakeGrader`` answer offline
for dry runs and tests.
"""

import asyncio
import email.utils
import json
import re
import time
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from benchmarks.informalizer_v4.common import sha256_text
from benchmarks.informalizer_v4.config import ModelSettings
from benchmarks.informalizer_v4.plan import SpendApproval, authorize
from lean_explore.util.codex_app_server import CodexAppServerGenerator, _Turn
from lean_explore.util.openrouter_client import OpenRouterClient
from lean_explore.util.text_generation import (
    OpenRouterGenerator,
    ProviderConfigurationError,
    TextGenerator,
)

CURRENT_CALL: ContextVar[dict[str, Any] | None] = ContextVar(
    "informalizer_benchmark_call", default=None
)
"""Record of the call in progress, filled in by the provider."""

_NAME_LINE = re.compile(r"^(?:### )?Declaration name: (.+)$", re.MULTILINE)

TRANSIENT_STATUSES = frozenset({408, 409, 425, 429})
"""Statuses below 500 that clear when the same request is sent later."""

_SERVER_TROUBLE = re.compile(
    r"\b5\d\d\b|temporar|unavailable|time[d ]? ?out|rate.?limit|overloaded"
    r"|connection|stopped",
    re.IGNORECASE,
)
"""What a Codex failure says when the request may succeed later."""


def transient_reason(error: BaseException) -> str | None:
    """Say why a failed attempt may succeed later, or None if it will not.

    Rate limits (429), server errors (5xx), timeouts and dropped connections
    are transient. A 402 that asks to retry, as when the budget of requests
    in flight is used up, is transient too. Every other failure is not.
    The SDK's errors are recognized by their status code and class names,
    so any client with the same error shapes is classified alike.
    """
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        if status in TRANSIENT_STATUSES or status >= 500:
            return f"status {status}"
        if status == 402 and retry_after_seconds(error) is not None:
            return "status 402 with retry-after"
        return None
    names = {kind.__name__ for kind in type(error).__mro__}
    if names & {"APITimeoutError", "TimeoutException"} or isinstance(
        error, asyncio.TimeoutError | TimeoutError
    ):
        return "timeout"
    if names & {"APIConnectionError", "TransportError"} or isinstance(
        error, ConnectionError
    ):
        return "connection"
    return None


def retry_after_seconds(error: BaseException) -> float | None:
    """Seconds a response's ``Retry-After`` header asks to wait, if it has one."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    milliseconds = headers.get("retry-after-ms")
    if milliseconds is not None:
        try:
            return max(0.0, float(milliseconds) / 1000)
        except ValueError:
            pass
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        moment = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, moment.timestamp() - time.time())


def record(**values: Any) -> None:
    """Add values to the record of the call in progress, if there is one."""
    current = CURRENT_CALL.get()
    if current is not None:
        current.update(values)


def requested_names(prompt: str) -> list[str]:
    """Return the declaration names an informalization prompt asks for."""
    return [name.strip() for name in _NAME_LINE.findall(prompt)]


def openrouter_usage(usage: Any) -> dict[str, Any] | None:
    """Normalize an OpenRouter usage object to plain token counts and cost."""
    data = usage.model_dump() if hasattr(usage, "model_dump") else usage
    if not isinstance(data, dict):
        return None
    prompt_details = data.get("prompt_tokens_details") or {}
    completion_details = data.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": data.get("prompt_tokens"),
        "completion_tokens": data.get("completion_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
        "cached_tokens": prompt_details.get("cached_tokens"),
        "reported_cost": data.get("cost"),
    }


def codex_usage(params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a Codex token-usage notification to plain token counts.

    The notification carries the thread's cumulative usage under ``total``
    and the latest increment under ``last``. Only the turn's final
    notification is kept, and a turn can make several model calls, so
    ``last`` may cover only the final one; each prompt has a thread of its
    own, so ``total`` is the prompt's whole usage and is preferred. Unknown
    shapes give None and the raw notification is kept.
    """
    if not isinstance(params, dict):
        return None
    usage = params.get("tokenUsage") or params.get("token_usage") or params
    if not isinstance(usage, dict):
        return None
    turn = usage.get("total") or usage.get("last") or usage
    if not isinstance(turn, dict):
        return None

    def read(*keys: str) -> Any:
        return next((turn[key] for key in keys if key in turn), None)

    prompt = read("inputTokens", "input_tokens")
    if prompt is None:
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": read("outputTokens", "output_tokens"),
        "reasoning_tokens": read("reasoningOutputTokens", "reasoning_output_tokens"),
        "cached_tokens": read("cachedInputTokens", "cached_input_tokens"),
        "reported_cost": None,
    }


class RecordingOpenRouterClient:
    """The client production's ``OpenRouterGenerator`` sends requests with."""

    def __init__(self, settings: ModelSettings, raw_client: Any | None = None) -> None:
        """Create the client.

        Args:
            settings: The role's settings: temperature, cap and provider pin.
            raw_client: An async chat-completions client, as the SDK that
                production uses provides; by default production's
                ``OpenRouterClient`` builds one when the first request is sent.
        """
        self.settings = settings
        self._raw = raw_client

    def _client(self) -> Any:
        """Return the SDK client, without its own retries."""
        if self._raw is None:
            self._raw = OpenRouterClient().client.with_options(max_retries=0)
        return self._raw

    def request(
        self,
        model: str,
        messages: Any,
        temperature: float,
        max_tokens: int | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build the request production would send, with the benchmark's options."""
        extra = dict(kwargs.pop("extra_body", None) or {})
        extra["usage"] = {"include": True}
        if self.settings.provider_pin:
            extra["provider"] = {
                "only": [self.settings.provider_pin],
                "allow_fallbacks": False,
                "require_parameters": True,
            }
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "extra_body": extra,
        }
        request.update(kwargs)
        if self.settings.temperature is not None:
            request["temperature"] = temperature
        caps = [cap for cap in (self.settings.output_cap, max_tokens) if cap]
        if caps:
            request["max_tokens"] = min(caps)
        return request

    async def generate(
        self,
        model: str,
        messages: Any,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Send one chat completion and record its response and usage.

        Raises:
            ProviderMismatch: If the settings pin a provider and the response
                names another or none; its usage is recorded first.
        """
        request = self.request(model, messages, temperature, max_tokens, **kwargs)
        response = await self._client().chat.completions.create(**request)
        choice = response.choices[0] if response.choices else None
        served = getattr(response, "provider", None)
        record(
            raw=response.model_dump(mode="json"),
            usage=openrouter_usage(response.usage),
            served_model=getattr(response, "model", None),
            served_provider=served,
            finish_reason=getattr(choice, "finish_reason", None),
        )
        expected = self.settings.provider_name or self.settings.provider_pin
        if expected and _plain(served) != _plain(expected.split("/")[0]):
            raise ProviderMismatch(
                f"{model}: the response names provider {served!r}, not "
                f"{expected!r}; its answer is discarded and the run stops"
            )
        return response


class ProviderMismatch(ProviderConfigurationError):
    """A response came from a provider other than the pinned one."""


def _plain(name: object) -> str:
    """A provider name without case or punctuation, for comparison."""
    return re.sub(r"[^a-z0-9]", "", name.lower()) if isinstance(name, str) else ""


class UsageCodexServer(CodexAppServerGenerator):
    """Production's Codex app-server generator, keeping each turn's usage."""

    def __init__(self, model: str, reasoning_effort: str | None = None) -> None:
        """Create the generator; see ``CodexAppServerGenerator``."""
        super().__init__(model, reasoning_effort)
        self._usage: dict[int, dict[str, Any]] = {}

    def _notify(self, turn: _Turn, method: str, params: dict[str, Any]) -> None:  # type: ignore[override]
        """Keep token-usage notifications, then handle the message as before."""
        if "usage" in method.lower():
            self._usage[id(turn)] = params
        CodexAppServerGenerator._notify(turn, method, params)

    async def _answer(self, prompt: str) -> _Turn:
        """Run one prompt and record the usage its turn reported.

        Production answers a timeout or a stopped server with no text; the
        record says the failure was transient, so the attempt is retried
        after a pause and does not count against the prompt's limit.
        """
        try:
            turn = await super()._answer(prompt)
        except asyncio.TimeoutError:
            record(transient="timeout")
            raise
        except (OSError, RuntimeError) as error:
            if _SERVER_TROUBLE.search(str(error)):
                record(transient=str(error)[:200])
            raise
        raw = self._usage.pop(id(turn), None)
        record(
            raw={"usage_notification": raw},
            usage=codex_usage(raw),
            served_model=self.model,
        )
        answered = isinstance(turn.text, str) and turn.text.strip()
        if not answered and _SERVER_TROUBLE.search(turn.failure):
            record(transient=turn.failure[:200])
        return turn


def canned_description(name: str) -> str:
    """A fixed description for offline runs."""
    return f"**Offline answer.** Placeholder description of the declaration `{name}`."


class FakeGenerator:
    """Answer informalization prompts offline with canned descriptions."""

    def __init__(
        self,
        counter: Callable[[str], int],
        describe: Callable[[str], str] = canned_description,
        drop_every: int = 0,
    ) -> None:
        """Create the generator.

        Args:
            counter: Token counter for the recorded usage.
            describe: Description returned for each name.
            drop_every: Leave the last name out of every n-th grouped answer,
                to exercise production's retry of missing names; 0 never.
        """
        self.counter = counter
        self.describe = describe
        self.drop_every = drop_every
        self.calls = 0

    async def generate(self, prompt: str) -> str | None:
        """Answer one prompt in the format production asks for."""
        self.calls += 1
        names = requested_names(prompt)
        if len(names) > 1:
            if self.drop_every and self.calls % self.drop_every == 0:
                names = names[:-1]
            text = json.dumps({name: self.describe(name) for name in names})
        else:
            text = self.describe(names[0]) if names else ""
        _fake_usage(self.counter, prompt, text)
        return text


def _fake_usage(counter: Callable[[str], int], prompt: str, text: str) -> None:
    """Record token counts for an offline answer."""
    usage = {
        "prompt_tokens": counter(prompt),
        "completion_tokens": counter(text),
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "reported_cost": 0.0,
    }
    record(raw={"offline": True}, usage=usage, served_model="fake")


class FakeGrader:
    """Answer grading prompts offline with deterministic verdicts."""

    def __init__(
        self, counter: Callable[[str], int], verdict: Callable[[str], str] | None = None
    ) -> None:
        """Create the grader; ``verdict`` maps a prompt to a verdict word."""
        self.counter = counter
        self.verdict = verdict or self._spread

    @staticmethod
    def _spread(prompt: str) -> str:
        """Faithful for most prompts, a few of each other verdict."""
        bucket = int(sha256_text(prompt)[:4], 16) % 100
        return "wrong" if bucket < 3 else "incomplete" if bucket < 10 else "faithful"

    async def generate(self, prompt: str) -> str | None:
        """Return a verdict object in the format the grading prompts ask for."""
        verdict = self.verdict(prompt)
        issues = (
            []
            if verdict == "faithful"
            else [
                {"category": "other", "location": "", "explanation": "offline verdict"}
            ]
        )
        text = json.dumps({"verdict": verdict, "issues": issues, "summary": "offline"})
        _fake_usage(self.counter, prompt, text)
        return text


def build_generator(
    settings: ModelSettings,
    counter: Callable[[str], int],
    account: str,
    approval: SpendApproval | None,
    grading: bool = False,
) -> TextGenerator:
    """Create the production generator a role's settings select.

    Args:
        settings: The role's settings.
        counter: Token counter, used by the offline provider.
        account: Ledger account the role's calls are charged to.
        approval: What the paid command proved; None for offline runs.
        grading: Whether the role grades; selects the offline grader.

    Returns:
        A generator; constructing one for a paid provider sends nothing.

    Raises:
        RefusedToSpend: If a paid provider is asked for without every guard
            holding (see ``authorize``).
    """
    authorize(settings, account, approval)
    if settings.provider == "fake":
        return FakeGrader(counter) if grading else FakeGenerator(counter)
    if settings.provider == "codex-server":
        return UsageCodexServer(settings.model, settings.reasoning_effort)
    return OpenRouterGenerator(
        settings.model,
        settings.reasoning_effort,
        temperature=settings.temperature if settings.temperature is not None else 0.0,
        client=RecordingOpenRouterClient(settings),  # type: ignore[arg-type]
    )
