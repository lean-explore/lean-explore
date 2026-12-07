"""A stand-in for the chat-completions SDK client that answers from a script.

The responses and errors have the shapes the benchmark reads: a response
with ``model_dump``, ``usage``, ``choices``, ``model`` and ``provider``, and
errors with a ``status_code`` and a ``response`` whose headers may carry
``Retry-After``.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


@dataclass
class Response:
    """A chat completion as OpenRouter returns it."""

    body: dict[str, Any]

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        """The response body."""
        return self.body

    @property
    def usage(self) -> dict[str, Any]:
        """Token usage and cost."""
        return dict(self.body["usage"])

    @property
    def choices(self) -> list[Any]:
        """The answers, each with a message and a finish reason."""
        return [
            SimpleNamespace(
                finish_reason=choice["finish_reason"],
                message=SimpleNamespace(content=choice["message"]["content"]),
            )
            for choice in self.body["choices"]
        ]

    @property
    def model(self) -> str:
        """The model that answered."""
        return str(self.body["model"])

    @property
    def provider(self) -> str | None:
        """The upstream provider that served the request."""
        return self.body.get("provider")


def completion(
    text: str,
    provider: str | None = "DeepSeek",
    completion_tokens: int = 40,
    reasoning_tokens: int = 30,
    cost: float | None = 0.001,
) -> Response:
    """A chat completion with usage and the provider that served it."""
    body: dict[str, Any] = {
        "id": "gen-test",
        "model": "test/model",
        "choices": [
            {"finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "cost": cost,
        },
    }
    if provider is not None:
        body["provider"] = provider
    return Response(body)


class StatusError(Exception):
    """An HTTP error status, shaped like the SDK's."""

    def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
        """Create the error."""
        super().__init__(f"status {status}")
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


class APIConnectionError(Exception):
    """A dropped connection, named as the SDK names it."""


def status_error(status: int, headers: dict[str, str] | None = None) -> Exception:
    """An HTTP error status with optional headers."""
    return StatusError(status, headers)


@dataclass
class ScriptedCompletions:
    """``chat.completions`` that returns or raises the scripted outcomes."""

    outcomes: list[object]
    requests: list[dict[str, Any]] = field(default_factory=list)

    async def create(self, **request: Any) -> Response:
        """Record the request and play the next outcome."""
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, Response)
        return outcome


class ScriptedClient:
    """An async client whose only endpoint is scripted."""

    def __init__(self, outcomes: Sequence[object]) -> None:
        """Create the client."""
        self.completions = ScriptedCompletions(list(outcomes))
        self.chat = self
