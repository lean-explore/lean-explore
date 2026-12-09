"""Deciders: decision models that reorder the first results of a search.

A decider sees the query and the first few ranked declarations and returns a
score for each. It never decides alone: when it fails, times out or is
switched off, the search keeps the order it had. Any model that satisfies the
``Decider`` protocol can be plugged in; ``OpenRouterDecider`` calls decision
models through OpenRouter's decision endpoint, with Jev as the default.

Requests always ask OpenRouter for zero data retention (``provider.zdr``): the
search text is sent only to endpoints that keep nothing.
"""

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import httpx

from lean_explore.models import Declaration

logger = logging.getLogger(__name__)

JEV_INSTRUCTIONS = (
    "`query` was typed into a search engine for Lean 4 libraries (Mathlib, the "
    "Lean core library, Batteries and other packages). `candidates` are the "
    "retrieved declarations, each given as its name, then its Lean statement, "
    "then an informal description. The query may be a declaration name "
    "(possibly partial or misspelt), a natural-language description, a Lean "
    "statement or pattern, a few keywords, a proof goal that the declaration "
    "should close, or a question. Is candidate {key} what the query is looking "
    "for?"
)
JEV_CRITERIA = {
    "true": (
        "The declaration is what the query describes, names, states or asks "
        "for, or it directly answers the query."
    ),
    "false": (
        "The declaration is a different one, even if it is on the same topic or "
        "has a similar name."
    ),
}


@dataclass
class Decision:
    """A decider's answer for one search.

    ``scores`` is None when the decider gave no usable answer; the search then
    keeps its order. ``status`` is "ok", "error", "timeout", "circuit_open",
    "no_key" or "skipped".
    """

    scores: list[float] | None
    status: str
    latency_ms: float = 0.0
    cost: float | None = None


@runtime_checkable
class Decider(Protocol):
    """A model that scores the first results of a search."""

    name: str
    top_n: int

    def available(self) -> str | None:
        """Why the decider cannot run (e.g. no API key), or None if it can."""
        ...

    async def decide(self, query: str, candidates: list[Declaration]) -> Decision:
        """Score each candidate for the query; never raises."""
        ...


def decision_document(declaration: Declaration) -> str:
    """Text a decider sees for a declaration: name, statement, description."""
    source = declaration.source_text or ""
    cut = source.find(":=")
    statement = (source if cut < 0 else source[:cut]).strip()[:800]
    informal = (declaration.informalization or "")[:600]
    return f"{declaration.name}\n{statement}\n{informal}"


class CircuitBreaker:
    """Stops calling a failing service for a while.

    After ``failures`` consecutive failures the circuit opens for
    ``cooldown_s`` seconds; then one call is let through, and its success
    closes the circuit again.
    """

    def __init__(self, failures: int = 3, cooldown_s: float = 300.0):
        """Initialize a closed circuit."""
        self.failures = failures
        self.cooldown_s = cooldown_s
        self._consecutive = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        """Whether a call may go through now."""
        with self._lock:
            return time.monotonic() >= self._open_until

    def record(self, success: bool) -> None:
        """Record the outcome of a call."""
        with self._lock:
            if success:
                self._consecutive = 0
                self._open_until = 0.0
                return
            self._consecutive += 1
            if self._consecutive >= self.failures:
                self._open_until = time.monotonic() + self.cooldown_s
                self._consecutive = 0
                logger.warning(
                    "Decider circuit opened for %.0f s after repeated failures",
                    self.cooldown_s,
                )


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


@dataclass
class DeciderSettings:
    """Settings of an OpenRouter decision model."""

    model: str = "jev-1.14"
    endpoint: str = "https://openrouter.ai/api/v1/systemone"
    timeout_s: float = 2.0
    """Total time allowed for the decision, retry included."""
    top_n: int = 20
    """Number of first results the decider reorders."""
    key_variables: tuple[str, ...] = ("JEV_OPENROUTER_API_KEY", "OPENROUTER_API_KEY")
    """Environment variables searched for the API key, in order."""
    breaker_failures: int = 3
    breaker_cooldown_s: float = 300.0
    extra_headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "DeciderSettings":
        """Defaults, overridden by LEAN_EXPLORE_JEV_{MODEL,ENDPOINT,TIMEOUT,TOP_N}."""
        defaults = cls()
        return cls(
            model=_env("LEAN_EXPLORE_JEV_MODEL", defaults.model),
            endpoint=_env("LEAN_EXPLORE_JEV_ENDPOINT", defaults.endpoint),
            timeout_s=float(_env("LEAN_EXPLORE_JEV_TIMEOUT", str(defaults.timeout_s))),
            top_n=int(_env("LEAN_EXPLORE_JEV_TOP_N", str(defaults.top_n))),
        )

    def api_key(self) -> str | None:
        """The first API key set among key_variables."""
        for variable in self.key_variables:
            value = os.getenv(variable)
            if value and value.strip():
                return value.strip()
        return None


class OpenRouterDecider:
    """A listwise decision model reached through OpenRouter (Jev by default).

    Each candidate gets one yes/no ("noul") question; the score is the model's
    probability of yes. Requests force zero data retention, use one shared
    HTTP connection pool, and are cut off at the settings' total timeout with
    at most one quick retry.
    """

    def __init__(self, settings: DeciderSettings | None = None, name: str = "jev"):
        """Create the decider; no request is made until decide()."""
        self.settings = settings or DeciderSettings.from_env()
        self.name = name
        self.top_n = self.settings.top_n
        self.breaker = CircuitBreaker(
            self.settings.breaker_failures, self.settings.breaker_cooldown_s
        )
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()

    def available(self) -> str | None:
        """None if an API key is set, else why the decider cannot run."""
        if self.settings.api_key() is None:
            return "no API key for the decision model: set " + " or ".join(
                self.settings.key_variables
            )
        return None

    def _http(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(
                    http2=False, limits=httpx.Limits(max_keepalive_connections=8)
                )
            return self._client

    def _body(
        self, query: str, candidates: list[Declaration]
    ) -> tuple[dict, list[str]]:
        keys = [f"c{i:02d}" for i in range(len(candidates))]
        body = {
            "model": self.settings.model,
            "state": {
                "query": query,
                "candidates": {
                    key: decision_document(declaration)
                    for key, declaration in zip(keys, candidates)
                },
            },
            "questions": {
                key: {
                    "type": "noul",
                    "instructions": JEV_INSTRUCTIONS.format(key=key),
                    "criteria": JEV_CRITERIA,
                }
                for key in keys
            },
            "provider": {"zdr": True},
        }
        return body, keys

    def _post(self, body: dict, key: str, timeout: float) -> dict:
        response = self._http().post(
            self.settings.endpoint,
            json=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                **self.settings.extra_headers,
            },
            timeout=httpx.Timeout(timeout),
        )
        response.raise_for_status()
        return response.json()

    async def decide(self, query: str, candidates: list[Declaration]) -> Decision:
        """Score the candidates; on any failure return a Decision without scores."""
        started = time.monotonic()

        def finish(status: str, scores=None, cost=None) -> Decision:
            decision = Decision(
                scores=scores,
                status=status,
                latency_ms=(time.monotonic() - started) * 1000,
                cost=cost,
            )
            logger.info(
                "decider %s: status=%s latency_ms=%.0f candidates=%d cost=%s",
                self.name,
                decision.status,
                decision.latency_ms,
                len(candidates),
                "n/a" if cost is None else f"{cost:.6f}",
            )
            return decision

        if not candidates:
            return Decision(scores=[], status="skipped")
        key = self.settings.api_key()
        if key is None:
            return finish("no_key")
        if not self.breaker.allow():
            return finish("circuit_open")
        body, keys = self._body(query, candidates)
        deadline = started + self.settings.timeout_s
        status = "error"
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0.05 or (attempt > 0 and remaining < 0.3):
                status = "timeout" if attempt == 0 else status
                break
            try:
                answer = await asyncio.wait_for(
                    asyncio.to_thread(self._post, body, key, remaining), remaining
                )
                scores = [float(answer["answers"][k]["noul"]) for k in keys]
                cost = (answer.get("usage") or {}).get("cost")
                self.breaker.record(True)
                return finish("ok", scores, cost)
            except (asyncio.TimeoutError, httpx.TimeoutException):
                status = "timeout"
                break
            except httpx.HTTPStatusError as error:
                status = f"http_{error.response.status_code}"
                retryable = error.response.status_code in (408, 429) or (
                    error.response.status_code >= 500
                )
                if not retryable:
                    break
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                status = "error"
        self.breaker.record(False)
        return finish(status)


def make_decider(name: str) -> Decider:
    """The decider registered under a name.

    Args:
        name: "jev" for Jev through OpenRouter.

    Raises:
        ValueError: For an unknown decider.
    """
    if name == "jev":
        return OpenRouterDecider(DeciderSettings.from_env(), name="jev")
    raise ValueError(f"Unknown decider {name!r}")
