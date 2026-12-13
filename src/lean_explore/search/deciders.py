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
import concurrent.futures
import logging
import math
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
    ``cooldown_s`` seconds. It is then half-open: exactly one call, the probe,
    is let through while every other caller is still refused. The probe's
    success closes the circuit; its failure opens it again at once for another
    cooldown.

    Every admission gets a token, and an outcome only counts if its token is
    still the current one: a call admitted before the circuit last changed
    state, or a probe that has since been replaced, reports into the void. A
    probe holds its slot for the lease the caller asks for, which should
    cover the call's own deadline; a probe that has not reported by then is
    replaced by the next caller.
    """

    def __init__(self, failures: int = 3, cooldown_s: float = 300.0):
        """Initialize a closed circuit."""
        self.failures = failures
        self.cooldown_s = cooldown_s
        self._consecutive = 0
        self._open = False
        self._open_until = 0.0
        self._generation = 0
        """Changes whenever the circuit opens, closes or admits a probe."""
        self._probe: int | None = None
        self._probe_until = 0.0
        self._lock = threading.Lock()

    def admit(self, lease_s: float = 30.0) -> int | None:
        """A token if a call may go through now, else None.

        The caller reports the call's outcome with ``record``, or ``abandon``
        if it ended without one, passing the token back.

        Args:
            lease_s: How long a probe may take before another is admitted;
                at least the call's own deadline.
        """
        with self._lock:
            if not self._open:
                return self._generation
            now = time.monotonic()
            if now < self._open_until:
                return None
            if self._probe is not None and now < self._probe_until:
                return None
            self._generation += 1
            self._probe = self._generation
            self._probe_until = now + lease_s
            return self._probe

    def record(self, token: int, success: bool) -> None:
        """Record the outcome of the call admitted with this token."""
        with self._lock:
            if self._open:
                if self._probe is None or token != self._probe:
                    return  # Not the current probe: too late to matter.
                self._probe = None
                self._generation += 1
                if success:
                    self._open = False
                    self._consecutive = 0
                else:
                    self._open_until = time.monotonic() + self.cooldown_s
                    logger.warning(
                        "Decider probe failed; circuit open for another %.0f s",
                        self.cooldown_s,
                    )
                return
            if token != self._generation:
                return  # Admitted before the circuit last opened.
            if success:
                self._consecutive = 0
                return
            self._consecutive += 1
            if self._consecutive >= self.failures:
                self._open = True
                self._open_until = time.monotonic() + self.cooldown_s
                self._consecutive = 0
                self._generation += 1
                logger.warning(
                    "Decider circuit opened for %.0f s after repeated failures",
                    self.cooldown_s,
                )

    def abandon(self, token: int) -> None:
        """Give back an admission that ended without an outcome (cancelled)."""
        with self._lock:
            if self._open and self._probe is not None and token == self._probe:
                self._probe = None


class DeciderClosed(RuntimeError):
    """A request ended, or was refused, because its decider was closed."""


class _HttpLoop:
    """One event loop in a daemon thread, owning one HTTP connection pool.

    Searches may run on many event loops (a server that starts a loop per
    request, tests, ``asyncio.run``), and an async client belongs to one. So
    requests are sent from this loop whichever loop asks: connections are
    reused across callers, cancelling the caller cancels the request, and
    there is exactly one client to close.

    One lock guards the state and the handing over of every request, so a
    request is either refused because the loop is closed or is already queued
    on the loop, ahead of the shutdown that will cancel it. A request that
    shutdown cancels fails with DeciderClosed; its caller only ever sees
    CancelledError when the caller itself was cancelled.
    """

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        """Nothing is started until the first request."""
        self._transport = transport
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: httpx.AsyncClient | None = None
        self._pid: int | None = None
        self._closed = False

    async def _send(
        self, url: str, body: dict, headers: dict[str, str], timeout: float
    ) -> object:
        """One request, on this loop, cancelled after ``timeout`` seconds."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                http2=False,
                limits=httpx.Limits(max_keepalive_connections=8),
                transport=self._transport,
            )
        client = self._client

        async def request() -> object:
            response = await client.post(
                url, json=body, headers=headers, timeout=httpx.Timeout(timeout)
            )
            response.raise_for_status()
            return response.json()

        return await asyncio.wait_for(request(), timeout)

    def _start(self, result: concurrent.futures.Future, arguments: tuple) -> None:
        """Run one request as a task of this loop, reporting into ``result``.

        ``result`` is cancelled only by the caller. So a task that ends
        cancelled while ``result`` is not was cancelled by shutdown.
        """
        task = asyncio.ensure_future(self._send(*arguments))
        loop = task.get_loop()

        def report(task: asyncio.Task) -> None:
            try:
                if task.cancelled():
                    result.set_exception(DeciderClosed("The decider was closed"))
                elif task.exception() is not None:
                    result.set_exception(task.exception())
                else:
                    result.set_result(task.result())
            except concurrent.futures.InvalidStateError:
                pass  # The caller cancelled and is no longer waiting.

        def cancelled_by_caller(result: concurrent.futures.Future) -> None:
            if result.cancelled():
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    pass  # The loop is closed, and the task with it.

        task.add_done_callback(report)
        result.add_done_callback(cancelled_by_caller)

    def _submit(self, arguments: tuple) -> concurrent.futures.Future:
        """Queue a request on the loop, or refuse it; never in between."""
        result: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._closed:
                raise DeciderClosed("The decider is closed")
            if self._loop is None or self._pid != os.getpid():
                # First use, or a forked child: the parent's thread is not here.
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever, name="lean-explore-decider", daemon=True
                )
                thread.start()
                self._loop, self._thread = loop, thread
                self._client, self._pid = None, os.getpid()
            # Queued while holding the lock: close() queues its shutdown
            # after taking the lock, so shutdown finds this request's task.
            self._loop.call_soon_threadsafe(self._start, result, arguments)
        return result

    async def post(
        self, url: str, body: dict, headers: dict[str, str], timeout: float
    ) -> object:
        """Send a request from the caller's loop; cancellation carries over.

        Raises:
            DeciderClosed: If the decider is closed, or is closed meanwhile.
        """
        result = self._submit((url, body, headers, timeout))
        # The caller's own deadline: it holds even while the background loop
        # is too busy to enforce the request's.
        return await asyncio.wait_for(asyncio.wrap_future(result), timeout)

    @property
    def started(self) -> bool:
        """Whether there is a thread to stop."""
        return self._loop is not None

    async def _shutdown(self) -> None:
        """Cancel what is in flight and close the client (on this loop)."""
        current = asyncio.current_task()
        tasks = [task for task in asyncio.all_tasks() if task is not current]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    def close(self, timeout: float = 5.0) -> None:
        """Cancel requests, close the client and stop the thread (blocking).

        Raises:
            RuntimeError: If called from the loop's own thread, which this
                waits for. Nothing is closed then.
        """
        with self._lock:
            if self._thread is threading.current_thread():
                raise RuntimeError(
                    "The decider cannot be closed from its own background "
                    "loop; call close() or aclose() from another thread or loop"
                )
            self._closed = True  # Nothing is queued after this.
            mine = self._pid == os.getpid()
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
            if not mine or loop is None or thread is None:
                return
            done = asyncio.run_coroutine_threadsafe(self._shutdown(), loop)
        try:
            done.result(timeout)
        except Exception as error:
            logger.warning("Closing the decider's client: %s", type(error).__name__)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout)
        if not loop.is_running():
            loop.close()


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
    probability of yes. Requests force zero data retention, share one HTTP
    connection pool whatever event loop the search runs on, and are cancelled
    at the settings' total timeout, with at most one quick retry. Call
    ``aclose`` (or ``close``) when done; SearchEngine.close does.
    """

    def __init__(
        self,
        settings: DeciderSettings | None = None,
        name: str = "jev",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        """Create the decider; no request is made until decide().

        Args:
            settings: Model, endpoint, timeout and key settings.
            name: Name used in logs.
            transport: HTTP transport, for tests.
        """
        self.settings = settings or DeciderSettings.from_env()
        self.name = name
        self.top_n = self.settings.top_n
        self.breaker = CircuitBreaker(
            self.settings.breaker_failures, self.settings.breaker_cooldown_s
        )
        self._http = _HttpLoop(transport)

    def available(self) -> str | None:
        """None if an API key is set, else why the decider cannot run."""
        if self.settings.api_key() is None:
            return "no API key for the decision model: set " + " or ".join(
                self.settings.key_variables
            )
        return None

    def close(self) -> None:
        """Cancel requests in flight and close the connection pool (blocking).

        Afterwards every decision fails and the search keeps its order.
        """
        self._http.close()

    async def aclose(self) -> None:
        """As ``close``, without blocking the event loop."""
        if not self._http.started:
            self._http.close()  # Nothing to wait for.
            return
        await asyncio.get_running_loop().run_in_executor(None, self._http.close)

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

    async def _post(self, body: dict, key: str, timeout: float) -> object:
        """One request, cut off after ``timeout`` seconds in total.

        The deadline cancels the request itself, so nothing keeps running
        after it. A read timeout alone would not do: it bounds the wait for
        each chunk, not the whole answer.
        """
        return await self._http.post(
            self.settings.endpoint,
            body,
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                **self.settings.extra_headers,
            },
            timeout,
        )

    @staticmethod
    def _parse(answer: object, keys: list[str]) -> tuple[list[float], float | None]:
        """Scores and cost of an answer.

        Raises:
            ValueError: If a candidate has no finite numeric score.
        """
        answers = answer.get("answers") if isinstance(answer, dict) else None
        if not isinstance(answers, dict):
            raise ValueError("no answers")
        scores = []
        for key in keys:
            entry = answers.get(key)
            value = entry.get("noul") if isinstance(entry, dict) else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("an answer without a numeric score")
            if not math.isfinite(value):
                raise ValueError("a score that is not finite")
            scores.append(float(value))
        usage = answer.get("usage") if isinstance(answer, dict) else None
        cost = usage.get("cost") if isinstance(usage, dict) else None
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            cost = None
        elif not math.isfinite(cost):
            cost = None
        return scores, None if cost is None else float(cost)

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
        # A probe keeps its slot for as long as this call can last.
        token = self.breaker.admit(lease_s=self.settings.timeout_s + 1.0)
        if token is None:
            return finish("circuit_open")
        reported = False
        try:
            body, keys = self._body(query, candidates)
            deadline = started + self.settings.timeout_s
            status = "error"
            for attempt in range(2):
                remaining = deadline - time.monotonic()
                if remaining <= 0.05 or (attempt > 0 and remaining < 0.3):
                    status = "timeout" if attempt == 0 else status
                    break
                try:
                    answer = await self._post(body, key, remaining)
                    scores, cost = self._parse(answer, keys)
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
                except Exception as error:  # Never fail a search over a decision.
                    # The type only: a message could quote the request.
                    logger.warning("decider %s: %s", self.name, type(error).__name__)
                    status = "error"
                else:
                    reported = True
                    self.breaker.record(token, True)
                    return finish("ok", scores, cost)
            reported = True
            self.breaker.record(token, False)
            return finish(status)
        finally:
            if not reported:  # Cancelled before the call had an outcome.
                self.breaker.abandon(token)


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
