"""Tests for the Jev decider's requests, answers and closing."""

import asyncio
import json
import logging
import threading
import time

import httpx
import pytest

from lean_explore.search.deciders import (
    DeciderSettings,
    OpenRouterDecider,
)
from tests.search.style_fixtures import (  # noqa: F401  (autouse fixtures)
    _clean_environment,
    _tree_model_source,
)
from tests.search.style_helpers import (
    CountingTransport,
    _answer,
    _declaration,
)


class TestOpenRouterDecider:
    """The Jev decider's requests, answers and failures."""

    async def test_request_and_scores(self, jev):
        """One listwise request with zero data retention; one score each."""
        import json

        decider = jev(_answer)
        decision = await decider.decide(
            "x equals x", [_declaration(1), _declaration(2)]
        )

        assert decision.status == "ok"
        assert decision.scores == [1.0, 0.5]
        assert decision.cost == 0.0002
        (request,) = decider.requests
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test-key"
        assert str(request.url) == "https://openrouter.ai/api/v1/systemone"
        assert body["model"] == "jev-1.14"
        assert body["provider"] == {"zdr": True}
        assert body["state"]["query"] == "x equals x"
        assert set(body["state"]["candidates"]) == {"c00", "c01"}
        assert body["questions"]["c01"]["type"] == "noul"
        assert "c01" in body["questions"]["c01"]["instructions"]
        assert "Lean 4" in body["questions"]["c01"]["instructions"]

    async def test_retries_once_on_server_error(self, jev):
        """A 5xx is retried once."""
        responses = iter([httpx.Response(502), None])

        def handler(request):
            response = next(responses)
            return response if response is not None else _answer(request)

        decider = jev(handler)
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "ok" and len(decider.requests) == 2

    async def test_client_error_is_not_retried(self, jev):
        """A 4xx other than 408 and 429 fails at once."""
        decider = jev(lambda request: httpx.Response(400))
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.scores is None and decision.status == "http_400"
        assert len(decider.requests) == 1

    async def test_timeout(self, jev):
        """A slow answer is abandoned at the total timeout."""

        async def slow(request):
            await asyncio.sleep(0.5)
            return _answer(request)

        decider = jev(slow, timeout_s=0.2)
        started = time.monotonic()
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "timeout" and decision.scores is None
        assert time.monotonic() - started < 0.45

    async def test_timeout_stops_the_request(self, jev):
        """At the deadline the request itself is cancelled, not just left."""
        state = {"cancelled": False, "finished": False}

        async def slow(request):
            try:
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            state["finished"] = True
            return _answer(request)

        decider = jev(slow, timeout_s=0.1)
        decision = await decider.decide("q", [_declaration(1)])
        await asyncio.sleep(0.05)

        assert decision.status == "timeout"
        assert state == {"cancelled": True, "finished": False}
        await asyncio.sleep(0.6)
        assert not state["finished"]

    async def test_slow_stream_is_cut_at_the_total_deadline(self, jev):
        """An answer that keeps trickling in still ends at the deadline.

        Each chunk arrives well within any per-read timeout; only a deadline
        on the whole request stops it.
        """
        state = {"chunks": 0, "closed": False}

        class Trickle(httpx.AsyncByteStream):
            async def __aiter__(self):
                while True:
                    state["chunks"] += 1
                    yield b" "
                    await asyncio.sleep(0.02)

            async def aclose(self):
                state["closed"] = True

        decider = jev(
            lambda request: httpx.Response(200, stream=Trickle()), timeout_s=0.2
        )
        started = time.monotonic()
        decision = await decider.decide("q", [_declaration(1)])
        elapsed = time.monotonic() - started
        chunks = state["chunks"]
        await asyncio.sleep(0.2)

        assert decision.status == "timeout" and elapsed < 0.45
        assert state["closed"] and state["chunks"] == chunks

    async def test_cancelling_a_decision_cancels_the_request(self, jev):
        """A cancelled search leaves no request behind and no stuck probe."""
        state = {"cancelled": False}

        async def slow(request):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        decider = jev(slow, timeout_s=2.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(0.05)
        assert state["cancelled"] and decider.breaker.admit() is not None

    @pytest.mark.parametrize(
        "payload",
        [
            {"answers": {"c00": {"noul": 0.7}}, "usage": ["bad"]},
            {"answers": {"c00": {"noul": 0.7}}, "usage": {"cost": "free"}},
            {"answers": {"c00": {"noul": 0.7}}, "usage": {"cost": float("inf")}},
            {"answers": {"c00": {"noul": 0.7}}},
        ],
    )
    async def test_odd_usage_does_not_lose_the_scores(self, jev, payload):
        """Usage of an unexpected shape costs the cost figure, not the answer."""
        text = json.dumps(payload).replace("Infinity", "1e999")
        decider = jev(lambda request: httpx.Response(200, content=text))

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "ok" and decision.scores == [0.7]
        assert decision.cost is None

    @pytest.mark.parametrize(
        "payload",
        [
            ["not", "an", "object"],
            {"answers": ["c00"]},
            {"answers": {"c00": 0.7}},
            {"answers": {"c00": {"noul": "high"}}},
            {"answers": {"c00": {"noul": True}}},
            {"answers": {"c00": {"noul": None}}},
            {"answers": {"c00": {"noul": 1e999}}},
        ],
    )
    async def test_answers_of_the_wrong_shape(self, jev, payload):
        """Any answer without a finite number per candidate is an error."""
        text = json.dumps(payload).replace("Infinity", "1e999")
        decider = jev(lambda request: httpx.Response(200, content=text))

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "error" and decision.scores is None

    async def test_unexpected_exception_is_an_error(self, jev, caplog):
        """An exception of no expected kind still yields a Decision."""

        def explode(request):
            raise RuntimeError("secret query words")

        decider = jev(explode)
        with caplog.at_level(logging.DEBUG):
            decision = await decider.decide("secret query words", [_declaration(1)])

        assert decision.status == "error" and decision.scores is None
        assert "RuntimeError" in caplog.text and "secret" not in caplog.text

    def test_event_loops_come_and_go_with_one_client(self, monkeypatch):
        """Many asyncio.run lifecycles share one client, closed exactly once."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        transport = CountingTransport()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        before = threading.active_count()

        statuses = [
            asyncio.run(decider.decide("q", [_declaration(1)])).status for _ in range(5)
        ]

        assert statuses == ["ok"] * 5 and transport.requests == 5
        assert transport.threads == {"lean-explore-decider"}
        assert threading.active_count() == before + 1 and transport.closes == 0
        decider.close()
        assert transport.closes == 1 and threading.active_count() == before
        decider.close()
        assert transport.closes == 1

    async def test_aclose_closes_the_client_and_ends_decisions(self, monkeypatch):
        """After aclose the client is closed and decisions keep the order."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        transport = CountingTransport()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"

        await decider.aclose()
        after = await decider.decide("q", [_declaration(1)])

        assert transport.closes == 1 and transport.requests == 1
        assert after.status == "error" and after.scores is None

    async def test_close_cancels_requests_in_flight(self, jev):
        """Closing while a request is out cancels it and returns promptly."""
        state = {"cancelled": False}

        async def slow(request):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        decider = jev(slow, timeout_s=3.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        started = time.monotonic()
        await decider.aclose()
        decision = await task

        assert state["cancelled"] and time.monotonic() - started < 1.0
        assert decision.scores is None

    async def test_cancelling_the_caller_after_close_still_cancels(
        self, jev, monkeypatch
    ):
        """A caller's own cancellation is never taken for shutdown.

        Also once the decider is closed, and without asking the task whether
        it is being cancelled, which only Python 3.11 and later can answer
        (the built-in Task cannot be made to forget it, so the source is
        checked instead).
        """
        import inspect

        from lean_explore.search import deciders

        assert ".cancelling" not in inspect.getsource(deciders)
        assert '"cancelling"' not in inspect.getsource(deciders)

        async def slow(request):
            await asyncio.sleep(5)

        decider = jev(slow, timeout_s=3.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        decider._http._closed = True  # As close() sets it, before it cancels.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

        decider._http._closed = False
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(decider.decide("q", [_declaration(1)]), 0.05)

    async def test_close_is_an_error_not_a_cancellation(self, jev, monkeypatch):
        """A request that close() ends reports a failure, and its task ends."""

        async def slow(request):
            await asyncio.sleep(5)

        decider = jev(slow, timeout_s=3.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        await decider.aclose()

        decision = await task
        assert decision.status == "error" and decision.scores is None
