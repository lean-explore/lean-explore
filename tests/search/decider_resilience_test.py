"""Tests for the Jev decider's edges and its circuit breaker."""

import asyncio
import logging
import threading
import time

import httpx
import pytest

from lean_explore.models import Declaration
from lean_explore.search.deciders import (
    CircuitBreaker,
    DeciderSettings,
    OpenRouterDecider,
    decision_document,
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


class TestOpenRouterDeciderEdges:
    """Jev through OpenRouter: closing races, the breaker, keys and logs."""

    def test_requests_racing_close_are_drained_or_refused(self):
        """No request slips past close(): one client, closed, no thread left."""
        from lean_explore.search.deciders import DeciderClosed, _HttpLoop

        class Slow(CountingTransport):
            async def handle_async_request(self, request):
                self.requests += 1
                await asyncio.sleep(5)

        before = threading.active_count()
        for _ in range(25):
            transport = Slow()
            http = _HttpLoop(transport)
            outcomes: list[str] = []
            barrier = threading.Barrier(9)

            async def call(http=http):
                try:
                    await http.post("https://example.invalid/", {}, {}, 3.0)
                except DeciderClosed:
                    return "closed"
                return "answered"

            def caller(barrier=barrier, outcomes=outcomes, call=call):
                barrier.wait()
                outcomes.append(asyncio.run(call()))

            threads = [threading.Thread(target=caller) for _ in range(8)]
            for thread in threads:
                thread.start()
            barrier.wait()
            started = time.monotonic()
            http.close()
            for thread in threads:
                thread.join(4)

            assert outcomes == ["closed"] * 8
            assert time.monotonic() - started < 2.0
            assert transport.closes == (1 if transport.requests else 0)
            assert http._client is None
        assert threading.active_count() == before

    async def test_closing_from_its_own_loop_is_refused(self, monkeypatch):
        """close() on the decider's loop raises at once and closes nothing."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        outcome: dict = {}
        decider = None

        class Reentrant(CountingTransport):
            async def handle_async_request(self, request):
                started = time.monotonic()
                try:
                    decider.close()
                except RuntimeError as error:
                    outcome["error"] = str(error)
                outcome["seconds"] = time.monotonic() - started
                return await super().handle_async_request(request)

        transport = Reentrant()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        decision = await decider.decide("q", [_declaration(1)])

        assert "own background loop" in outcome["error"]
        assert outcome["seconds"] < 0.5 and decision.status == "ok"
        assert transport.closes == 0
        await decider.aclose()
        assert transport.closes == 1

    async def test_never_used_decider_closes_quietly(self, monkeypatch):
        """Closing a decider that made no request starts nothing."""
        before = threading.active_count()
        decider = OpenRouterDecider(DeciderSettings(), transport=CountingTransport())

        await decider.aclose()

        assert threading.active_count() == before

    async def test_one_decider_serves_several_event_loops(self, monkeypatch):
        """Each event loop gets its own connection pool."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        decider = OpenRouterDecider(
            DeciderSettings(), transport=httpx.MockTransport(_answer)
        )

        def run():
            return asyncio.run(decider.decide("q", [_declaration(1)])).status

        first = await asyncio.to_thread(run)
        second = await asyncio.to_thread(run)
        here = await decider.decide("q", [_declaration(1)])
        await decider.aclose()

        assert (first, second, here.status) == ("ok", "ok", "ok")

    async def test_malformed_answer(self, jev):
        """An answer missing a candidate is an error."""
        decider = jev(lambda request: httpx.Response(200, json={"answers": {}}))

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "error" and decision.scores is None

    async def test_circuit_opens_after_failures(self, jev):
        """After repeated failures, no request is made until the cooldown ends."""
        decider = jev(lambda request: httpx.Response(400), breaker_failures=2)
        for _ in range(2):
            await decider.decide("q", [_declaration(1)])

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "circuit_open"
        assert len(decider.requests) == 2

    async def test_recovery_sends_one_probe(self, jev):
        """After the cooldown, concurrent searches make one request, not ten."""
        state = {"fail": True}

        async def handler(request):
            await asyncio.sleep(0.05)
            return httpx.Response(400) if state["fail"] else _answer(request)

        decider = jev(handler, breaker_failures=1, breaker_cooldown_s=0.1)
        await decider.decide("q", [_declaration(1)])
        await asyncio.sleep(0.12)

        decisions = await asyncio.gather(
            *(decider.decide("q", [_declaration(1)]) for _ in range(10))
        )
        statuses = sorted(d.status for d in decisions)
        assert statuses == ["circuit_open"] * 9 + ["http_400"]
        assert len(decider.requests) == 2
        # The failed probe reopened the circuit at once.
        assert (await decider.decide("q", [_declaration(1)])).status == "circuit_open"
        assert len(decider.requests) == 2

        state["fail"] = False
        await asyncio.sleep(0.12)
        decisions = await asyncio.gather(
            *(decider.decide("q", [_declaration(1)]) for _ in range(10))
        )
        assert sorted(d.status for d in decisions) == ["circuit_open"] * 9 + ["ok"]
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"

    async def test_no_key(self, monkeypatch):
        """Without a key the decider is unavailable and decides nothing."""
        decider = OpenRouterDecider(DeciderSettings())

        assert "JEV_OPENROUTER_API_KEY" in decider.available()
        assert (await decider.decide("q", [_declaration(1)])).status == "no_key"

    def test_fallback_key(self, monkeypatch):
        """OPENROUTER_API_KEY is used when JEV_OPENROUTER_API_KEY is unset."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "other")

        assert DeciderSettings().api_key() == "other"
        assert OpenRouterDecider(DeciderSettings()).available() is None

    def test_settings_from_environment(self, monkeypatch):
        """Model, timeout and top_n can be set by environment variables."""
        monkeypatch.setenv("LEAN_EXPLORE_JEV_MODEL", "jev-2")
        monkeypatch.setenv("LEAN_EXPLORE_JEV_TIMEOUT", "1.5")
        monkeypatch.setenv("LEAN_EXPLORE_JEV_TOP_N", "10")
        settings = DeciderSettings.from_env()

        assert (settings.model, settings.timeout_s, settings.top_n) == (
            "jev-2",
            1.5,
            10,
        )

    async def test_logs_never_contain_the_query(self, jev, caplog):
        """Logs record status, latency and cost, never the search text."""
        decider = jev(_answer)
        with caplog.at_level(logging.DEBUG):
            await decider.decide("secret query words", [_declaration(1)])
            failing = jev(lambda request: httpx.Response(500))
            await failing.decide("secret query words", [_declaration(1)])

        assert "status=ok" in caplog.text and "cost=" in caplog.text
        assert "secret" not in caplog.text

    def test_decision_document(self):
        """Name, statement up to :=, and the description, each truncated."""
        declaration = Declaration(
            id=1,
            name="A.b",
            source_text="theorem A.b : " + "x" * 900 + " := rfl",
            informalization="d" * 700,
        )
        name, statement_line, informal = decision_document(declaration).split("\n")

        assert name == "A.b"
        assert (
            statement_line.startswith("theorem A.b : ") and len(statement_line) == 800
        )
        assert informal == "d" * 600

    def test_decision_document_keeps_the_statement_after_an_attribute(self):
        """A ``:=`` inside an attribute does not end the statement."""
        source = "@[to_additive (attr := simp)] theorem a : 1 = 1"
        declaration = Declaration(id=1, name="a", source_text=source + " := rfl")

        assert decision_document(declaration) == f"a\n{source}\n"


class TestCircuitBreaker:
    """The circuit breaker's states."""

    def test_opens_and_recovers(self):
        """It opens, lets a call through after the cooldown, then closes."""
        breaker = CircuitBreaker(failures=2, cooldown_s=0.05)
        breaker.record(breaker.admit(), False)
        token = breaker.admit()
        assert token is not None
        breaker.record(token, False)
        assert breaker.admit() is None
        time.sleep(0.06)
        probe = breaker.admit()
        assert probe is not None
        breaker.record(probe, True)
        assert breaker.admit() is not None and breaker.admit() is not None

    def test_half_open_admits_one_probe(self):
        """After the cooldown only one caller gets through until it reports."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.05)
        breaker.record(breaker.admit(), False)
        time.sleep(0.06)

        barrier = threading.Barrier(16)
        admitted = []

        def caller():
            barrier.wait()
            admitted.append(breaker.admit())

        threads = [threading.Thread(target=caller) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sum(token is not None for token in admitted) == 1
        assert breaker.admit() is None

    def test_failed_probe_reopens_at_once(self):
        """One failed probe opens the circuit for a whole new cooldown."""
        breaker = CircuitBreaker(failures=3, cooldown_s=0.05)
        for _ in range(3):
            breaker.record(breaker.admit(), False)
        time.sleep(0.06)
        probe = breaker.admit()
        breaker.record(probe, False)

        assert breaker.admit() is None
        time.sleep(0.06)
        probe = breaker.admit()
        assert probe is not None
        breaker.record(probe, True)
        assert breaker.admit() is not None

    def test_abandoned_probe_frees_the_slot(self):
        """A probe that ends without an outcome lets the next caller probe."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.05)
        breaker.record(breaker.admit(), False)
        time.sleep(0.06)
        probe = breaker.admit()
        assert probe is not None and breaker.admit() is None
        breaker.abandon(probe)

        assert breaker.admit() is not None

    def test_probe_keeps_its_slot_for_its_lease(self):
        """A probe with a long deadline is not doubled while it is running."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.02)
        breaker.record(breaker.admit(), False)
        time.sleep(0.03)
        probe = breaker.admit(lease_s=60.0)
        time.sleep(0.1)

        assert probe is not None and breaker.admit(lease_s=60.0) is None
        breaker.record(probe, True)
        assert breaker.admit() is not None

    @pytest.mark.parametrize("late", ["abandon", "failure", "success"])
    def test_expired_probe_cannot_touch_its_successor(self, late):
        """What a replaced probe reports later changes nothing."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.02)
        breaker.record(breaker.admit(), False)
        time.sleep(0.03)
        first = breaker.admit(lease_s=0.05)
        time.sleep(0.06)
        second = breaker.admit(lease_s=60.0)
        assert first is not None and second is not None and first != second

        if late == "abandon":
            breaker.abandon(first)
        else:
            breaker.record(first, late == "success")

        # The second probe still holds the slot, and the circuit is still open.
        assert breaker.admit(lease_s=60.0) is None
        breaker.record(second, True)
        assert breaker.admit() is not None

    def test_expired_probe_still_counts_if_nobody_replaced_it(self):
        """A slow probe's own result is its result until another takes over."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.02)
        breaker.record(breaker.admit(), False)
        time.sleep(0.03)
        probe = breaker.admit(lease_s=0.01)
        time.sleep(0.03)
        breaker.record(probe, True)

        assert breaker.admit() is not None and breaker.admit() is not None

    def test_calls_from_before_it_opened_do_not_count_later(self):
        """Outcomes of calls admitted before the circuit opened are dropped."""
        breaker = CircuitBreaker(failures=2, cooldown_s=0.03)
        slow, other = breaker.admit(), breaker.admit()
        breaker.record(breaker.admit(), False)
        breaker.record(other, False)  # Opens.
        time.sleep(0.02)
        breaker.record(slow, False)  # Does not restart the cooldown.
        time.sleep(0.02)
        probe = breaker.admit()
        assert probe is not None
        breaker.record(slow, True)  # Does not close it either.
        assert breaker.admit() is None
        breaker.record(probe, True)
        # Closed again: an old failure does not count towards opening it.
        breaker.record(slow, False)
        breaker.record(other, False)
        assert breaker.admit() is not None

    def test_success_resets_the_count(self):
        """Failures separated by a success do not open it."""
        breaker = CircuitBreaker(failures=2, cooldown_s=60)
        breaker.record(breaker.admit(), False)
        breaker.record(breaker.admit(), True)
        breaker.record(breaker.admit(), False)

        assert breaker.admit() is not None
