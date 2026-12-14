"""Tests for closing a search engine."""

import asyncio
import threading
import time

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
    FakeDecider,
    _declaration,
    _engine,
    _longest_pause,
    _names,
)


class TestClosing:
    """Closing an engine releases what it started."""

    async def test_close_stops_threads_and_deciders(self, search_data, tree_files):
        """The worker threads end, the decider is closed, searches fail."""

        class Closable(FakeDecider):
            closed = 0

            async def aclose(self):
                self.closed += 1

        decider = Closable()
        engine = _engine(search_data, tree_files, decider)
        assert await _names(engine, "Nat.add", ranking="tree+jev")
        assert any(
            t.name.startswith("lean-explore-search") for t in threading.enumerate()
        )

        await engine.close()
        await engine.close()

        assert decider.closed == 1
        assert not any(
            t.name.startswith("lean-explore-search") for t in threading.enumerate()
        )
        with pytest.raises(RuntimeError, match="closed"):
            await engine.search("Nat.add", bm25_k=20)

    async def test_first_searches_share_one_decider(
        self, search_data, tree_files, monkeypatch
    ):
        """Concurrent first uses build one decider, and close() closes it."""
        from lean_explore.search import engine as engine_module

        built: list[FakeDecider] = []

        class Closable(FakeDecider):
            closed = 0

            async def aclose(self):
                self.closed += 1

        def make(name):
            time.sleep(0.05)  # Long enough for every thread to get here.
            built.append(Closable())
            return built[-1]

        monkeypatch.setattr(engine_module, "make_decider", make)
        engine = _engine(search_data, tree_files)
        barrier = threading.Barrier(8)

        def first_use():
            barrier.wait()
            return engine.decider("jev")

        got = await asyncio.gather(*(asyncio.to_thread(first_use) for _ in range(8)))
        await engine.close()

        assert len(built) == 1 and all(decider is built[0] for decider in got)
        assert built[0].closed == 1
        with pytest.raises(RuntimeError, match="closed"):
            engine.decider("other")
        assert len(built) == 1

    async def test_cancelled_close_still_finishes(self, search_data, monkeypatch):
        """A close() that times out leaves the one shutdown running.

        The worker is busy, so the first close() cannot finish; once the
        worker is released, the decider is closed exactly once, with or
        without another close(), and no thread is left.
        """
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        before = set(threading.enumerate())
        transport = CountingTransport()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"
        engine = _engine(search_data, decider=decider)
        release = threading.Event()
        busy = asyncio.ensure_future(engine._in_worker(release.wait, 5))
        await asyncio.sleep(0.05)

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(engine.close(), 0.1)
        assert transport.closes == 0
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(engine.close(), 0.1)
        release.set()
        await engine.close()
        await engine.close()
        await busy

        assert transport.closes == 1
        deadline = time.monotonic() + 2
        while set(threading.enumerate()) - before and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        left = {thread.name for thread in set(threading.enumerate()) - before}
        assert not {n for n in left if n.startswith("lean-explore")}

    async def test_abandoned_close_finishes_by_itself(self, search_data):
        """The shutdown ends even if nobody calls close() again."""

        class Closable(FakeDecider):
            closed = 0

            async def aclose(self):
                self.closed += 1

        decider = Closable()
        engine = _engine(search_data, decider=decider)
        release = threading.Event()
        busy = asyncio.ensure_future(engine._in_worker(release.wait, 5))
        await asyncio.sleep(0.05)
        closing = asyncio.ensure_future(engine.close())
        await asyncio.sleep(0.05)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing

        release.set()
        await busy
        deadline = time.monotonic() + 2
        while not decider.closed and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert decider.closed == 1

    async def test_closing_from_a_worker_is_refused(self, search_data):
        """close() in one of the engine's workers raises instead of hanging."""
        engine = _engine(search_data)

        def close_inside():
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="own worker threads"):
                asyncio.run(engine.close())
            return time.monotonic() - started

        assert await engine._in_worker(close_inside) < 0.5
        assert await _names(engine, "Nat.add")  # Still open.
        await engine.close()

    async def test_context_manager(self, search_data):
        """An engine used with ``async with`` is closed on the way out."""
        async with _engine(search_data) as engine:
            assert await _names(engine, "Nat.add")
        with pytest.raises(RuntimeError, match="closed"):
            await engine.search("Nat.add", bm25_k=20)

    async def test_close_waits_off_the_loop_and_cancels_queued_work(self, search_data):
        """Running work finishes, queued work is cancelled, the loop stays free."""
        engine = _engine(search_data)
        engine._worker_count = 1
        release = threading.Event()
        ran: list[int] = []

        def job(i):
            release.wait(0.3)
            ran.append(i)

        tasks = [asyncio.ensure_future(engine._in_worker(job, i)) for i in range(4)]
        await asyncio.sleep(0.05)

        pause = await _longest_pause(engine.close())
        results = await asyncio.gather(*tasks, return_exceptions=True)

        assert ran == [0] and results[0] is None
        assert all(isinstance(r, asyncio.CancelledError) for r in results[1:])
        assert pause < 0.15

    async def test_service_closes_its_engine(self, search_data):
        """Service.close and its context manager close the engine."""
        from lean_explore.search.service import Service

        async with Service(engine=_engine(search_data)) as service:
            assert await service.get_by_id(1) is not None
        with pytest.raises(RuntimeError, match="closed"):
            await service.search("Nat.add")
