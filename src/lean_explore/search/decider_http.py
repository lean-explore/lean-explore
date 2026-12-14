"""The background event loop a decision model's HTTP requests run on.

Part of lean_explore.search.deciders, which re-exports these names.
"""

import asyncio
import concurrent.futures
import logging
import os
import threading

import httpx

logger = logging.getLogger("lean_explore.search.deciders")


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
