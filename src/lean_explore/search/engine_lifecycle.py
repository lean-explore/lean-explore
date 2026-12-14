"""The search engine's worker threads and its shutdown."""

import asyncio
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass
from lean_explore.search.engine_state import (
    EngineState,
    T,
)

logger = logging.getLogger("lean_explore.search.engine")


class Lifecycle(EngineState):
    """Running blocking work in the engine's threads, and closing it."""

    async def _in_worker(self, function: Callable[..., T], *arguments) -> T:
        """Run blocking work in the engine's own bounded thread pool.

        The pool is separate from asyncio's default one, which the embedding
        and reranker clients use, so neither can starve the other.

        Raises:
            RuntimeError: If the engine is closed.
        """
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("The search engine is closed")
            if self._workers is None:
                self._workers = ThreadPoolExecutor(
                    max_workers=self._worker_count,
                    thread_name_prefix="lean-explore-search",
                    initializer=partial(setattr, self._worker_local, "inside", True),
                )
            future = self._workers.submit(partial(function, *arguments))
        return await asyncio.wrap_future(future)

    def _release(
        self, done: Future, workers: ThreadPoolExecutor | None, deciders: list
    ) -> None:
        """Stop the workers, close the deciders and the database (blocking).

        Runs in a thread of its own, on behalf of every close() call.
        """
        try:
            if workers is not None:
                workers.shutdown(wait=True, cancel_futures=True)
            for decider in deciders:
                close = getattr(decider, "close", None) or getattr(
                    decider, "aclose", None
                )
                if close is None:
                    continue
                try:
                    closing = close()
                    if asyncio.iscoroutine(closing):
                        asyncio.run(closing)
                except Exception as error:
                    logger.warning("Closing a decider failed: %s", type(error).__name__)
            try:
                # Here rather than in close(): a caller that is cancelled
                # while it waits must not leave the connections open.
                asyncio.run(self.engine.dispose())
            except Exception as error:  # Connections of loops that are gone.
                logger.warning("Closing the database failed: %s", type(error).__name__)
        finally:
            done.set_result(None)

    async def close(self) -> None:
        """Release the engine's threads, database connections and decision models.

        Searches after this fail; work still queued is cancelled, and work
        that is running finishes first, without blocking the event loop.

        There is one shutdown, started by the first call and run in a thread
        of its own, so it finishes whatever happens to the callers: a call
        that is cancelled or times out leaves it running, and every later
        call waits for the same one.

        Raises:
            RuntimeError: If called from one of the engine's worker threads,
                which the shutdown waits for.
        """
        if getattr(self._worker_local, "inside", False):
            raise RuntimeError(
                "SearchEngine.close() was called from one of the engine's own "
                "worker threads, which it waits for; call it from elsewhere"
            )
        with self._lifecycle_lock:
            self._closed = True
            if self._closing is None:
                self._closing = Future()
                self._closing.set_running_or_notify_cancel()  # Not cancellable.
                workers, self._workers = self._workers, None
                threading.Thread(
                    target=self._release,
                    args=(self._closing, workers, list(self._deciders.values())),
                    name="lean-explore-close",
                    daemon=True,
                ).start()
            closing = self._closing
        await asyncio.shield(asyncio.wrap_future(closing))

    async def _semantic_candidates(self, query: str, k: int) -> dict[int, float]:
        """Embed the query, then retrieve candidates from the FAISS index."""
        response = await self.embedding_client.embed([query], is_query=True)
        return await self._in_worker(
            self.indexes.semantic_candidates, response.embeddings[0], k
        )
