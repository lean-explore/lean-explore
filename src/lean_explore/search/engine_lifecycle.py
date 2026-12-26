"""The search engine's worker threads and its shutdown."""

import asyncio
import logging
import os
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
        return await self._in_pool(
            "lean-explore-search", self._worker_count, function, *arguments
        )

    async def _in_lexical_worker(self, function: Callable[..., T], *arguments) -> T:
        """Run a BM25 search of a tree style in the pool kept for them.

        Raises:
            RuntimeError: If the engine is closed.
        """
        return await self._in_pool(
            "lean-explore-lexical", self._lexical_worker_count, function, *arguments
        )

    async def _in_pool(
        self, name: str, size: int, function: Callable[..., T], *arguments
    ) -> T:
        """Run blocking work in the named pool, started on first use."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("The search engine is closed")
            if self._process is None:
                self._process = os.getpid()
            elif self._process != os.getpid():
                raise RuntimeError(
                    "The search engine was used before this process was forked, "
                    "and its threads stayed behind; create it afterwards"
                )
            pool = self._pools.get(name)
            if pool is None:
                pool = self._pools[name] = ThreadPoolExecutor(
                    max_workers=size,
                    thread_name_prefix=name,
                    initializer=partial(setattr, self._worker_local, "inside", True),
                )
            future = pool.submit(partial(function, *arguments))
        return await asyncio.wrap_future(future)

    def _release(
        self, done: Future, pools: list[ThreadPoolExecutor], deciders: list
    ) -> None:
        """Stop the workers, close the deciders and the database (blocking).

        Runs in a thread of its own, on behalf of every close() call.
        """
        try:
            for pool in pools:
                pool.shutdown(wait=False, cancel_futures=True)
            for client in self._own_embedding_clients:
                client.close()  # Before the wait: queries queued are not embedded.
            for pool in pools:
                pool.shutdown(wait=True)
            for loading in (self._client_lock, self._tree_lock):
                with loading:  # Wait for a model being loaded, which is then closed.
                    pass
            self.indexes.release_gpu()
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
                if self._reading_engine is not None:
                    self._reading_engine.dispose()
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
                pools, self._pools = list(self._pools.values()), {}
                threading.Thread(
                    target=self._release,
                    args=(self._closing, pools, list(self._deciders.values())),
                    name="lean-explore-close",
                    daemon=True,
                ).start()
            closing = self._closing
        await asyncio.shield(asyncio.wrap_future(closing))

    async def _semantic_candidates(self, query: str, k: int) -> dict[int, float]:
        """Embed the query, then retrieve candidates from the FAISS index."""
        response = await self._run_model(
            lambda: self.embedding_client.embed([query], is_query=True)
        )
        return await self._in_worker(
            self.indexes.semantic_candidates, response.embeddings[0], k
        )
