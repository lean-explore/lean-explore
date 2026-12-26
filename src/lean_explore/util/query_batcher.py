"""Batching of query embeddings that are asked for at the same time.

One embedding model serves every search of a server. Run one query at a time,
it is what concurrent searches queue for: a batch of 32 queries takes a model
on a GPU about twice as long as a single one, not 32 times.
"""

import logging
import os
import threading
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

import numpy as np

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_QUERY_BATCH = 32
"""Most queries embedded in one call of the model."""


class QueryBatcher:
    """The one thread that uses an embedding model.

    Neither a model nor its tokenizer may be used by two threads at once. The
    thread embeds, in one call, all queries that are waiting when it gets to
    them. It never waits for a batch to fill: a query that comes alone is
    embedded alone, at once, exactly as without a batcher.
    """

    def __init__(
        self,
        encode: Callable[[list[str]], np.ndarray],
        max_batch: int = MAX_QUERY_BATCH,
    ):
        """Batch calls of a model.

        Args:
            encode: Embeds a list of queries, one row each.
            max_batch: Most queries embedded in one call.

        Raises:
            ValueError: If a batch could hold no query.
        """
        if max_batch < 1:
            raise ValueError("a batch must hold at least one query")
        self._encode = encode
        self._max_batch = max_batch
        self._waiting: deque[tuple[str, Future[np.ndarray]]] = deque()
        self._waiting_lock = threading.Lock()
        """Held for an instant, to add queries, take a batch or cancel them all."""
        self._scheduled = False
        """Whether the thread is to embed what waits, or does so just now."""
        self._stopped = False
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="lean-explore-embed")
        self._process: int | None = None
        """The process that has started the thread, once one has."""

    def _refuse_in_a_fork(self) -> None:
        """Raise in a forked process: the thread has stayed behind in the parent."""
        if self._process is None:
            self._process = os.getpid()
        elif self._process != os.getpid():
            raise RuntimeError(
                "The embedding model was used before this process was forked; "
                "load it afterwards"
            )

    def run(self, function: Callable[..., T], *arguments) -> "Future[T]":
        """Run other work with the model, in turn with the queries.

        Raises:
            RuntimeError: If the batcher is closed, or belongs to a parent process.
        """
        self._refuse_in_a_fork()
        return self._thread.submit(function, *arguments)

    def stop(self) -> None:
        """Take no more work, and cancel what is waiting.

        Raises:
            RuntimeError: If the thread belongs to a parent process.
        """
        self._refuse_in_a_fork()
        with self._waiting_lock:
            self._stopped = True
            waiting = list(self._waiting)
            self._waiting.clear()
        self._thread.shutdown(wait=False, cancel_futures=True)
        for _, future in waiting:
            future.cancel()

    def close(self) -> None:
        """Stop, and wait for what is running (blocking)."""
        self.stop()
        self._thread.shutdown(wait=True)

    def submit(self, text: str) -> "Future[np.ndarray]":
        """Embed a query, together with others that are waiting.

        Args:
            text: The query.

        Returns:
            Its embedding, or the error the model raised for this very query.

        Raises:
            RuntimeError: If the batcher is closed, or belongs to a parent process.
        """
        self._refuse_in_a_fork()
        future: Future[np.ndarray] = Future()
        with self._waiting_lock:
            if self._stopped:
                raise RuntimeError("The embedding model is closed")
            if not self._scheduled:
                self._thread.submit(self._embed_waiting)
                self._scheduled = True
            self._waiting.append((text, future))
        return future

    def _embed_waiting(self) -> None:
        """Embed the queries that have waited longest (model thread)."""
        batch: list[tuple[str, Future[np.ndarray]]] = []
        with self._waiting_lock:
            while self._waiting and len(batch) < self._max_batch:
                text, future = self._waiting.popleft()
                if future.set_running_or_notify_cancel():
                    batch.append((text, future))
        if batch and (len(batch) == 1 or not self._embed_together(batch)):
            self._embed_one_by_one(batch)
        with self._waiting_lock:
            # A new job rather than a loop: other work with the model has its turn.
            self._scheduled = bool(self._waiting)
            if self._scheduled:
                self._thread.submit(self._embed_waiting)

    def _embed_together(self, batch: "list[tuple[str, Future[np.ndarray]]]") -> bool:
        """Embed several queries in one call; whether that worked."""
        try:
            vectors = self._embed([text for text, _ in batch])
        except BaseException as error:
            # One query must not fail the others: each is tried on its own,
            # once this error no longer holds on to the batch's memory.
            logger.warning(
                "Embedding %d queries together failed (%s); trying one by one",
                len(batch),
                type(error).__name__,
            )
            return False
        for (_, future), vector in zip(batch, vectors):
            future.set_result(vector)
        return True

    def _embed_one_by_one(self, batch: "list[tuple[str, Future[np.ndarray]]]") -> None:
        """Embed each query in a call of its own."""
        for text, future in batch:
            try:
                future.set_result(self._embed([text])[0])
            except BaseException as error:  # Whatever it is, somebody waits.
                # The next query may need the memory this one's frames hold.
                traceback.clear_frames(error.__traceback__)
                future.set_exception(error)

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed these queries in one call of the model."""
        vectors = self._encode(texts)
        if len(vectors) != len(texts):
            raise ValueError(
                f"the embedding model returned {len(vectors)} vectors for "
                f"{len(texts)} queries"
            )
        return vectors
