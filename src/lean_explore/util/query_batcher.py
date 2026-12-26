"""Batching of query embeddings that are asked for at the same time.

One embedding model serves every search of a server. Run one query at a time,
it is what concurrent searches queue for: a batch of 32 queries takes a model
on a GPU about twice as long as a single one, not 32 times.
"""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

import numpy as np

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
        """
        self._encode = encode
        self._max_batch = max_batch
        self._waiting: deque[tuple[str, Future[np.ndarray]]] = deque()
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="lean-explore-embed")

    def run(self, function: Callable[..., T], *arguments) -> "Future[T]":
        """Run other work with the model, in turn with the queries."""
        return self._thread.submit(function, *arguments)

    def submit(self, text: str) -> "Future[np.ndarray]":
        """Embed a query, together with others that are waiting.

        Args:
            text: The query.

        Returns:
            Its embedding, or the error the model raised for this very query.
        """
        future: Future[np.ndarray] = Future()
        self._waiting.append((text, future))  # Atomic, as is popleft below.
        # One call per query, so that none is forgotten. Those that find
        # nothing waiting, because an earlier one took it along, do nothing.
        self._thread.submit(self._embed_waiting)
        return future

    def _embed_waiting(self) -> None:
        """Embed the queries that have waited longest (model thread)."""
        batch: list[tuple[str, Future[np.ndarray]]] = []
        while self._waiting and len(batch) < self._max_batch:
            text, future = self._waiting.popleft()
            if future.set_running_or_notify_cancel():
                batch.append((text, future))
        if not batch:
            return
        try:
            vectors = self._embed([text for text, _ in batch])
        except Exception as error:
            if len(batch) == 1:
                batch[0][1].set_exception(error)
            else:
                self._embed_one_by_one(batch)
            return
        for (_, future), vector in zip(batch, vectors):
            future.set_result(vector)

    def _embed_one_by_one(self, batch: "list[tuple[str, Future[np.ndarray]]]") -> None:
        """After a batch failed: one query must not fail the others."""
        for text, future in batch:
            try:
                future.set_result(self._embed([text])[0])
            except Exception as error:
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
