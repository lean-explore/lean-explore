"""Tests for embedding concurrent queries together."""

import asyncio
import os
import threading
import time
import weakref
from concurrent.futures import wait

import numpy as np
import pytest

from lean_explore.util import query_batcher
from lean_explore.util.query_batcher import QueryBatcher


class Model:
    """A stand-in model that records its calls and can be kept busy."""

    def __init__(self, max_batch: int = 32):
        """Start free, with a batcher around it."""
        self.calls: list[list[str]] = []
        self.threads: set[int] = set()
        self.batcher = QueryBatcher(self.encode, max_batch)

    def encode(self, texts: list[str]) -> np.ndarray:
        """One recognizable row per text; 13 cannot be embedded."""
        self.threads.add(threading.get_ident())
        self.calls.append(texts)
        if "13" in texts:
            raise ValueError("unlucky")
        return np.array([[float(text), 1.0] for text in texts], dtype=np.float32)

    def together(self, texts: list[str]) -> list:
        """Submit texts while the model is busy; their futures, all done."""
        release = threading.Event()
        self.batcher.run(release.wait, 5)
        futures = [self.batcher.submit(text) for text in texts]
        release.set()
        assert not wait(futures, timeout=5).not_done
        return futures


def test_a_lone_query_is_embedded_alone_and_at_once():
    """Nothing waits for a batch to fill."""
    model = Model()

    assert model.batcher.submit("7").result(timeout=5).tolist() == [7.0, 1.0]
    assert model.batcher.submit("8").result(timeout=5).tolist() == [8.0, 1.0]
    assert model.calls == [["7"], ["8"]]


def test_waiting_queries_share_batches_and_get_their_own_vectors():
    """Batches hold at most the limit, and nobody gets another's embedding."""
    model = Model(max_batch=4)
    texts = [str(number) for number in range(10)]

    found = [future.result()[0] for future in model.together(texts)]

    assert found == [float(text) for text in texts]
    assert model.calls == [texts[:4], texts[4:8], texts[8:]]
    assert len(model.threads) == 1  # One thread uses the model.


def test_a_failing_query_does_not_fail_the_others():
    """When a batch fails, only the query at fault gets the error."""
    model = Model()

    before, unlucky, after = model.together(["12", "13", "14"])

    assert before.result()[0] == 12.0 and after.result()[0] == 14.0
    with pytest.raises(ValueError, match="unlucky"):
        unlucky.result()
    with pytest.raises(ValueError, match="unlucky"):
        model.batcher.submit("13").result(timeout=5)
    assert model.batcher.submit("15").result(timeout=5)[0] == 15.0


def test_a_failed_batch_is_forgotten_before_the_queries_are_retried():
    """A batch that ran out of memory does not keep that memory for the retry."""
    batches = []

    class Activations:
        """What the model computes on the way."""

    def encode(texts: list[str]) -> np.ndarray:
        if len(texts) > 1:
            activations = Activations()
            batches.append(weakref.ref(activations))
            raise MemoryError
        assert batches[0]() is None, "the batch is still in memory"
        return np.ones((1, 2))

    model = Model()
    model.batcher = QueryBatcher(encode)

    assert [f.result()[0] for f in model.together(["1", "2"])] == [1.0, 1.0]


def test_a_failed_query_is_forgotten_before_the_next_one():
    """Its error is kept for whoever asked, but not what the model computed."""
    failed = []

    class Activations:
        """What the model computes on the way."""

    def encode(texts: list[str]) -> np.ndarray:
        if texts != ["2"]:
            activations = Activations()
            failed.append(weakref.ref(activations))
            raise MemoryError
        assert [reference() for reference in failed] == [None, None]
        return np.ones((1, 2))

    model = Model()
    model.batcher = QueryBatcher(encode)
    first, second = model.together(["1", "2"])

    assert second.result(timeout=5)[0] == 1.0
    assert isinstance(first.exception(timeout=5), MemoryError)


def test_an_abandoned_query_is_not_embedded():
    """A search that is cancelled while it waits costs the model nothing."""
    model, release = Model(), threading.Event()
    model.batcher.run(release.wait, 5)
    kept, abandoned = model.batcher.submit("1"), model.batcher.submit("2")
    assert abandoned.cancel()
    release.set()

    assert kept.result(timeout=5)[0] == 1.0
    assert model.calls == [["1"]]


def test_a_model_that_returns_too_few_vectors_is_an_error():
    """A missing row is reported instead of leaving a query waiting."""
    batcher = QueryBatcher(lambda texts: np.zeros((0, 2)))

    with pytest.raises(ValueError, match="0 vectors for 1 queries"):
        batcher.submit("1").result(timeout=5)


def test_closing_cancels_waiting_queries_and_ends_the_thread():
    """Nobody waits for a closed model, and nothing is embedded afterwards."""
    model, started, release = Model(), threading.Event(), threading.Event()

    def busy() -> str:
        started.set()
        release.wait(5)
        return "finished"

    running = model.batcher.run(busy)
    assert started.wait(5)
    waiting = [model.batcher.submit("1"), model.batcher.submit("2")]
    closing = threading.Thread(target=model.batcher.close)
    closing.start()
    release.set()
    closing.join(5)

    assert not closing.is_alive()
    assert running.result(timeout=0) == "finished"
    assert all(future.cancelled() for future in waiting) and model.calls == []
    with pytest.raises(RuntimeError):
        model.batcher.submit("3")


@pytest.mark.parametrize("together", [False, True])
def test_no_error_leaves_a_query_waiting(together: bool):
    """Errors that are not Exceptions, such as a cancellation, arrive too."""

    def encode(texts: list[str]) -> np.ndarray:
        raise asyncio.CancelledError

    model = Model()
    model.batcher = QueryBatcher(encode)
    futures = model.together(["1", "2"] if together else ["1"])

    for future in futures:
        assert isinstance(future.exception(timeout=5), asyncio.CancelledError)


def test_a_forked_process_is_refused_and_not_left_waiting(monkeypatch):
    """After a fork the thread is missing; before its first use there is none."""
    model, unused = Model(), Model()
    model.batcher.submit("1").result(timeout=5)
    process = os.getpid()
    monkeypatch.setattr(query_batcher.os, "getpid", lambda: process + 1)

    with pytest.raises(RuntimeError, match="forked"):
        model.batcher.submit("2")
    with pytest.raises(RuntimeError, match="forked"):
        model.batcher.run(int)
    with model.batcher._waiting_lock:  # As the parent may have left it.
        with pytest.raises(RuntimeError, match="forked"):
            model.batcher.close()
    assert unused.batcher.submit("2").result(timeout=5)[0] == 2.0


def test_a_batch_without_room_is_refused():
    """It would leave every query waiting."""
    with pytest.raises(ValueError, match="at least one"):
        QueryBatcher(lambda texts: np.zeros((1, 2)), 0)


def test_closing_while_batches_are_put_together_leaves_nobody_waiting():
    """Every query is embedded, cancelled or refused, whichever comes first."""
    for _ in range(200):
        batcher = QueryBatcher(lambda texts: np.ones((len(texts), 2)), 2)
        futures, start = [], threading.Barrier(3)

        def ask(batcher=batcher, futures=futures, start=start) -> None:
            start.wait(5)
            for _ in range(20):
                try:
                    futures.append(batcher.submit("1"))
                except RuntimeError:  # Closed by now.
                    return

        threads = [threading.Thread(target=ask) for _ in range(2)]
        for thread in threads:
            thread.start()
        start.wait(5)
        batcher.close()
        for thread in threads:
            thread.join(5)

        assert all(future.done() for future in futures)
        assert not batcher._waiting


def test_stopping_waits_for_a_batch_that_is_being_put_together():
    """The two never take from the queue at once: the last query went missing."""
    batcher, cancelled = QueryBatcher(lambda texts: np.ones((len(texts), 2))), []
    with batcher._waiting_lock:
        stopping = threading.Thread(target=lambda: cancelled.append(batcher.stop()))
        stopping.start()
        stopping.join(0.05)
        assert not cancelled
    stopping.join(5)
    assert cancelled


def test_queries_that_were_taken_along_leave_no_work_behind():
    """A server that is always busy does not pile up a job for every query."""
    queued = []

    def encode(texts: list[str]) -> np.ndarray:
        queued.append(batcher._thread._work_queue.qsize())
        if len(futures) < 200:  # Two more arrive during every batch.
            futures.extend(batcher.submit("1") for _ in range(2))
        return np.ones((len(texts), 2))

    batcher, futures = QueryBatcher(encode, 2), []
    batcher.submit("1").result(timeout=5)
    while not all(future.done() for future in list(futures)) or len(futures) < 200:
        time.sleep(0.001)

    assert max(queued) <= 1
    batcher.close()


def test_other_work_has_its_turn_among_waiting_queries():
    """Documents to embed wait for one batch, not for the last query."""
    order, release = [], threading.Event()

    def encode(texts: list[str]) -> np.ndarray:
        order.append("queries")
        assert release.wait(5)
        return np.ones((len(texts), 2))

    batcher = QueryBatcher(encode, 1)
    queries = [batcher.submit("1") for _ in range(3)]
    documents = batcher.run(order.append, "documents")
    release.set()
    documents.result(timeout=5)
    for query in queries:
        query.result(timeout=5)

    assert order.index("documents") == 1
    batcher.close()
