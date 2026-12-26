"""Tests for embedding concurrent queries together."""

import threading

import numpy as np
import pytest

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
        self.batcher.run(int).result(timeout=5)  # After everything before it.
        assert all(future.done() for future in futures)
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
