"""Tests for exact searches shortlisted on a device.

torch's CPU device stands in for a GPU: the code is the same.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from lean_explore.search import gpu_vectors
from lean_explore.search.gpu_vectors import GpuVectors, load_gpu_vectors
from lean_explore.search.indexes import FAISS_PROBE_ALL, SearchIndexes
from tests.search.conftest import SearchData

DIMENSION = 16


def _random_vectors(count: int) -> np.ndarray:
    """Normalized vectors, every tenth one a copy of the first."""
    vectors = np.random.default_rng(0).normal(size=(count, DIMENSION))
    vectors[::10] = vectors[0]
    vectors = vectors.astype(np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def _index(vectors: np.ndarray, kind: str) -> faiss.Index:
    """A flat or inverted-file index of the vectors."""
    if kind == "flat":
        index = faiss.IndexFlatIP(DIMENSION)
    else:
        quantizer = faiss.IndexFlatIP(DIMENSION)
        index = faiss.IndexIVFFlat(quantizer, DIMENSION, 8, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
    index.add(vectors)
    return index


def _indexes(search_data: SearchData, index: faiss.Index) -> SearchIndexes:
    """Search indices around this FAISS index; ids are positions plus 5."""
    indexes = SearchIndexes(search_data.directory)
    indexes._faiss_index = index
    indexes._faiss_id_map = [position + 5 for position in range(index.ntotal)]
    return indexes


@pytest.fixture
def cpu_as_gpu(monkeypatch):
    """Pretend that torch's CPU device is a GPU with room."""
    monkeypatch.setattr(gpu_vectors, "_device_with", lambda needed: "cpu")


@pytest.mark.parametrize("kind", ["flat", "ivf"])
def test_shortlisted_results_are_the_ones_faiss_finds(
    search_data: SearchData, cpu_as_gpu, monkeypatch, kind: str
):
    """Ids, scores and order equal an exhaustive search, ties included."""
    vectors = _random_vectors(3000)
    plain = _indexes(search_data, _index(vectors, kind))
    shortlisted = _indexes(search_data, _index(vectors, kind))
    assert shortlisted.use_gpu() and not plain._gpu_vectors
    monkeypatch.setattr(shortlisted, "_search_faiss", None)  # No other way is used.

    queries = [vectors[0], *_random_vectors(50)[1:10]]
    for query in queries:
        expected = plain.semantic_candidates(query, 40, nprobe=FAISS_PROBE_ALL)
        found = shortlisted.semantic_candidates(query, 40, nprobe=FAISS_PROBE_ALL)
        assert list(found.items()) == list(expected.items())


def test_the_shortlist_grows_past_equal_scores(search_data, cpu_as_gpu):
    """More equal vectors than the margin holds do not push a result out."""
    vectors = _random_vectors(3000)  # 300 copies of the first vector.
    indexes = _indexes(search_data, _index(vectors, "flat"))
    indexes.use_gpu()
    asked: list[int] = []
    nearest = indexes._gpu_vectors.nearest

    def recording(query, count):
        asked.append(count)
        return nearest(query, count)

    indexes._gpu_vectors.nearest = recording
    indexes.semantic_candidates(vectors[0], 10, nprobe=FAISS_PROBE_ALL)

    assert asked == [110, 440]


def test_too_many_equal_scores_are_left_to_faiss(search_data, cpu_as_gpu, monkeypatch):
    """A shortlist that would grow too long gives way to the CPU."""
    monkeypatch.setattr("lean_explore.search.indexes.SHORTLIST_LIMIT", 200)
    vectors = _random_vectors(3000)
    indexes = _indexes(search_data, _index(vectors, "flat"))
    indexes.use_gpu()

    assert indexes._search_shortlist(indexes._gpu_vectors, vectors[:1], 10) is None
    assert len(indexes.semantic_candidates(vectors[0], 10, FAISS_PROBE_ALL)) == 10


def test_more_results_than_vectors(search_data, cpu_as_gpu):
    """Asking for everything returns everything."""
    vectors = _random_vectors(30)
    indexes = _indexes(search_data, _index(vectors, "flat"))
    indexes.use_gpu()

    assert len(indexes.semantic_candidates(vectors[1], 100, FAISS_PROBE_ALL)) == 30


def test_a_failing_device_leaves_the_search_to_the_cpu(search_data, cpu_as_gpu, caplog):
    """A GPU error costs time, not the search."""
    vectors = _random_vectors(500)
    indexes = _indexes(search_data, _index(vectors, "ivf"))
    expected = indexes.semantic_candidates(vectors[3], 20, FAISS_PROBE_ALL)
    indexes.use_gpu()

    def fail(query, count):
        raise RuntimeError("CUDA out of memory")

    indexes._gpu_vectors.nearest = fail
    with caplog.at_level(logging.WARNING):
        found = indexes.semantic_candidates(vectors[3], 20, FAISS_PROBE_ALL)

    assert list(found.items()) == list(expected.items())
    assert "searching on the CPU" in caplog.text


def test_concurrent_searches_find_their_own_results(search_data, cpu_as_gpu):
    """Threads share the device's vectors and the index without mixing up."""
    vectors = _random_vectors(2000)
    indexes = _indexes(search_data, _index(vectors, "ivf"))
    expected = [
        indexes.semantic_candidates(vector, 5, FAISS_PROBE_ALL)
        for vector in vectors[:80]
    ]
    indexes.use_gpu()
    threads = faiss.omp_get_max_threads()

    with ThreadPoolExecutor(8) as pool:
        found = list(
            pool.map(
                lambda v: indexes.semantic_candidates(v, 5, FAISS_PROBE_ALL),
                vectors[:80],
            )
        )

    assert [list(f.items()) for f in found] == [list(e.items()) for e in expected]
    assert faiss.omp_get_max_threads() == threads


def test_blocks_are_copied_in_order(monkeypatch):
    """A matrix copied in blocks holds every row where it belongs."""
    monkeypatch.setattr(gpu_vectors, "_BLOCK_ROWS", 7)
    vectors = _random_vectors(20)
    held = GpuVectors(lambda start, n: vectors[start : start + n], 20, DIMENSION, "cpu")

    assert len(held) == 20
    assert np.array_equal(held._matrix.numpy(), vectors)


def _fake_cuda(monkeypatch, available: bool, free: int = 0) -> None:
    """Make torch report this GPU."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, free))


@pytest.mark.parametrize(
    ("setting", "available", "free", "expected"),
    [
        (None, True, 100 * 2**30, "cuda"),
        ("auto", False, 0, None),
        ("1", False, 0, None),
        ("auto", True, gpu_vectors.GPU_MEMORY_MARGIN, None),
        ("0", True, 100 * 2**30, None),
        ("off", True, 100 * 2**30, None),
    ],
)
def test_the_setting_and_the_free_memory_decide(
    monkeypatch, setting, available, free, expected
):
    """A GPU is used when allowed, there, and roomy enough."""
    if setting is None:
        monkeypatch.delenv(gpu_vectors.GPU_SEARCH_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(gpu_vectors.GPU_SEARCH_VARIABLE, setting)
    _fake_cuda(monkeypatch, available, free)

    assert gpu_vectors._device_with(2**20) == expected


def test_other_indices_stay_on_the_cpu(cpu_as_gpu):
    """Only exact inner-product indices are copied."""
    assert load_gpu_vectors(SimpleNamespace(ntotal=3)) is None
    assert load_gpu_vectors(faiss.IndexFlatL2(DIMENSION)) is None
    assert load_gpu_vectors(faiss.IndexFlatIP(DIMENSION)) is None  # Empty.


def test_vectors_that_are_not_normalized_stay_on_the_cpu(cpu_as_gpu, caplog):
    """The shortlist's allowance for rounding holds for normalized ones only."""
    vectors = _random_vectors(300)
    vectors[200] *= 1.5
    with caplog.at_level(logging.WARNING):
        assert load_gpu_vectors(_index(vectors, "flat")) is None
    assert "not normalized" in caplog.text


def test_an_index_with_another_parallel_mode_stays_on_the_cpu(cpu_as_gpu):
    """Its threads merge their results, which orders equal scores differently."""
    index = _index(_random_vectors(300), "ivf")
    index.make_direct_map()
    assert load_gpu_vectors(index) is not None
    index.parallel_mode = 1
    assert load_gpu_vectors(index) is None


def test_a_device_that_cannot_be_loaded_is_not_used(cpu_as_gpu, monkeypatch, caplog):
    """Running out of memory while copying leaves searches on the CPU."""

    def fail(*arguments):
        raise MemoryError

    monkeypatch.setattr(gpu_vectors, "GpuVectors", fail)
    with caplog.at_level(logging.WARNING):
        assert load_gpu_vectors(_index(_random_vectors(300), "ivf")) is None
    assert "runs on the CPU: MemoryError()" in caplog.text


def test_released_vectors_leave_the_search_to_the_cpu(search_data, cpu_as_gpu):
    """Giving the memory back changes no result, not even of a running search."""
    vectors = _random_vectors(500)
    indexes = _indexes(search_data, _index(vectors, "ivf"))
    indexes.use_gpu()
    held = indexes._gpu_vectors
    expected = indexes.semantic_candidates(vectors[3], 20, FAISS_PROBE_ALL)

    assert not _indexes(search_data, _index(vectors, "ivf")).release_gpu()
    assert indexes.release_gpu() and indexes.release_gpu()  # Free either way.
    assert indexes._gpu_vectors is None and held._matrix is None
    assert indexes.semantic_candidates(vectors[3], 20, FAISS_PROBE_ALL) == expected
    assert not indexes.use_gpu()  # They are not loaded again.

    indexes._gpu_vectors = held  # As a search that had already begun sees it.
    assert indexes.semantic_candidates(vectors[3], 20, FAISS_PROBE_ALL) == expected


def test_the_memory_is_free_once_released(cpu_as_gpu, monkeypatch):
    """A search that uses the vectors is waited for; later ones are refused."""
    held = load_gpu_vectors(_index(_random_vectors(300), "flat"))
    assert held is not None
    query = _random_vectors(300)[0]
    searching, go_on = threading.Event(), threading.Event()
    topk = held._torch.topk

    def slow_topk(*arguments):
        searching.set()
        assert go_on.wait(5)
        return topk(*arguments)

    monkeypatch.setattr(held._torch, "topk", slow_topk)
    with ThreadPoolExecutor(2) as pool:
        search = pool.submit(held.nearest, query, 5)
        assert searching.wait(5)
        release = pool.submit(held.release)
        with pytest.raises(FutureTimeoutError):
            release.result(timeout=0.1)
        go_on.set()
        release.result(timeout=5)
        assert search.done() and len(search.result()[0]) == 5
    with pytest.raises(RuntimeError, match="released"):
        held.nearest(query, 5)
