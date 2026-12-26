"""Tests that searches leave the event loop free and load once."""

import asyncio
import threading
import time

import numpy as np

from lean_explore.search.engine import SearchEngine
from lean_explore.search.text_index import (
    TextIndex,
)
from lean_explore.search.trace import capture_search_trace
from tests.search.conftest import (
    SearchData,
)
from tests.search.style_fixtures import (  # noqa: F401  (autouse fixtures)
    _clean_environment,
    _tree_model_source,
)
from tests.search.style_helpers import (
    _engine,
    _longest_pause,
    _names,
)


async def test_concurrent_tree_searches(tree_engine: SearchEngine):
    """Concurrent tree searches each get their own trace and results."""

    async def search(query):
        with capture_search_trace() as trace:
            results = await tree_engine.search(
                query, bm25_k=20, ranking="tree", limit=1
            )
        return results, trace

    (first, first_trace), (second, second_trace) = await asyncio.gather(
        search("Nat.add"), search("List.map")
    )
    assert first[0].name == "Nat.add" and second[0].name == "List.map"
    assert first_trace is not second_trace


async def test_tree_search_leaves_the_event_loop_free(
    tree_engine: SearchEngine, monkeypatch
):
    """Retrieval, features and scoring run off the loop, in worker threads."""
    stage = tree_engine._first_stages["tree"]
    channels, features, score = stage._channels, stage.features, None
    threads: set[str] = set()

    def slow_channels(*arguments):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return channels(*arguments)

    def slow_features(*arguments):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return features(*arguments)

    await _names(tree_engine, "Nat.add", ranking="tree")  # Load everything.
    score = tree_engine.tree_model.score

    def slow_score(x):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return score(x)

    monkeypatch.setattr(stage, "_channels", slow_channels)
    monkeypatch.setattr(stage, "features", slow_features)
    monkeypatch.setattr(tree_engine.tree_model, "score", slow_score)

    pause = await _longest_pause(_names(tree_engine, "Nat.add", ranking="tree"))

    assert len(threads) == 1 and threading.current_thread().name not in threads
    assert next(iter(threads)).startswith("lean-explore-search")
    assert pause < 0.15


async def test_first_tree_search_loads_off_the_event_loop(
    search_data, tree_files, monkeypatch
):
    """The first search checks and loads the tree's files in a worker."""
    from lean_explore.search import engine as engine_module

    loaded_in: list[str] = []

    class SlowTextIndex(TextIndex):
        def __init__(self, directory):
            loaded_in.append(threading.current_thread().name)
            time.sleep(0.3)
            super().__init__(directory)

    monkeypatch.setattr(engine_module, "TextIndex", SlowTextIndex)
    engine = _engine(search_data, tree_files)
    fingerprint = engine._database_fingerprint

    def slow_fingerprint():
        loaded_in.append(threading.current_thread().name)
        time.sleep(0.3)
        return fingerprint()

    monkeypatch.setattr(engine, "_database_fingerprint", slow_fingerprint)
    try:
        pause = await _longest_pause(_names(engine, "Nat.add", ranking="tree"))
    finally:
        await engine.close()

    assert len(loaded_in) == 2
    assert all(name.startswith("lean-explore-search") for name in loaded_in)
    assert pause < 0.15


async def test_concurrent_first_searches_load_once(
    search_data, tree_files, monkeypatch
):
    """Searches that arrive together share one load of the tree's files."""
    from lean_explore.search import engine as engine_module

    loads = []

    class CountingTextIndex(TextIndex):
        def __init__(self, directory):
            loads.append(directory)
            time.sleep(0.1)
            super().__init__(directory)

    monkeypatch.setattr(engine_module, "TextIndex", CountingTextIndex)
    engine = _engine(search_data, tree_files)
    try:
        results = await asyncio.gather(
            *(_names(engine, "Nat.add", ranking="tree") for _ in range(6))
        )
    finally:
        await engine.close()

    assert len(loads) == 1
    assert all(found == results[0] and found for found in results)


def test_ivf_search_does_not_change_the_shared_index(search_data: SearchData):
    """Probe counts are per query: searches in threads never touch the index."""
    import faiss

    from lean_explore.search.indexes import FAISS_PROBE_ALL, SearchIndexes

    generator = np.random.default_rng(0)
    vectors = generator.random((400, 16), dtype=np.float32)
    faiss.normalize_L2(vectors)
    quantizer = faiss.IndexFlatIP(16)
    index = faiss.IndexIVFFlat(quantizer, 16, 20, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add(vectors)
    index.nprobe = 3
    indexes = SearchIndexes(search_data.directory, faiss_nprobe=1)
    indexes._faiss_index = index
    indexes._faiss_id_map = list(range(400))
    exact = faiss.IndexFlatIP(16)
    exact.add(vectors)

    def search(i):
        query = vectors[i]
        approximate = indexes.semantic_candidates(query, 10)
        everything = indexes.semantic_candidates(query, 10, nprobe=FAISS_PROBE_ALL)
        return approximate, everything

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(search, range(200)))

    assert index.nprobe == 3
    for i, (approximate, everything) in enumerate(results):
        _, truth = exact.search(vectors[i : i + 1], 10)
        assert set(everything) == set(truth[0].tolist())
        assert set(approximate) <= set(range(400))
    assert any(set(a) != set(e) for a, e in results)


async def test_searches_during_the_first_load_leave_the_loop_free(
    search_data, tree_files, monkeypatch
):
    """While one search loads the tree's files, others never stall the loop.

    The second and third searches arrive while the first holds the load:
    they wait for it in worker threads, not on the event loop.
    """
    from lean_explore.search import engine as engine_module

    class SlowTextIndex(TextIndex):
        def __init__(self, directory):
            time.sleep(0.35)
            super().__init__(directory)

    monkeypatch.setattr(engine_module, "TextIndex", SlowTextIndex)
    engine = _engine(search_data, tree_files, default_ranking="tree")
    fingerprint = engine._database_fingerprint

    def slow_fingerprint():
        time.sleep(0.2)
        return fingerprint()

    monkeypatch.setattr(engine, "_database_fingerprint", slow_fingerprint)

    async def staggered():
        first = asyncio.ensure_future(_names(engine, "Nat.add", ranking="tree"))
        await asyncio.sleep(0.1)  # The first search is checking or loading now.
        return await asyncio.gather(
            first,
            _names(engine, "Nat.add", ranking="tree"),
            _names(engine, "Nat.add"),  # The default, resolved by fallback rules.
            _names(engine, "Nat.add", ranking="fusion"),
        )

    try:
        pause = await _longest_pause(staggered())
    finally:
        await engine.close()

    assert pause < 0.15


async def test_fusion_search_leaves_the_event_loop_free(search_data, monkeypatch):
    """The default styles' index searches run in worker threads too."""
    engine = _engine(search_data)
    names, semantic = engine.indexes.name_candidates, engine.indexes.semantic_candidates
    threads: set[str] = set()

    def slow_names(*arguments):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return names(*arguments)

    def slow_semantic(*arguments, **options):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return semantic(*arguments, **options)

    monkeypatch.setattr(engine.indexes, "name_candidates", slow_names)
    monkeypatch.setattr(engine.indexes, "semantic_candidates", slow_semantic)
    try:
        pause = await _longest_pause(_names(engine, "Nat.add"))
    finally:
        await engine.close()

    assert threads and all(t.startswith("lean-explore-search") for t in threads)
    assert pause < 0.15


async def test_bm25_runs_while_the_query_is_embedded(
    tree_engine: SearchEngine, monkeypatch
):
    """The channels that need no embedding do not wait for it."""
    await _names(tree_engine, "Nat.add", ranking="tree")  # Load everything.
    names, embed = (
        tree_engine.indexes.name_candidates,
        tree_engine.embedding_client.embed,
    )
    name_search_ran = threading.Event()

    def signalling_names(*arguments):
        assert threading.current_thread().name.startswith("lean-explore-lexical")
        name_search_ran.set()
        return names(*arguments)

    async def waiting_embed(texts, is_query=False):
        ran = await asyncio.to_thread(name_search_ran.wait, 5)
        assert ran, "the name search waited for the embedding"
        return await embed(texts, is_query=is_query)

    monkeypatch.setattr(tree_engine.indexes, "name_candidates", signalling_names)
    monkeypatch.setattr(tree_engine.embedding_client, "embed", waiting_embed)

    assert (await _names(tree_engine, "Nat.add", ranking="tree"))[0] == "Nat.add"


def test_searches_of_many_event_loops(search_data, tree_files):
    """A threaded server runs each search on a loop of its own, all at once."""
    from concurrent.futures import ThreadPoolExecutor

    engine = _engine(search_data, tree_files)
    queries = ["Nat.add", "List.map", "prime number", "compact set"] * 12

    def search(query: str) -> list[str]:
        return asyncio.run(_names(engine, query, ranking="tree"))

    try:
        expected = {query: search(query) for query in set(queries)}
        with ThreadPoolExecutor(24) as pool:
            found = list(pool.map(search, queries))
    finally:
        asyncio.run(engine.close())

    assert found == [expected[query] for query in queries]
    assert all(found)


async def test_declarations_are_read_by_one_thread_at_a_time(
    tree_engine: SearchEngine, monkeypatch
):
    """Concurrent reads of the SQLite file take turns (see _read_declarations)."""
    from lean_explore.search import engine_state

    inside, most = [], []

    class CountingSession(engine_state.Session):
        def __enter__(self):
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.01)
            return super().__enter__()

        def __exit__(self, *exception):
            inside.pop()
            return super().__exit__(*exception)

    monkeypatch.setattr(engine_state, "Session", CountingSession)
    found = await asyncio.gather(
        *(tree_engine._load_declarations([1, 2, 999]) for _ in range(12))
    )

    assert max(most) == 1
    assert all({i: d.id for i, d in each.items()} == {1: 1, 2: 2} for each in found)
    assert found[0][1].name == "Nat.add"  # Usable after its session is closed.


def test_a_model_client_is_created_once(search_data, monkeypatch):
    """Searches that arrive together do not each load the embedding model."""
    from concurrent.futures import ThreadPoolExecutor

    from lean_explore import util

    created = []

    class SlowClient:
        def __init__(self, **options):
            time.sleep(0.05)
            created.append(options)

    monkeypatch.setattr(util, "EmbeddingClient", SlowClient)
    engine = SearchEngine(
        db_url=search_data.db_url, data_directory=search_data.directory
    )
    with ThreadPoolExecutor(8) as pool:
        clients = list(pool.map(lambda _: engine.embedding_client, range(8)))

    assert len(created) == 1 and len(set(map(id, clients))) == 1
