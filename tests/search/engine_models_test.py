"""Tests for how an engine loads, protects and closes its models."""

import asyncio
import os
import threading
from pathlib import Path

import pytest

from lean_explore import util
from lean_explore.search import gpu_vectors
from lean_explore.search.engine import SearchEngine
from tests.search.conftest import FakeEmbeddingClient, fake_embed
from tests.search.style_fixtures import (  # noqa: F401  (autouse fixtures)
    _clean_environment,
    _tree_model_source,
)
from tests.search.style_helpers import FakeRerankerClient as FakeReranker
from tests.search.style_helpers import _engine, _names


class ClosableClient(FakeEmbeddingClient):
    """An embedding client that records that it was closed."""

    closed = stopped = False

    def __init__(self, **options):
        """Accept the options of the real client."""
        super().__init__()

    def stop(self) -> None:
        """Record the call."""
        self.stopped = True

    def close(self) -> None:
        """Record the call."""
        self.closed = True


def _plain_engine(search_data, **options) -> SearchEngine:
    """An engine that has to load its own models."""
    return SearchEngine(
        db_url=search_data.db_url, data_directory=search_data.directory, **options
    )


async def test_close_closes_the_engines_own_model_only(search_data, monkeypatch):
    """A client the engine was given belongs to whoever made it."""
    monkeypatch.setattr(util, "EmbeddingClient", ClosableClient)
    given = ClosableClient()
    owner = _plain_engine(search_data)
    borrower = _plain_engine(search_data, embedding_client=given)
    own = owner.embedding_client
    assert borrower.embedding_client is given

    await owner.close()
    await borrower.close()

    assert own.closed and not given.closed


async def test_close_gives_the_gpu_memory_back(search_data, tree_files, monkeypatch):
    """A closed engine holds no vectors on the device."""
    monkeypatch.setattr(gpu_vectors, "_device_with", lambda needed: "cpu")
    engine = _engine(search_data, tree_files)
    await _names(engine, "Nat.add", ranking="tree")
    held = engine.indexes._gpu_vectors
    assert held is not None

    await engine.close()

    assert engine.indexes._gpu_vectors is None and held._matrix is None


@pytest.mark.parametrize("model", ["EmbeddingClient", "RerankerClient"])
def test_a_model_takes_the_memory_of_the_vectors(search_data, monkeypatch, model):
    """A model that does not fit on the GPU is loaded once more without them."""
    monkeypatch.setattr(gpu_vectors, "_device_with", lambda needed: "cpu")
    engine = _plain_engine(search_data)
    assert engine.indexes.use_gpu()
    held = []

    class Hungry(ClosableClient):
        def __init__(self, **options):
            super().__init__()
            held.append(engine.indexes._gpu_vectors is not None)
            if held[-1]:
                raise RuntimeError("CUDA out of memory. Tried to allocate 3.00 GiB")

    monkeypatch.setattr(util, model, Hungry)
    wanted = "embedding_client" if model == "EmbeddingClient" else "reranker_client"

    assert isinstance(getattr(engine, wanted), Hungry) and held == [True, False]


def test_other_errors_of_a_model_are_not_retried(search_data, monkeypatch):
    """Without vectors to give back, or for another reason, loading fails."""
    engine, attempts = _plain_engine(search_data), []

    class Broken:
        def __init__(self, **options):
            attempts.append(options)
            raise RuntimeError(message)

    monkeypatch.setattr(util, "EmbeddingClient", Broken)
    for message in ("CUDA out of memory", "no such model"):
        with pytest.raises(RuntimeError, match=message):
            _ = engine.embedding_client
    assert len(attempts) == 2


async def test_models_are_loaded_before_the_vectors(
    search_data, tree_files, monkeypatch
):
    """The first search, or preload, leaves the models their memory."""
    events = []

    class Loading(ClosableClient):
        def __init__(self, **options):
            super().__init__()
            events.append("model")

    def device(needed):
        events.append("vectors")
        return None

    monkeypatch.setattr(util, "EmbeddingClient", Loading)
    monkeypatch.setattr(gpu_vectors, "_device_with", device)
    options = {
        "text_index_path": tree_files / "text_index",
        "tree_model_path": tree_files / "tree_ranker.txt",
        "default_ranking": "tree",
    }
    for preload in (True, False):
        engine = _plain_engine(search_data, **options)
        if preload:
            await asyncio.to_thread(engine.preload)
        await _names(engine, "Nat.add")
        await engine.close()

    assert events == ["model", "vectors"] * 2


async def test_a_failed_search_leaves_no_work_behind(
    search_data, tree_files, monkeypatch
):
    """When the embedding fails, name and text searches still queued are dropped."""
    monkeypatch.setenv("LEAN_EXPLORE_LEXICAL_WORKERS", "1")
    engine = _engine(search_data, tree_files)
    stage, ran, release = engine._first_stages["tree"], [], threading.Event()
    await _names(engine, "Nat.add", ranking="tree")  # Load everything.
    busy = asyncio.ensure_future(engine._in_lexical_worker(release.wait, 5))
    await asyncio.sleep(0.05)

    async def fail(texts, is_query=False):
        await asyncio.sleep(0.05)  # Both searches are queued by now.
        raise RuntimeError("no embedding")

    monkeypatch.setattr(engine.embedding_client, "embed", fail)
    monkeypatch.setattr(stage, "_name_channel", lambda *a: ran.append("name"))
    monkeypatch.setattr(stage, "_text_channel", lambda *a: ran.append("text"))
    with pytest.raises(RuntimeError, match="no embedding"):
        await _names(engine, "Nat.add", ranking="tree")
    release.set()  # At once: the queued work is withdrawn already.
    await busy
    await engine._in_lexical_worker(int)  # After anything queued before it.
    await engine.close()

    assert ran == []


async def test_a_database_in_memory_is_read_through_its_own_engine(search_data):
    """A URI can name a database that no second connection pool would see."""
    from lean_explore.models import Declaration
    from lean_explore.models.search_db import Base

    engine = SearchEngine(
        db_url="sqlite+aiosqlite:///file:shared?mode=memory&uri=true",
        data_directory=search_data.directory,
        embedding_client=FakeEmbeddingClient(),
    )
    async with engine.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await connection.execute(
            Declaration.__table__.insert().values(
                id=1, name="Nat.add", module="Nat", source_text="", source_link=""
            )
        )
        await connection.commit()

    found = await engine.get_by_name("Nat.add")
    await engine.close()

    assert found is not None and found.id == 1


def test_fake_vectors_are_normalized():
    """The stand-in embeddings behave like the model's."""
    assert abs(float(fake_embed("prime") @ fake_embed("prime")) - 1) < 1e-5


async def test_a_relative_database_path_stays_where_it_was(
    search_data, tmp_path, monkeypatch
):
    """Changing the working directory does not change the database."""
    file = search_data.db_url.split("///", 1)[1]
    monkeypatch.chdir(Path(file).parent)
    engine = SearchEngine(
        db_url=f"sqlite+aiosqlite:///{Path(file).name}",
        data_directory=search_data.directory,
        embedding_client=FakeEmbeddingClient(),
    )
    monkeypatch.chdir(tmp_path)

    found = await engine.get_by_name("Nat.add")
    await engine.close()

    assert found is not None


async def test_the_tree_check_reads_the_same_database(
    search_data, tmp_path, monkeypatch
):
    """The text index is compared with the database the engine reads."""
    file = Path(search_data.db_url.split("///", 1)[1])
    monkeypatch.chdir(file.parent)
    engine = SearchEngine(
        db_url=f"sqlite+aiosqlite:///{file.name}", data_directory=search_data.directory
    )
    before = engine._database_fingerprint()
    monkeypatch.chdir(tmp_path)

    assert engine._database_fingerprint() == before
    await engine.close()


async def test_a_read_only_uri_is_read_by_the_one_thread(search_data):
    """A URI that names a file serves every event loop, as its path does."""
    file = search_data.db_url.split("///", 1)[1]
    engine = SearchEngine(
        db_url=f"sqlite+aiosqlite:///file:{file}?mode=ro&immutable=1&uri=true",
        data_directory=search_data.directory,
        embedding_client=FakeEmbeddingClient(),
    )

    found = await engine.get_by_name("Nat.add")

    assert found is not None and "lean-explore-database" in engine._pools
    await engine.close()


async def test_a_forked_process_is_refused_and_not_left_waiting(
    search_data, monkeypatch
):
    """An engine used before the fork has no threads in the child; a new one does."""
    used, unused = (
        _plain_engine(search_data, embedding_client=FakeEmbeddingClient())
        for _ in range(2)
    )
    assert await used.get_by_name("Nat.add") is not None
    process = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: process + 1)

    used._embedding_client = None  # As if the parent was still loading it.
    with used._lifecycle_lock, used._tree_lock, used._client_lock:
        for cold in ("embedding_client", "reranker_client"):
            with pytest.raises(RuntimeError, match="forked"):
                getattr(used, cold)
        with pytest.raises(RuntimeError, match="forked"):
            await used.get_by_name("Nat.add")
        with pytest.raises(RuntimeError, match="forked"):
            used.preload()
        with pytest.raises(RuntimeError, match="forked"):
            await used.close()
    assert await unused.get_by_name("Nat.add") is not None
    await unused.close()
    monkeypatch.undo()
    await used.close()


@pytest.mark.parametrize("ranking", ["tree", "reranker"])
async def test_a_search_takes_the_memory_of_the_vectors(
    search_data, tree_files, monkeypatch, ranking
):
    """A model that runs out of memory while it works runs again without them."""
    monkeypatch.setattr(gpu_vectors, "_device_with", lambda needed: "cpu")
    engine = _engine(search_data, tree_files)
    expected = await _names(engine, "Nat.add", ranking=ranking)
    engine.indexes.use_gpu()
    name = "embed" if ranking == "tree" else "rerank"
    client = engine.embedding_client if name == "embed" else engine.reranker_client
    work, failures = getattr(client, name), []

    async def hungry(*arguments, **options):
        if engine.indexes._gpu_vectors is not None:
            failures.append(1)
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
        return await work(*arguments, **options)

    monkeypatch.setattr(client, name, hungry)

    assert await _names(engine, "Nat.add", ranking=ranking) == expected
    assert failures == [1]
    await engine.close()


async def test_close_cancels_queued_queries_before_it_waits(search_data, monkeypatch):
    """The model is closed at once, not after the last busy worker."""
    monkeypatch.setattr(util, "EmbeddingClient", ClosableClient)
    engine, release = _plain_engine(search_data), threading.Event()
    client = engine.embedding_client
    busy = asyncio.ensure_future(engine._in_worker(release.wait, 5))
    await asyncio.sleep(0.05)
    closing = asyncio.ensure_future(engine.close())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if client.closed:
            break
    closed_while_busy = client.closed and not busy.done()
    release.set()
    await closing
    await busy

    assert closed_while_busy


async def test_a_model_that_loads_during_close_is_closed(search_data, monkeypatch):
    """A search that was loading a model does not leave it running."""
    loading, go_on, made = threading.Event(), threading.Event(), []

    class Slow(ClosableClient):
        def __init__(self, **options):
            super().__init__()
            made.append(self)
            loading.set()
            assert go_on.wait(5)

    monkeypatch.setattr(util, "EmbeddingClient", Slow)
    engine = _plain_engine(search_data)
    client = asyncio.ensure_future(asyncio.to_thread(lambda: engine.embedding_client))
    await asyncio.to_thread(loading.wait, 5)
    closing = asyncio.ensure_future(engine.close())
    await asyncio.sleep(0.1)
    assert not closing.done()  # It waits for the model, to close it.
    go_on.set()
    await closing

    with pytest.raises(RuntimeError, match="closed"):
        await client
    assert made[0].closed


async def test_every_model_is_stopped_before_one_is_waited_for(
    search_data, monkeypatch
):
    """The second model embeds nothing while the first one finishes."""
    stopped_at_close = []

    class Client(ClosableClient):
        def close(self) -> None:
            stopped_at_close.append([c.stopped for c in clients])

    monkeypatch.setattr(util, "EmbeddingClient", Client)
    engine = _plain_engine(search_data)
    clients = [engine._load_embedding_client() for _ in range(2)]

    await engine.close()

    assert stopped_at_close == [[True, True]] * 2


async def test_a_closed_engine_drops_the_reranker_it_was_loading(
    search_data, monkeypatch
):
    """Its weights are not kept by whoever still holds the engine."""
    loading, go_on = threading.Event(), threading.Event()

    class Slow:
        def __init__(self, **options):
            loading.set()
            assert go_on.wait(5)

    monkeypatch.setattr(util, "RerankerClient", Slow)
    engine = _plain_engine(search_data, embedding_client=FakeEmbeddingClient())
    client = asyncio.ensure_future(asyncio.to_thread(lambda: engine.reranker_client))
    await asyncio.to_thread(loading.wait, 5)
    closing = asyncio.ensure_future(engine.close())
    await asyncio.sleep(0.05)
    go_on.set()
    await closing
    await asyncio.gather(client, return_exceptions=True)

    assert engine._reranker_client is None
    with pytest.raises(RuntimeError, match="closed"):
        _ = engine.reranker_client


@pytest.mark.parametrize("model", ["EmbeddingClient", "RerankerClient"])
async def test_a_cold_model_is_loaded_off_the_event_loop(
    search_data, monkeypatch, model
):
    """Other searches go on while the first one of a style loads its model."""
    threads = []

    class Loading(FakeEmbeddingClient if model == "EmbeddingClient" else FakeReranker):
        def __init__(self, **options):
            super().__init__()
            threads.append(threading.current_thread())

    given = {} if model == "EmbeddingClient" else {"embedding_client": ClosableClient()}
    monkeypatch.setattr(Loading, "stop", lambda self: None, raising=False)
    monkeypatch.setattr(Loading, "close", lambda self: None, raising=False)
    monkeypatch.setattr(util, model, Loading)
    engine = _plain_engine(search_data, **given)

    ranking = "fusion" if model == "EmbeddingClient" else "reranker"
    assert await _names(engine, "Nat.add", ranking=ranking)
    await engine.close()

    assert len(threads) == 1 and threads[0] is not threading.current_thread()
