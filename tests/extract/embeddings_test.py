"""Tests for embedding generation.

The pipeline tests run generate_embeddings against SQLite database files with a
fake embedding client and check what ends up stored in the database.
"""

import asyncio
import sqlite3
import struct
from contextlib import closing

import numpy as np
import pytest

from lean_explore.extract import embeddings
from lean_explore.extract.embeddings import (
    _load_embedding_caches,
    generate_embeddings,
)
from tests.extract.builders import (
    FakeEmbeddingClient,
    create_database,
    fake_vector,
    load_by_name,
    make_declaration,
    write_database,
)

CACHED_VECTOR = [0.5, -0.25, 0.125, 2.0]


class _Created(list):
    """The fake clients created, with settings for the next ones by position."""

    delays: list[float] = []
    failing: list[bool] = []


class _FailingEmbeddingClient(FakeEmbeddingClient):
    async def embed_array(self, texts):
        raise RuntimeError("out of memory")


@pytest.fixture
def embedders(monkeypatch) -> _Created:
    """Install fake local embedding clients, one per device; return them.

    Set ``delays`` or ``failing`` on the result to slow down or fail the
    client created at each position.
    """
    created = _Created()

    def create(**kwargs):
        index = len(created)
        fails = index < len(created.failing) and created.failing[index]
        delay = created.delays[index] if index < len(created.delays) else 0
        client = (_FailingEmbeddingClient if fails else FakeEmbeddingClient)(delay)
        client.init_kwargs = kwargs
        created.append(client)
        return client

    monkeypatch.setattr(embeddings, "EmbeddingClient", create)
    return created


@pytest.fixture
def embedder(monkeypatch) -> FakeEmbeddingClient:
    """Install a fake local embedding client and record its constructor args."""
    client = FakeEmbeddingClient()

    def create(**kwargs):
        client.init_kwargs = kwargs
        return client

    monkeypatch.setattr(embeddings, "EmbeddingClient", create)
    return client


@pytest.fixture
def no_embedder(monkeypatch):
    """Fail the test if an embedding client is created."""

    def fail(**kwargs):
        raise AssertionError("EmbeddingClient should not be created")

    monkeypatch.setattr(embeddings, "EmbeddingClient", fail)


async def _embed(tmp_path, declarations, **kwargs) -> dict:
    """Run generate_embeddings on a fresh database; return stored rows."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", declarations)
    await generate_embeddings(engine, model_name="test-model", **kwargs)
    stored = await load_by_name(engine)
    await engine.dispose()
    return stored


def _informalized(*names: str) -> list:
    return [make_declaration(n, informalization=f"About {n}.") for n in names]


class TestEmbeddingCacheLoading:
    """Tests for loading embeddings from previous databases."""

    def test_first_database_wins_and_rows_without_embedding_are_ignored(self, tmp_path):
        """The cache maps informalization text to the first stored embedding."""
        first = write_database(
            tmp_path / "a.db",
            [
                make_declaration("A", informalization="Text A.", embedding=[1.0]),
                make_declaration("B", informalization="Text B."),
            ],
        )
        second = write_database(
            tmp_path / "b.db",
            [make_declaration("A2", informalization="Text A.", embedding=[9.0])],
        )

        caches = _load_embedding_caches([first, second])

        assert list(caches.by_informalization) == ["Text A."]
        assert caches.by_informalization["Text A."] == struct.pack("1f", 1.0)

    def test_corrupt_database_is_skipped(self, tmp_path):
        """Unreadable databases are skipped."""
        corrupt = tmp_path / "corrupt.db"
        corrupt.write_text("not a database")

        assert _load_embedding_caches([corrupt]).by_informalization == {}


class TestGenerateEmbeddings:
    """Tests for the embedding pipeline."""

    async def test_embeds_in_batches(self, tmp_path, previous_runs, embedder):
        """Informalizations are embedded batch_size at a time and stored."""
        stored = await _embed(
            tmp_path, _informalized("A", "B", "C"), batch_size=2, max_seq_length=64
        )

        assert [len(batch) for batch in embedder.batches] == [2, 1]
        assert embedder.init_kwargs == {
            "model_name": "test-model",
            "max_length": 64,
            "device": None,
        }
        for name, declaration in stored.items():
            assert declaration.informalization_embedding == pytest.approx(
                fake_vector(f"About {name}.")
            )

    async def test_skips_declarations_without_informalization_or_with_embedding(
        self, tmp_path, previous_runs, embedder
    ):
        """Only informalized declarations lacking an embedding are embedded."""
        declarations = [
            make_declaration("Raw"),
            make_declaration("Done", informalization="Done.", embedding=[7.0]),
            *_informalized("New"),
        ]

        stored = await _embed(tmp_path, declarations)

        assert embedder.batches == [["About New."]]
        assert stored["Raw"].informalization_embedding is None
        assert stored["Done"].informalization_embedding == [7.0]

    async def test_reuses_embeddings_by_informalization_text(
        self, tmp_path, previous_runs, embedder
    ):
        """Embeddings of identical text in previous runs are copied, not recomputed."""
        data_directory, _ = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [
                make_declaration(
                    "Old", informalization="About A.", embedding=CACHED_VECTOR
                )
            ],
        )

        stored = await _embed(tmp_path, _informalized("A", "B"))

        assert embedder.batches == [["About B."]]
        assert stored["A"].informalization_embedding == pytest.approx(CACHED_VECTOR)

    async def test_all_cached_creates_no_client(
        self, tmp_path, previous_runs, no_embedder
    ):
        """When every embedding is cached, no model is loaded."""
        data_directory, _ = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [make_declaration("A", informalization="About A.", embedding=[1.0])],
        )

        stored = await _embed(tmp_path, _informalized("A"))

        assert stored["A"].informalization_embedding == [1.0]

    async def test_nothing_to_do(self, tmp_path, previous_runs, no_embedder):
        """A database without pending declarations is left alone."""
        stored = await _embed(tmp_path, [make_declaration("Raw")])

        assert stored["Raw"].informalization_embedding is None

    async def test_limit_caps_declarations_embedded(
        self, tmp_path, previous_runs, embedder
    ):
        """Only `limit` declarations are embedded."""
        stored = await _embed(tmp_path, _informalized("A", "B", "C"), limit=2)

        embedded = [d for d in stored.values() if d.informalization_embedding]
        assert len(embedded) == 2

    async def test_embedding_server_url_uses_remote_client(
        self, tmp_path, previous_runs, no_embedder, monkeypatch
    ):
        """With a server URL, embeddings are delegated to RemoteEmbeddingClient."""
        from lean_explore.util import remote_embedding_client

        client = FakeEmbeddingClient()
        server_urls = []

        def create_remote(server_url):
            server_urls.append(server_url)
            return client

        monkeypatch.setattr(
            remote_embedding_client, "RemoteEmbeddingClient", create_remote
        )

        stored = await _embed(
            tmp_path, _informalized("A"), embedding_server_url="http://gpu:8001"
        )

        assert server_urls == ["http://gpu:8001"]
        assert stored["A"].informalization_embedding == pytest.approx(
            fake_vector("About A.")
        )


def _stored_bytes(tmp_path) -> dict[str, bytes]:
    """Read each declaration's embedding exactly as stored."""
    with sqlite3.connect(tmp_path / "run" / "lean_explore.db") as connection:
        return dict(
            connection.execute(
                "SELECT name, informalization_embedding FROM declarations"
            )
        )


class TestEmbeddingStorage:
    """Embeddings are written in bulk as BinaryEmbedding would store them."""

    async def test_bytes_match_binary_embedding(
        self, tmp_path, previous_runs, embedder
    ):
        """Generated and cached embeddings are packed float32, as before."""
        data_directory, _ = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [make_declaration("Old", informalization="About A.", embedding=[0.1])],
        )

        await _embed(tmp_path, _informalized("A", "B"))

        stored = _stored_bytes(tmp_path)
        assert stored["A"] == struct.pack("1f", 0.1)
        assert stored["B"] == struct.pack("4f", *fake_vector("About B."))

    async def test_empty_informalization_is_not_embedded(
        self, tmp_path, previous_runs, embedder
    ):
        """An empty informalization is neither embedded nor looked up."""
        declarations = [
            make_declaration("Empty", informalization=""),
            *_informalized("A"),
        ]

        stored = await _embed(tmp_path, declarations)

        assert embedder.batches == [["About A."]]
        assert stored["Empty"].informalization_embedding is None


class TestCachedData:
    """Cached data that is not float32 values is not copied."""

    @pytest.mark.parametrize("data", [b"abc", b""])
    async def test_malformed_cache_entry_is_regenerated(
        self, tmp_path, previous_runs, embedder, data
    ):
        """An entry that could not be read back is embedded again instead."""
        data_directory, _ = previous_runs
        old = data_directory / "lean_explore.db"
        write_database(
            old, [make_declaration("Old", informalization="About A.", embedding=[0.1])]
        )
        with closing(sqlite3.connect(old)) as connection:
            connection.execute(
                "UPDATE declarations SET informalization_embedding=?", (data,)
            )
            connection.commit()

        stored = await _embed(tmp_path, _informalized("A"))

        assert embedder.batches == [["About A."]]
        assert stored["A"].informalization_embedding == pytest.approx(
            fake_vector("About A.")
        )


class TestDevices:
    """Batches are shared between the devices given."""

    async def test_devices_share_the_batches(self, tmp_path, previous_runs, embedders):
        """Each device embeds some batches; each embedding reaches its own row.

        The first device is slower, so batches finish out of order.
        """
        names = ["A", "B", "C", "D", "E", "F"]
        embedders.delays = [0.05]

        stored = await _embed(
            tmp_path, _informalized(*names), batch_size=1, devices=("cuda:0", "cuda:1")
        )

        assert [client.init_kwargs["device"] for client in embedders] == [
            "cuda:0",
            "cuda:1",
        ]
        assert all(client.batches for client in embedders)
        embedded = [text for c in embedders for batch in c.batches for text in batch]
        assert sorted(embedded) == [f"About {name}." for name in names]
        for name, declaration in stored.items():
            assert declaration.informalization_embedding == pytest.approx(
                fake_vector(f"About {name}.")
            )

    @pytest.mark.parametrize(
        ("visible", "expected"),
        [(["cuda:0", "cuda:1"], ["cuda:0", "cuda:1"]), ([], [None])],
    )
    async def test_all_means_every_visible_cuda_device(
        self, tmp_path, previous_runs, embedders, monkeypatch, visible, expected
    ):
        """'all' loads the model on each visible GPU, or one device without CUDA."""
        monkeypatch.setattr(embeddings, "cuda_devices", lambda: visible)

        await _embed(tmp_path, _informalized("A"), devices=("all",))

        assert [client.init_kwargs["device"] for client in embedders] == expected


class TestFailures:
    """A failure ends the run instead of leaving it waiting."""

    async def test_encoder_failure_is_raised(
        self, tmp_path, previous_runs, monkeypatch
    ):
        """An error while embedding stops every device and reaches the caller."""

        class Failing(FakeEmbeddingClient):
            async def embed_array(self, texts):
                if self.batches:
                    raise RuntimeError("out of memory")
                return await super().embed_array(texts)

        monkeypatch.setattr(embeddings, "EmbeddingClient", lambda **kwargs: Failing())

        with pytest.raises(RuntimeError, match="out of memory"):
            await asyncio.wait_for(
                _embed(
                    tmp_path,
                    _informalized(*"ABCDEF"),
                    batch_size=1,
                    devices=("cuda:0", "cuda:1"),
                ),
                timeout=10,
            )

    async def test_write_failure_is_raised(
        self, tmp_path, previous_runs, embedders, monkeypatch
    ):
        """An error while writing stops the devices waiting to hand over work."""

        async def fail(session, embeddings):
            raise RuntimeError("disk full")

        monkeypatch.setattr(embeddings, "_write_embeddings", fail)

        with pytest.raises(RuntimeError, match="disk full"):
            await asyncio.wait_for(
                _embed(tmp_path, _informalized(*"ABCDEFGH"), batch_size=1),
                timeout=10,
            )

    async def test_running_model_calls_end_before_the_error_is_raised(
        self, tmp_path, previous_runs, embedders, monkeypatch
    ):
        """A device failing does not leave another one's model call running."""
        embedders.delays = [0.05]
        embedders.failing = [False, True]

        with pytest.raises(RuntimeError, match="out of memory"):
            await _embed(
                tmp_path,
                _informalized("A", "B"),
                devices=("cuda:0", "cuda:1"),
                batch_size=1,
            )

        assert embedders[0].finished == 1

    @pytest.mark.parametrize("returned", [1, 3])
    async def test_wrong_number_of_embeddings_is_refused(
        self, tmp_path, previous_runs, monkeypatch, returned
    ):
        """A reply with too few or too many rows is an error, not a misfit."""

        class Wrong(FakeEmbeddingClient):
            async def embed_array(self, texts):
                vectors = await super().embed_array(texts)
                return np.resize(vectors, (returned, vectors.shape[1]))

        monkeypatch.setattr(embeddings, "EmbeddingClient", lambda **kwargs: Wrong())

        with pytest.raises(ValueError, match="Expected 2 embeddings"):
            await _embed(tmp_path, _informalized("A", "B"))

    async def test_devices_and_a_server_cannot_be_combined(
        self, tmp_path, previous_runs, no_embedder
    ):
        """The conflict is refused before anything is read or written."""
        with pytest.raises(ValueError, match="server"):
            await _embed(
                tmp_path,
                _informalized("A"),
                embedding_server_url="http://server",
                devices=("cuda:0",),
            )

    async def test_write_failure_with_a_full_queue_is_raised(
        self, tmp_path, previous_runs, embedders, monkeypatch
    ):
        """A write that fails after the queue fills up does not hang the run."""

        async def fail_slowly(session, embeddings):
            await asyncio.sleep(0.05)  # Meanwhile every batch is embedded.
            raise RuntimeError("disk full")

        monkeypatch.setattr(embeddings, "_write_embeddings", fail_slowly)

        with pytest.raises(RuntimeError, match="disk full"):
            await asyncio.wait_for(
                _embed(tmp_path, _informalized(*"ABC"), batch_size=1), timeout=5
            )
