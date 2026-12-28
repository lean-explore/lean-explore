"""Tests for embedding generation.

The pipeline tests run generate_embeddings against SQLite database files with a
fake embedding client and check what ends up stored in the database.
"""

import sqlite3
import struct
from contextlib import closing

import pytest

from lean_explore.extract import embeddings
from lean_explore.extract._embedding_cache import (
    load_embedding_caches as _load_embedding_caches,
)
from lean_explore.extract.embeddings import generate_embeddings
from tests.extract.builders import (
    FakeEmbeddingClient,
    create_database,
    embed_new_database,
    fake_vector,
    informalized,
    load_by_name,
    make_declaration,
    write_database,
)

CACHED_VECTOR = [0.5, -0.25, 0.125, 2.0]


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

        assert list(caches.by_text) == ["Text A."]
        assert caches.by_text["Text A."] == struct.pack("1f", 1.0)

    def test_corrupt_database_is_skipped(self, tmp_path):
        """Unreadable databases are skipped."""
        corrupt = tmp_path / "corrupt.db"
        corrupt.write_text("not a database")

        assert _load_embedding_caches([corrupt]).by_text == {}


class TestGenerateEmbeddings:
    """Tests for the embedding pipeline."""

    async def test_embeds_in_batches(self, tmp_path, previous_runs, embedder):
        """Informalizations are embedded batch_size at a time and stored."""
        stored = await embed_new_database(
            tmp_path, informalized("A", "B", "C"), batch_size=2, max_seq_length=64
        )

        assert [len(batch) for batch in embedder.batches] == [2, 1]
        assert embedder.closed  # The next step may load another model.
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
            make_declaration("Done", informalization="Done.", embedding=CACHED_VECTOR),
            *informalized("New"),
        ]

        stored = await embed_new_database(tmp_path, declarations)

        assert embedder.batches == [["About New."]]
        assert stored["Raw"].informalization_embedding is None
        assert stored["Done"].informalization_embedding == pytest.approx(CACHED_VECTOR)

    async def test_reuses_embeddings_by_text_text(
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

        stored = await embed_new_database(tmp_path, informalized("A", "B"))

        assert embedder.batches == [["About B."]]
        assert stored["A"].informalization_embedding == pytest.approx(CACHED_VECTOR)

    @pytest.mark.parametrize(("version", "embedded"), [(1, 1), (2, 0)])
    async def test_lists_are_embedded_as_sentences(
        self, tmp_path, embedder, version, embedded
    ):
        """An embedding of the lists as they are stored is not reused."""
        text = "**A.** B.\n\n**Notation**\n\n- $X$: space"
        plain, listed = informalized("Plain", "Listed")
        listed.informalization = text
        cache = write_database(
            tmp_path / "earlier.db",
            [
                make_declaration(name, informalization=each, embedding=CACHED_VECTOR)
                for name, each in (("P", "About Plain."), ("L", text))
            ],
        )

        stored = await embed_new_database(
            tmp_path,
            [plain, listed],
            cache_databases=[cache],
            cache_text_version=version,
        )

        sentences = "**A.** B. Here $X$ is space."
        assert embedder.batches == [[sentences]] * embedded
        assert stored["Plain"].informalization_embedding == pytest.approx(CACHED_VECTOR)
        assert stored["Listed"].informalization_embedding == pytest.approx(
            fake_vector(sentences) if embedded else CACHED_VECTOR
        )
        assert stored["Listed"].informalization == text

    async def test_all_cached_creates_no_client(
        self, tmp_path, previous_runs, no_embedder
    ):
        """When every embedding is cached, no model is loaded."""
        data_directory, _ = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [make_declaration("A", informalization="About A.", embedding=[1.0])],
        )

        stored = await embed_new_database(tmp_path, informalized("A"))

        assert stored["A"].informalization_embedding == [1.0]

    async def test_nothing_to_do(self, tmp_path, previous_runs, no_embedder):
        """A database without pending declarations is left alone."""
        stored = await embed_new_database(tmp_path, [make_declaration("Raw")])

        assert stored["Raw"].informalization_embedding is None

    async def test_limit_caps_declarations_embedded(
        self, tmp_path, previous_runs, embedder
    ):
        """Only `limit` declarations are embedded."""
        stored = await embed_new_database(
            tmp_path, informalized("A", "B", "C"), limit=2
        )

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

        stored = await embed_new_database(
            tmp_path, informalized("A"), embedding_server_url="http://gpu:8001"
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
            [
                make_declaration(
                    "Old", informalization="About A.", embedding=CACHED_VECTOR
                )
            ],
        )

        await embed_new_database(tmp_path, informalized("A", "B"))

        stored = _stored_bytes(tmp_path)
        assert stored["A"] == struct.pack("4f", *CACHED_VECTOR)
        assert stored["B"] == struct.pack("4f", *fake_vector("About B."))

    async def test_empty_informalization_is_not_embedded(
        self, tmp_path, previous_runs, embedder
    ):
        """An empty informalization is neither embedded nor looked up."""
        declarations = [
            make_declaration("Empty", informalization=""),
            *informalized("A"),
        ]

        stored = await embed_new_database(tmp_path, declarations)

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

        stored = await embed_new_database(tmp_path, informalized("A"))

        assert embedder.batches == [["About A."]]
        assert stored["A"].informalization_embedding == pytest.approx(
            fake_vector("About A.")
        )


class TestSizes:
    """Every embedding stored ends up the size of the model's."""

    async def test_cached_embedding_of_another_size_is_regenerated(
        self, tmp_path, previous_runs, embedder
    ):
        """A cache from another model is not mixed with this model's embeddings."""
        data_directory, _ = previous_runs
        write_database(
            data_directory / "lean_explore.db",
            [make_declaration("Old", informalization="About A.", embedding=[1.0])],
        )

        stored = await embed_new_database(tmp_path, informalized("A", "B"))

        assert sorted(text for batch in embedder.batches for text in batch) == [
            "About A.",
            "About B.",
        ]
        assert stored["A"].informalization_embedding == pytest.approx(
            fake_vector("About A.")
        )

    async def test_stored_embedding_of_another_size_is_regenerated(
        self, tmp_path, previous_runs, embedder
    ):
        """Stored embeddings of two sizes, as a failed run can leave, are mended.

        Nothing else needs an embedding, so the mixed sizes alone call for the
        model, and those not of its size are replaced.
        """
        declarations = [
            make_declaration("Done", informalization="Done.", embedding=[7.0, 8.0]),
            make_declaration("Kept", informalization="Kept.", embedding=CACHED_VECTOR),
        ]

        stored = await embed_new_database(tmp_path, declarations)

        assert embedder.batches == [["Done."]]
        assert stored["Done"].informalization_embedding == pytest.approx(
            fake_vector("Done.")
        )
        assert stored["Kept"].informalization_embedding == pytest.approx(CACHED_VECTOR)

    async def test_unreadable_stored_embedding_is_regenerated(
        self, tmp_path, previous_runs, embedder
    ):
        """Stored data that is not float32 values is replaced, even alone."""
        path = tmp_path / "run" / "lean_explore.db"
        engine = await create_database(path, informalized("Done"))
        with closing(sqlite3.connect(path)) as connection:
            connection.execute(
                "UPDATE declarations SET informalization_embedding = ?", (b"abc",)
            )
            connection.commit()

        await generate_embeddings(engine, model_name="test-model")
        stored = await load_by_name(engine)
        await engine.dispose()

        assert embedder.batches == [["About Done."]]
        assert stored["Done"].informalization_embedding == pytest.approx(
            fake_vector("About Done.")
        )

    async def test_embedding_without_text_of_another_size_is_removed(
        self, tmp_path, previous_runs, embedder
    ):
        """It cannot be generated again, and the index would read it."""
        declarations = [
            make_declaration("Bare", embedding=[7.0, 8.0]),
            *informalized("New"),
        ]

        stored = await embed_new_database(tmp_path, declarations)

        assert stored["Bare"].informalization_embedding is None
        assert stored["New"].informalization_embedding == pytest.approx(
            fake_vector("About New.")
        )


class TestDevices:
    """Batches are shared between the devices given."""

    async def test_devices_share_the_batches(self, tmp_path, previous_runs, embedders):
        """Each device embeds some batches; each embedding reaches its own row.

        The first device is slower, so batches finish out of order.
        """
        names = ["A", "B", "C", "D", "E", "F"]
        embedders.delays = [0.05]

        stored = await embed_new_database(
            tmp_path, informalized(*names), batch_size=1, devices=("cuda:0", "cuda:1")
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

        await embed_new_database(tmp_path, informalized("A"), devices=("all",))

        assert [client.init_kwargs["device"] for client in embedders] == expected


async def test_only_the_given_databases_are_a_cache(tmp_path, previous_runs, embedder):
    """Embeddings are copied from the named databases and from no other."""
    data_directory, _ = previous_runs
    old = make_declaration("Old", informalization="About A.", embedding=[9.0] * 4)
    write_database(data_directory / "lean_explore.db", [old])
    live = make_declaration("Live", informalization="About B.", embedding=[7.0] * 4)
    live_database = write_database(tmp_path / "live" / "lean_explore.db", [live])
    rows = [make_declaration(n, informalization=f"About {n}.") for n in "AB"]

    stored = await embed_new_database(tmp_path, rows, cache_databases=[live_database])

    assert embedder.batches == [["About A."]]
    assert stored["B"].informalization_embedding == [7.0] * 4


async def test_no_database_is_a_cache_when_none_is_given(
    tmp_path, previous_runs, embedder
):
    """An empty list embeds every description again."""
    data_directory, _ = previous_runs
    old = make_declaration("Old", informalization="About A.", embedding=[9.0] * 4)
    write_database(data_directory / "lean_explore.db", [old])
    rows = [make_declaration("A", informalization="About A.")]

    await embed_new_database(tmp_path, rows, cache_databases=[])

    assert embedder.batches == [["About A."]]
