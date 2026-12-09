"""Tests for how the embeddings step ends when something goes wrong.

A failure, or a cancellation, must reach the caller without leaving the run
waiting or a model call still running.
"""

import asyncio

import numpy as np
import pytest

from lean_explore.extract import embeddings
from tests.extract.builders import (
    FakeEmbeddingClient,
    embed_new_database,
    informalized,
)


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
                embed_new_database(
                    tmp_path,
                    informalized(*"ABCDEF"),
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
                embed_new_database(tmp_path, informalized(*"ABCDEFGH"), batch_size=1),
                timeout=10,
            )

    async def test_running_model_calls_end_before_the_error_is_raised(
        self, tmp_path, previous_runs, embedders, monkeypatch
    ):
        """A device failing does not leave another one's model call running."""
        embedders.delays = [0.05]
        embedders.failing = [False, True]

        with pytest.raises(RuntimeError, match="out of memory"):
            await embed_new_database(
                tmp_path,
                informalized("A", "B"),
                devices=("cuda:0", "cuda:1"),
                batch_size=1,
            )

        assert embedders[0].finished == 1

    @pytest.mark.parametrize("shape", [(1, 4), (3, 4), (2, 3), (2,)])
    async def test_reply_of_the_wrong_shape_is_refused(
        self, tmp_path, previous_runs, monkeypatch, shape
    ):
        """Too few or too many rows, or rows of another size, are an error."""

        class Wrong(FakeEmbeddingClient):
            async def embed_array(self, texts):
                return np.resize(await super().embed_array(texts), shape)

        monkeypatch.setattr(embeddings, "EmbeddingClient", lambda **kwargs: Wrong())

        with pytest.raises(ValueError, match="Expected 2 embeddings of 4 values"):
            await embed_new_database(tmp_path, informalized("A", "B"))

    @pytest.mark.parametrize(
        "settings",
        [
            {"embedding_server_url": "http://server", "devices": ("cuda:0",)},
            {"batch_size": 0},
        ],
    )
    async def test_invalid_settings_are_refused_first(
        self, tmp_path, previous_runs, no_embedder, monkeypatch, settings
    ):
        """Invalid settings are refused before anything is read or written."""

        def fail():
            raise AssertionError("the cache should not be read")

        monkeypatch.setattr(embeddings, "discover_database_files", fail)

        with pytest.raises(ValueError, match="server|batch size"):
            await embed_new_database(tmp_path, informalized("A"), **settings)

    async def test_a_cancelled_model_call_ends_the_run(
        self, tmp_path, previous_runs, monkeypatch
    ):
        """A call cancelled elsewhere, as by an executor shutting down, is an error."""

        class Cancelled(FakeEmbeddingClient):
            async def embed_array(self, texts):
                raise asyncio.CancelledError

        monkeypatch.setattr(embeddings, "EmbeddingClient", lambda **kwargs: Cancelled())

        with pytest.raises(RuntimeError, match="cancelled"):
            await asyncio.wait_for(
                embed_new_database(tmp_path, informalized("A", "B")), timeout=5
            )

    async def test_cancelling_twice_still_waits_for_running_model_calls(
        self, tmp_path, previous_runs, embedders
    ):
        """No model call is still running once a cancelled run has ended."""
        embedders.delays = [0.3]
        run = asyncio.ensure_future(embed_new_database(tmp_path, informalized("A")))
        while not (embedders and embedders[0].batches):
            await asyncio.sleep(0.01)

        run.cancel()
        await asyncio.sleep(0.01)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

        assert embedders[0].finished == 1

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
                embed_new_database(tmp_path, informalized(*"ABC"), batch_size=1),
                timeout=5,
            )
