"""Tests for the extraction pipeline CLI and orchestration.

The pipeline steps themselves (doc-gen4, parsing, informalization, embeddings,
indexing) are replaced with recorders so these tests exercise argument
resolution, step selection, path resolution, and orchestration order.
"""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner
from sqlalchemy import inspect

from lean_explore.config import Config
from lean_explore.extract import __main__ as pipeline
from lean_explore.extract.__main__ import (
    EmbeddingSettings,
    InformalizeSettings,
    database_url_for,
    main,
    run_pipeline,
)

NIGHTLY_ARGS = [
    "--run-doc-gen4",
    "--fresh",
    "--parse-docs",
    "--informalize",
    "--embeddings",
    "--index",
    "--embedding-server-url",
    "http://localhost:5001",
]
"""Exact invocation used by lean-explore-app's nightly update."""


def _recorder(calls: list, name: str):
    """Return an async function that records its call under ``name``."""

    async def record(*args, **kwargs):
        calls.append((name, args, kwargs))

    return record


@pytest.fixture
def data_directory(tmp_path, monkeypatch) -> Path:
    """Point extraction directories at a temporary data directory."""
    monkeypatch.setattr(Config, "DATA_DIRECTORY", tmp_path)
    return tmp_path


@pytest.fixture
def captured_pipeline(monkeypatch) -> dict:
    """Replace run_pipeline with a recorder and return the captured kwargs."""
    captured: dict = {}

    async def fake_run_pipeline(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(pipeline, "run_pipeline", fake_run_pipeline)
    return captured


def _invoke(args: list[str]):
    return CliRunner().invoke(main, args, catch_exceptions=False)


class TestCli:
    """Tests for CLI argument handling and path resolution."""

    def test_nightly_invocation(self, data_directory, captured_pipeline):
        """The nightly flags run everything in a new timestamped directory."""
        result = _invoke(NIGHTLY_ARGS)

        assert result.exit_code == 0
        (extraction_path,) = list(data_directory.iterdir())
        assert captured_pipeline["extraction_path"] == extraction_path
        assert captured_pipeline["database_url"] == database_url_for(extraction_path)
        assert captured_pipeline["run_doc_gen4"] and captured_pipeline["fresh"]
        assert all(
            captured_pipeline[step]
            for step in ("parse_docs", "informalize", "embeddings", "index")
        )
        assert captured_pipeline["embedding_server_url"] == "http://localhost:5001"

    def test_cli_defaults(self, data_directory, captured_pipeline):
        """CLI defaults are forwarded unchanged."""
        _invoke([])

        assert captured_pipeline["run_doc_gen4"] is False
        assert captured_pipeline["informalize_provider"] == "openrouter"
        assert captured_pipeline["informalize_model"] is None
        assert captured_pipeline["informalize_reasoning_effort"] is None
        assert captured_pipeline["informalize_group_size"] == 8
        # Known discrepancy: the CLI default is 10 while run_pipeline's is 100.
        assert captured_pipeline["informalize_max_concurrent"] == 10
        assert captured_pipeline["embedding_batch_size"] == 250
        assert captured_pipeline["embedding_max_seq_length"] == 512
        assert captured_pipeline["embedding_server_url"] is None
        assert captured_pipeline["embedding_devices"] == []
        assert "informalize_batch_size" not in captured_pipeline

    def test_options_forwarded(self, data_directory, captured_pipeline):
        """Model, limit, and batch options reach run_pipeline."""
        _invoke(
            [
                "--parse-docs",
                "--informalize-provider=codex",
                "--informalize-model=m",
                "--informalize-reasoning-effort=low",
                "--informalize-group-size=16",
                "--informalize-limit=5",
                "--embedding-model=e",
                "--embedding-limit=7",
                "--embedding-batch-size=3",
                "--verbose",
            ]
        )

        assert captured_pipeline["informalize_provider"] == "codex"
        assert captured_pipeline["informalize_model"] == "m"
        assert captured_pipeline["informalize_reasoning_effort"] == "low"
        assert captured_pipeline["informalize_group_size"] == 16
        assert captured_pipeline["informalize_limit"] == 5
        assert captured_pipeline["embedding_model"] == "e"
        assert captured_pipeline["embedding_limit"] == 7
        assert captured_pipeline["embedding_batch_size"] == 3
        assert captured_pipeline["verbose"] is True

    def test_later_steps_reuse_latest_extraction(
        self, data_directory, captured_pipeline
    ):
        """Without --parse-docs the newest existing extraction is reused."""
        (data_directory / "20240101_000000").mkdir()
        latest = data_directory / "20250101_000000"
        latest.mkdir()

        _invoke(["--informalize"])

        assert captured_pipeline["extraction_path"] == latest
        assert captured_pipeline["informalize"] is True
        assert captured_pipeline["parse_docs"] is False
        assert len(list(data_directory.iterdir())) == 2

    def test_update_reuses_the_latest_extraction(
        self, data_directory, captured_pipeline
    ):
        """--update changes the newest extraction and creates no directory."""
        latest = data_directory / "20250101_000000"
        latest.mkdir()

        result = _invoke(["--update", "--informalize-packages", "mathlib, flt"])

        assert result.exit_code == 0
        assert captured_pipeline["extraction_path"] == latest
        assert captured_pipeline["update"] is True
        assert captured_pipeline["parse_docs"] is False
        assert captured_pipeline["informalize"] is False
        assert captured_pipeline["informalize_packages"] == ["mathlib", "flt"]
        assert list(data_directory.iterdir()) == [latest]

    def test_embedding_devices_are_split(self, data_directory, captured_pipeline):
        """--embedding-devices is a comma-separated list."""
        (data_directory / "20250101_000000").mkdir()

        _invoke(["--embeddings", "--embedding-devices", "cuda:0, cuda:2,"])

        assert captured_pipeline["embedding_devices"] == ["cuda:0", "cuda:2"]

    def test_embedding_devices_conflict_with_a_server(
        self, data_directory, captured_pipeline
    ):
        """A server embeds on its own devices, so none can be chosen here."""
        result = _invoke(
            [
                "--embeddings",
                "--embedding-devices=all",
                "--embedding-server-url=http://localhost:5001",
            ]
        )

        assert result.exit_code != 0
        assert "cannot be used with" in result.output
        assert captured_pipeline == {}

    def test_update_is_off_by_default(self, data_directory, captured_pipeline):
        """Without flags every step runs into a new extraction, not an update."""
        _invoke([])

        assert captured_pipeline["update"] is False
        assert captured_pipeline["parse_docs"] is True
        assert captured_pipeline["informalize_packages"] == []

    def test_update_cannot_be_combined_with_parsing(
        self, data_directory, captured_pipeline
    ):
        """Parsing into a new extraction and updating one in place conflict."""
        result = _invoke(["--parse-docs", "--update"])

        assert result.exit_code != 0
        assert "cannot be combined" in result.output
        assert captured_pipeline == {}

    def test_busy_extraction_is_reported(self, data_directory, monkeypatch):
        """A run that cannot get the extraction ends with a message."""
        (data_directory / "20250101_000000").mkdir()

        async def busy(**kwargs):
            raise pipeline.ExtractionBusyError("Another run is using it")

        monkeypatch.setattr(pipeline, "run_pipeline", busy)

        result = _invoke(["--update"])

        assert result.exit_code != 0
        assert "Another run is using it" in result.output

    def test_busy_parse_leaves_no_empty_extraction(self, data_directory, monkeypatch):
        """The directory made for a parse that could not start is removed."""
        earlier = data_directory / "20250101_000000"
        earlier.mkdir()

        async def busy(**kwargs):
            raise pipeline.ExtractionBusyError("Another run is parsing")

        monkeypatch.setattr(pipeline, "run_pipeline", busy)

        result = _invoke(["--parse-docs"])

        assert result.exit_code != 0
        assert list(data_directory.iterdir()) == [earlier]

    def test_missing_extraction_is_an_error(self, data_directory, captured_pipeline):
        """Reusing an extraction when none exists fails with a clear message."""
        result = _invoke(["--index"])

        assert result.exit_code == 1
        assert "No existing extraction found" in result.output
        assert captured_pipeline == {}


@pytest.fixture
def recorded_steps(monkeypatch) -> list:
    """Replace every pipeline step with a recorder."""
    calls: list = []
    for name in (
        "_run_doc_gen4_step",
        "_run_extract_step",
        "_run_informalize_step",
        "_run_embeddings_step",
        "_run_index_step",
    ):
        monkeypatch.setattr(pipeline, name, _recorder(calls, name))
    monkeypatch.setattr(pipeline, "setup_logging", lambda verbose: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return calls


class TestRunPipeline:
    """Tests for pipeline orchestration."""

    async def test_runs_all_steps_in_order(self, tmp_path, recorded_steps):
        """doc-gen4 runs first, then the enrichment steps in pipeline order."""
        await run_pipeline(
            database_url=database_url_for(tmp_path),
            extraction_path=tmp_path,
            run_doc_gen4=True,
            fresh=True,
        )

        assert [name for name, _, _ in recorded_steps] == [
            "_run_doc_gen4_step",
            "_run_extract_step",
            "_run_informalize_step",
            "_run_embeddings_step",
            "_run_index_step",
        ]
        assert recorded_steps[0][2] == {"fresh": True}
        assert recorded_steps[-1][1][1] == tmp_path

    async def test_parsing_and_updating_cannot_be_combined(
        self, tmp_path, recorded_steps, monkeypatch
    ):
        """Parsing writes rows the update's id bookkeeping does not see."""
        monkeypatch.delenv("OPENROUTER_API_KEY")
        with pytest.raises(ValueError, match="cannot be combined"):
            await run_pipeline(
                database_url=database_url_for(tmp_path),
                extraction_path=tmp_path,
                update=True,
            )

        assert recorded_steps == []

    async def test_invalid_settings_are_refused_before_any_step(
        self, tmp_path, recorded_steps
    ):
        """Embedding devices with a server are refused before the update runs."""
        with pytest.raises(ValueError, match="server"):
            await run_pipeline(
                database_url=database_url_for(tmp_path),
                extraction_path=tmp_path,
                parse_docs=False,
                update=True,
                embedding_server_url="http://server",
                embedding_devices=("cuda:0",),
            )

        assert recorded_steps == []

    async def test_settings_passed_to_steps(self, tmp_path, recorded_steps):
        """Step settings are assembled from run_pipeline arguments."""
        await run_pipeline(
            database_url=database_url_for(tmp_path),
            extraction_path=tmp_path,
            parse_docs=False,
            index=False,
            informalize_provider="claude",
            informalize_model="m",
            informalize_reasoning_effort="low",
            informalize_group_size=4,
            informalize_limit=3,
            embedding_server_url="http://x",
        )

        informalize_args = recorded_steps[0][1]
        embeddings_args = recorded_steps[1][1]
        assert informalize_args[1] == InformalizeSettings(
            "m", 1000, 100, 3, provider="claude", reasoning_effort="low", group_size=4
        )
        assert embeddings_args[1] == EmbeddingSettings(
            "Qwen/Qwen3-Embedding-0.6B", 250, None, 512, "http://x"
        )

    async def test_creates_database_schema(self, tmp_path, recorded_steps):
        """The database file and tables exist even when no steps run."""
        await run_pipeline(
            database_url=database_url_for(tmp_path),
            extraction_path=tmp_path,
            parse_docs=False,
            informalize=False,
            embeddings=False,
            index=False,
        )

        assert recorded_steps == []
        assert (tmp_path / "lean_explore.db").exists()

    async def test_informalize_requires_api_key(
        self, tmp_path, recorded_steps, monkeypatch
    ):
        """Informalization without an API key fails before touching the DB."""
        monkeypatch.delenv("OPENROUTER_API_KEY")

        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY not set"):
            await run_pipeline(
                database_url=database_url_for(tmp_path), extraction_path=tmp_path
            )

        assert not (tmp_path / "lean_explore.db").exists()

    async def test_earlier_positional_arguments_keep_their_meaning(
        self, tmp_path, recorded_steps
    ):
        """The ninth positional argument is still the informalization model."""
        await run_pipeline(
            database_url_for(tmp_path),
            tmp_path,
            False,
            False,
            False,
            True,
            False,
            False,
            "some/model",
        )

        assert recorded_steps[0][1][1].model == "some/model"
        assert recorded_steps[0][1][1].provider == "openrouter"

    async def test_command_line_provider_needs_no_api_key(
        self, tmp_path, recorded_steps, monkeypatch
    ):
        """Only the OpenRouter provider requires the API key."""
        monkeypatch.delenv("OPENROUTER_API_KEY")

        await run_pipeline(
            database_url=database_url_for(tmp_path),
            extraction_path=tmp_path,
            informalize_provider="codex",
        )

        assert "_run_informalize_step" in [name for name, _, _ in recorded_steps]

    async def test_engine_disposed_on_error(
        self, tmp_path, recorded_steps, monkeypatch
    ):
        """The engine is disposed even when a step fails."""
        engine = AsyncMock()
        monkeypatch.setattr(pipeline, "create_async_engine", lambda *a, **k: engine)
        monkeypatch.setattr(
            pipeline, "_create_database_schema", AsyncMock(side_effect=OSError("x"))
        )

        with pytest.raises(OSError):
            await run_pipeline(database_url="unused", extraction_path=tmp_path)

        engine.dispose.assert_awaited_once()


class TestSteps:
    """Tests that each step forwards its settings to the implementation."""

    async def test_create_database_schema_idempotent(self, async_db_engine):
        """Creating the schema twice leaves the declarations table in place."""
        await pipeline._create_database_schema(async_db_engine)
        await pipeline._create_database_schema(async_db_engine)

        async with async_db_engine.connect() as connection:
            tables = await connection.run_sync(
                lambda sync: inspect(sync).get_table_names()
            )
        assert "declarations" in tables

    async def test_doc_gen4_step(self, monkeypatch):
        """The doc-gen4 step forwards the fresh flag."""
        from lean_explore.extract.docgen import build

        calls: list = []
        monkeypatch.setattr(build, "run_doc_gen4", _recorder(calls, "docgen"))
        await pipeline._run_doc_gen4_step(fresh=True)
        assert calls == [("docgen", (), {"fresh": True})]

    async def test_extract_step(self, monkeypatch):
        """The extract step passes the engine through."""
        from lean_explore.extract.docgen import parser

        calls: list = []
        monkeypatch.setattr(parser, "extract_declarations", _recorder(calls, "extract"))
        await pipeline._run_extract_step("engine")
        assert calls == [("extract", ("engine",), {})]

    async def test_informalize_step(self, monkeypatch):
        """Informalization settings map onto informalize_declarations kwargs."""
        from lean_explore.extract.informalize import pipeline as informalize

        calls: list = []
        monkeypatch.setattr(
            informalize, "informalize_declarations", _recorder(calls, "inf")
        )
        settings = InformalizeSettings("m", 10, 2, None, "codex", "none", 16)
        await pipeline._run_informalize_step("engine", settings)
        assert calls[0][2] == {
            "provider": "codex",
            "model": "m",
            "reasoning_effort": "none",
            "group_size": 16,
            "packages": (),
            "commit_batch_size": 10,
            "max_concurrent": 2,
            "limit": None,
        }

    async def test_embeddings_step(self, monkeypatch):
        """Embedding settings map onto generate_embeddings kwargs."""
        from lean_explore.extract import embeddings

        calls: list = []
        monkeypatch.setattr(embeddings, "generate_embeddings", _recorder(calls, "e"))
        settings = EmbeddingSettings("model", 8, 4, 128, "http://s")
        await pipeline._run_embeddings_step("engine", settings)
        assert calls[0][2] == {
            "model_name": "model",
            "batch_size": 8,
            "limit": 4,
            "max_seq_length": 128,
            "embedding_server_url": "http://s",
            "devices": (),
        }

    def test_embedding_settings_reject_devices_with_a_server(self):
        """Devices cannot be chosen when a server does the embedding."""
        with pytest.raises(ValueError, match="server"):
            EmbeddingSettings("model", 8, None, 128, "http://s", ("cuda:0",))

    async def test_index_step_builds_faiss_bm25_and_text(self, monkeypatch, tmp_path):
        """Every index is written into the extraction directory."""
        from lean_explore.extract import index

        calls: list = []
        monkeypatch.setattr(index, "build_faiss_indices", _recorder(calls, "faiss"))
        monkeypatch.setattr(index, "build_bm25_indices", _recorder(calls, "bm25"))
        monkeypatch.setattr(index, "build_text_index", _recorder(calls, "text"))
        await pipeline._run_index_step("engine", tmp_path)
        assert calls == [
            ("faiss", ("engine",), {"output_directory": tmp_path}),
            ("bm25", ("engine",), {"output_directory": tmp_path}),
            ("text", ("engine",), {"output_directory": tmp_path}),
        ]
