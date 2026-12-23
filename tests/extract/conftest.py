"""Fixtures for extraction pipeline tests.

The embedding fixtures import the embeddings module only when used: it needs
sentence-transformers, which a run of the parser tests alone may not have.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from lean_explore.config import Config
from lean_explore.extract import update as update_module
from lean_explore.extract.docgen.parser import Extraction
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    REGISTRY_FILES,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.source import parse_worker
from tests.extract.builders import FakeEmbeddingClient
from tests.extract.source.fixtures import FAILING_WORKER
from tests.extract.update_builders import VERSIONS


@pytest.fixture
def previous_runs(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """Point Config's data and cache directories at empty temporary directories.

    Returns:
        Tuple of (data_directory, cache_directory) where tests can place
        lean_explore.db files from "previous extraction runs".
    """
    data_directory = tmp_path / "data"
    cache_directory = tmp_path / "cache"
    data_directory.mkdir()
    cache_directory.mkdir()
    monkeypatch.setattr(Config, "DATA_DIRECTORY", data_directory)
    monkeypatch.setattr(Config, "CACHE_DIRECTORY", cache_directory)
    return data_directory, cache_directory


@pytest.fixture
def registry() -> Iterator[dict[str, PackageConfig]]:
    """Give the package registry to a test that replaces it, and restore it."""
    built_in = dict(PACKAGE_REGISTRY)
    REGISTRY_FILES.clear()
    UNREAD_REGISTRY_FILES.clear()
    yield PACKAGE_REGISTRY
    REGISTRY_FILES.clear()
    UNREAD_REGISTRY_FILES.clear()
    PACKAGE_REGISTRY.clear()
    PACKAGE_REGISTRY.update(built_in)


@pytest.fixture
def sources(monkeypatch):
    """Set what the update finds: the parsed declarations and the versions."""
    found = {"declarations": [], "versions": dict(VERSIONS), "parses": 0}

    def extract(lean_root):
        found["parses"] += 1
        return Extraction(list(found["declarations"]))

    monkeypatch.setattr(update_module, "extract_all_packages", extract)
    monkeypatch.setattr(update_module, "incomplete_checkouts", lambda *_: {})
    monkeypatch.setattr(
        update_module, "current_versions", lambda root: found["versions"]
    )
    return found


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
    from lean_explore.extract import embeddings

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
    from lean_explore.extract import embeddings

    client = FakeEmbeddingClient()

    def create(**kwargs):
        client.init_kwargs = kwargs
        return client

    monkeypatch.setattr(embeddings, "EmbeddingClient", create)
    return client


@pytest.fixture
def no_embedder(monkeypatch):
    """Fail the test if an embedding client is created."""
    from lean_explore.extract import embeddings

    def fail(**kwargs):
        raise AssertionError("EmbeddingClient should not be created")

    monkeypatch.setattr(embeddings, "EmbeddingClient", fail)


@pytest.fixture
def parser_that_can_fail(monkeypatch):
    """Make the parser fail on packages with an ``UNREADABLE`` file."""
    command = [sys.executable, "-c", FAILING_WORKER]
    monkeypatch.setattr(parse_worker, "default_worker_command", lambda: command)
