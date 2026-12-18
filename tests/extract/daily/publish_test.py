"""Tests for the publish run: verify, embed what is new, switch, roll back.

Versions are received as a build would send them, a database and its
manifest, and published with a fake embedding model. FAISS k-means training
crashes on macOS when torch's OpenMP runtime is already loaded (other test
modules import torch), so the test that builds real indices publishes in a
fresh interpreter; the others replace the index step.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

import lean_explore
from lean_explore.extract.daily import publish as publish_module
from lean_explore.extract.daily.manifest import Manifest, read_manifest, write_manifest
from lean_explore.extract.daily.publish import (
    PublishError,
    PublishOptions,
    failure_marker,
    run_publish,
    stage_received,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    current_version,
    list_versions,
    previous_version,
    rollback,
)
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from tests.extract.builders import make_declaration, write_database

FIRST, SECOND = "20261201_030000", "20261202_030000"

PUBLISH_SCRIPT = """
import asyncio, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import faiss, numpy as np
from lean_explore.extract import embeddings
from lean_explore.extract.daily.publish import PublishOptions, run_publish
from lean_explore.extract.daily.settings import load_publish_settings

faiss.get_num_gpus = lambda: 0  # Some macOS wheels report a GPU but lack GpuIndex
texts = []

class Client:
    model_name = "fake-embedding-model"
    def __init__(self, **kwargs):
        pass
    async def embed_array(self, batch):
        texts.extend(batch)
        raw = [list(hashlib.sha256(text.encode()).digest()[:16]) for text in batch]
        vectors = np.array(raw, dtype=np.float32) - 127.5
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    async def embedding_dimension(self):
        return 16
    async def embed(self, batch):
        return SimpleNamespace(embeddings=(await self.embed_array(batch)).tolist())
    def close(self):
        pass

embeddings.EmbeddingClient = Client
settings = load_publish_settings(Path(sys.argv[1]))
options = PublishOptions(health_check=lambda url, timeout: None)
result = asyncio.run(run_publish(settings, options))
print(json.dumps({"status": result.status, "counts": result.counts, "texts": texts}))
"""


def receive(incoming: Path, version: str, names: list[str]) -> Manifest:
    """Put a version in the incoming directory, as a transfer leaves it."""
    shutil.rmtree(incoming, ignore_errors=True)
    rows = [make_declaration(n, informalization=f"About {n}.") for n in names]
    write_database(incoming / "lean_explore.db", rows)
    manifest = Manifest(
        version=version,
        previous_version=None,
        created_at="2026-12-01T03:00:00+00:00",
        packages=[],
        counts={"declarations": len(names)},
    )
    write_manifest(incoming, manifest)
    return manifest


@pytest.fixture
def settings(tmp_path) -> PublishSettings:
    """Publish settings whose switch command records each call."""
    calls = tmp_path / "switches.log"
    command = [sys.executable, "-c", f"open({str(calls)!r}, 'a').write('x')"]
    return PublishSettings(
        index_root=tmp_path / "index",
        switch_command=command,
        health_url="http://backend.invalid/health",
    )


@pytest.fixture
def indexed(monkeypatch) -> list[Path | None]:
    """Replace the embedding and index step; record each live database given."""
    live_databases: list[Path | None] = []

    async def embed_and_index(staging, settings, live_database):
        live_databases.append(live_database)
        (staging / "indexed").write_text("yes")

    monkeypatch.setattr(publish_module, "embed_and_index", embed_and_index)
    monkeypatch.setattr(publish_module, "check_indices", lambda staging: {"names": 2})
    return live_databases


def switch_count(settings: PublishSettings) -> int:
    """Count how often the switch command ran."""
    log = settings.index_root.parent / "switches.log"
    return len(log.read_text()) if log.exists() else 0


def healthy(url: str, timeout: int) -> None:
    """Health check that always passes."""


def unhealthy(url: str, timeout: int) -> None:
    """Health check that always fails."""
    raise PublishError("backend did not answer")


async def publish(settings, check=healthy, **options):
    """Publish whatever was received."""
    return await run_publish(settings, PublishOptions(health_check=check, **options))


async def test_nothing_received_means_nothing_to_do(settings, indexed):
    """A run with an empty incoming directory does nothing."""
    result = await publish(settings)
    assert result.status == "nothing" and indexed == []


async def test_received_version_is_made_live(settings, indexed):
    """A version is verified, indexed, moved into place and switched to."""
    receive(settings.incoming, FIRST, ["A", "B"])

    result = await publish(settings)

    root = settings.index_root
    assert (result.status, result.version) == ("published", FIRST)
    assert indexed == [None]
    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert switch_count(settings) == 1
    manifest = read_manifest(root / "current")
    assert manifest.stage == "published" and manifest.counts["names"] == 2
    assert set(manifest.files) == {"lean_explore.db", "indexed"}
    assert not (root / "staging" / FIRST).exists()
    # The received copy stays, as the basis of the next transfer.
    assert (settings.incoming / "lean_explore.db").is_file()

    again = await publish(settings)
    assert again.status == "nothing" and switch_count(settings) == 1


async def test_second_version_reuses_the_live_one(settings, indexed):
    """The live database is the embedding cache unless reuse is switched off."""
    receive(settings.incoming, FIRST, ["A", "B"])
    await publish(settings)
    receive(settings.incoming, SECOND, ["A", "B", "C"])

    result = await publish(settings)

    root = settings.index_root
    assert indexed == [None, root / "versions" / FIRST / "lean_explore.db"]
    assert (result.switch.before, result.switch.after) == (FIRST, SECOND)
    assert (current_version(root), previous_version(root)) == (SECOND, FIRST)


async def test_unhealthy_backend_rolls_back_and_marks_the_version(settings, indexed):
    """A version the backend fails on is undone and left alone until retried."""
    receive(settings.incoming, FIRST, ["A", "B"])
    await publish(settings)
    receive(settings.incoming, SECOND, ["A", "B", "C"])

    with pytest.raises(PublishError, match=f"Rolled back to {FIRST}"):
        await publish(settings, check=unhealthy)

    root = settings.index_root
    assert current_version(root) == FIRST
    assert switch_count(settings) == 3
    assert failure_marker(root, SECOND).exists()
    assert list_versions(root) == [FIRST] and previous_version(root) is None

    skipped = await publish(settings)
    assert skipped.status == "nothing"
    retried = await publish(settings, retry=True)
    assert retried.status == "published" and current_version(root) == SECOND


async def test_failing_switch_command_rolls_back(settings, indexed):
    """A switch command that fails leaves the earlier version live."""
    receive(settings.incoming, FIRST, ["A", "B"])
    await publish(settings)
    receive(settings.incoming, SECOND, ["A", "B", "C"])
    failing = [sys.executable, "-c", "raise SystemExit(3)"]

    with pytest.raises(PublishError, match="Switch command failed"):
        await publish(replace(settings, switch_command=failing))

    assert current_version(settings.index_root) == FIRST
    assert list_versions(settings.index_root) == [FIRST]


async def test_damaged_transfer_is_refused(settings, indexed):
    """A received database that does not match its manifest is not published."""
    receive(settings.incoming, FIRST, ["A", "B"])
    database = settings.incoming / "lean_explore.db"
    data = bytearray(database.read_bytes())
    data[-1] ^= 0xFF
    database.write_bytes(bytes(data))

    with pytest.raises(PublishError, match="does not match its checksum"):
        await publish(settings)

    assert indexed == []
    assert current_version(settings.index_root) is None
    assert list_versions(settings.index_root) == []
    assert failure_marker(settings.index_root, FIRST).exists()


async def test_manifest_naming_another_path_is_refused(settings, indexed):
    """A version name that is a path never reaches the index root."""
    receive(settings.incoming, FIRST, ["A"])
    path = settings.incoming / "manifest.json"
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "version": "../../outside"}))

    with pytest.raises(ValueError, match="version"):
        await publish(settings)

    assert not (settings.index_root / "staging").exists()


def test_only_listed_files_are_staged(settings):
    """A file the manifest does not list is not part of the version."""
    receive(settings.incoming, FIRST, ["A"])
    manifest = read_manifest(settings.incoming)
    (settings.incoming / "extra.sh").write_text("echo")

    staging = stage_received(settings.incoming, settings.index_root, manifest)

    assert [path.name for path in staging.iterdir()] == ["lean_explore.db"]


async def test_second_run_at_once_is_refused(settings, indexed):
    """A run that finds another on the index root does nothing."""
    receive(settings.incoming, FIRST, ["A"])
    with run_lock(settings.index_root, "index publish"):
        with pytest.raises(ExtractionBusyError, match="index publish"):
            await publish(settings)
    assert indexed == []


async def test_rollback_and_back(settings, indexed):
    """A rollback makes the previous version live, and a second one undoes it."""
    receive(settings.incoming, FIRST, ["A", "B"])
    await publish(settings)
    receive(settings.incoming, SECOND, ["A", "B", "C"])
    await publish(settings)
    root = settings.index_root

    rollback(root)
    assert (current_version(root), previous_version(root)) == (FIRST, SECOND)
    rollback(root)
    assert (current_version(root), previous_version(root)) == (SECOND, FIRST)


def run_publish_script(settings_file: Path) -> dict:
    """Publish in a fresh interpreter and return the script's summary."""
    source = str(Path(lean_explore.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": source}
    completed = subprocess.run(
        [sys.executable, "-c", PUBLISH_SCRIPT, str(settings_file)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_real_indices_are_built_and_only_new_text_is_embedded(tmp_path):
    """Two versions are embedded, indexed and checked with the real index step."""
    pytest.importorskip("faiss")
    root = tmp_path / "index"
    settings_file = tmp_path / "publish.json"
    settings_file.write_text(json.dumps({"index_root": str(root)}))
    names = [f"D{index}" for index in range(300)]

    receive(root / "incoming", FIRST, names)
    first = run_publish_script(settings_file)
    receive(root / "incoming", SECOND, [*names, "Extra"])
    second = run_publish_script(settings_file)

    assert first["status"] == "published" and len(first["texts"]) == 300
    assert first["counts"]["vectors"] == 300 == first["counts"]["names"]
    assert second["texts"] == ["About Extra."]
    assert second["counts"]["vectors"] == 301
    live = root / "current"
    assert live.resolve() == (root / "versions" / SECOND).resolve()
    for name in (
        "informalization_faiss.index",
        "informalization_faiss_ids_map.json",
        "bm25_ids_map.json",
        "bm25_name_raw",
        "bm25_name_spaced",
        "text_index",
    ):
        assert (live / name).exists(), name
    manifest = read_manifest(live)
    assert "informalization_faiss.index" in manifest.files
    with closing(sqlite3.connect(live / "lean_explore.db")) as connection:
        embedded = connection.execute(
            "SELECT count(*) FROM declarations "
            "WHERE informalization_embedding IS NOT NULL"
        ).fetchone()[0]
    assert embedded == 301
