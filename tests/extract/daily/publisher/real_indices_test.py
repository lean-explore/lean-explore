"""Tests that publish with the real embedding cache, index step and checks.

FAISS k-means training crashes on macOS when torch's OpenMP runtime is
already loaded (other test modules import torch), so each publication runs
in a fresh interpreter, with a fake embedding model.
"""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

import lean_explore
from lean_explore.extract.daily.versions import read_manifest
from tests.extract.daily.publisher.publishing import FIRST, SECOND, THIRD, receive

PUBLISH_SCRIPT = """
import asyncio, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import faiss, numpy as np
from lean_explore.extract import embeddings
from lean_explore.extract.daily.publisher import (PublishOptions, run_publish)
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
options = PublishOptions(health_check=lambda settings, version, timeout: None)
result = asyncio.run(run_publish(settings, options))
print(json.dumps({"status": result.status, "counts": result.counts, "texts": texts}))
"""

CHECK_SCRIPT = """
import json, shutil, sqlite3, sys
from pathlib import Path
import faiss
from lean_explore.extract.daily.publisher import (adopt)
from lean_explore.extract.daily.publisher import (PublishError, check_indices)
from lean_explore.extract.daily.settings import PublishSettings

faiss.get_num_gpus = lambda: 0
FAISS_INDEX = "informalization_faiss.index"
live, scratch = Path(sys.argv[1]), Path(sys.argv[2])

def damaged(name, damage):
    copy = scratch / name
    shutil.copytree(live, copy, symlinks=True)
    damage(copy)
    try:
        check_indices(copy, require_view=(name == "view"))
    except PublishError as error:
        return str(error)
    return None

def drop_row(copy):
    with sqlite3.connect(copy / "lean_explore.db") as connection:
        connection.execute("DELETE FROM declarations WHERE name = 'D7'")

def edit_row(copy):
    with sqlite3.connect(copy / "lean_explore.db") as connection:
        connection.execute("UPDATE declarations SET docstring = 'x' WHERE name = 'D7'")

outcome = {
    "whole": damaged("whole", lambda copy: None),
    "view": damaged("view", lambda copy: None),
    "no_text_index": damaged("a", lambda copy: shutil.rmtree(copy / "text_index")),
    "no_bm25": damaged("b", lambda copy: shutil.rmtree(copy / "bm25_name_raw")),
    "no_faiss": damaged("c", lambda copy: (copy / FAISS_INDEX).unlink()),
    "fewer_rows": damaged("d", drop_row),
    "other_text": damaged("e", edit_row),
}
settings = PublishSettings(index_root=scratch / "root", embedding_model="fake-a")
plain = scratch / "plain"
shutil.copytree(live, plain, symlinks=True)
switch = adopt(settings, plain, version="20261101_000000")
outcome["adopted"] = [switch.before, switch.after, plain.exists()]
print(json.dumps(outcome))
"""


def run_script(script: str, *arguments: Path, **variables: str) -> dict:
    """Run a script in a fresh interpreter and return its summary."""
    source = str(Path(lean_explore.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": source, **variables}
    completed = subprocess.run(
        [sys.executable, "-c", script, *map(str, arguments)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def published(tmp_path_factory) -> dict:
    """Publish three versions with the real index step; the third changes model."""
    pytest.importorskip("faiss")
    tmp_path = tmp_path_factory.mktemp("real")
    root = tmp_path / "index"
    settings_file = tmp_path / "publish.json"
    names = [f"D{index}" for index in range(300)]
    received = {
        FIRST: names,
        SECOND: [*names, "Extra"],
        THIRD: [*names, "Extra", "More"],
    }
    runs = {}
    for version, model in ((FIRST, "fake-a"), (SECOND, "fake-a"), (THIRD, "fake-b")):
        document = {"index_root": str(root), "embedding_model": model}
        settings_file.write_text(json.dumps(document))
        receive(root / "incoming", version, received[version])
        runs[version] = run_script(PUBLISH_SCRIPT, settings_file)
    return {"root": root, "scratch": tmp_path / "scratch", **runs}


def test_real_indices_are_built_and_only_new_text_is_embedded(published):
    """A version reuses the vectors of the live one and embeds what is new."""
    first, second = published[FIRST], published[SECOND]

    assert first["status"] == "published" and len(first["texts"]) == 300
    assert first["counts"]["vectors"] == 300 == first["counts"]["names"]
    assert second["texts"] == ["About Extra."]
    assert second["counts"]["vectors"] == 301
    version = published["root"] / "versions" / SECOND
    for name in (
        "informalization_faiss.index",
        "informalization_faiss_ids_map.json",
        "bm25_ids_map.json",
        "bm25_name_raw",
        "bm25_name_spaced",
        "text_index",
    ):
        assert (version / name).exists(), name
    manifest = read_manifest(version)
    assert "informalization_faiss.index" in manifest.files
    assert manifest.details["embedding"] == {
        "model": "fake-a",
        "max_seq_length": 512,
        "dimension": 16,
    }
    with closing(sqlite3.connect(version / "lean_explore.db")) as connection:
        embedded = connection.execute(
            "SELECT count(*) FROM declarations "
            "WHERE informalization_embedding IS NOT NULL"
        ).fetchone()[0]
    assert embedded == 301


def test_another_embedding_model_embeds_every_description(published):
    """Vectors of the model before are not carried into the new index."""
    root = published["root"]

    assert len(published[THIRD]["texts"]) == 302
    assert (root / "current").resolve() == (root / "versions" / THIRD).resolve()
    assert read_manifest(root / "current").details["embedding"]["model"] == "fake-b"


def test_indices_that_do_not_fit_their_database_are_refused(published):
    """The check loads what the backend loads, and an existing index is adopted."""
    version = published["root"] / "versions" / SECOND

    checks = run_script(CHECK_SCRIPT, version, published["scratch"])

    assert checks["whole"] is None
    assert "No additional embedding view" in checks["view"]
    assert "text index cannot be loaded" in checks["no_text_index"]
    assert "An index cannot be loaded" in checks["no_bm25"]
    assert "An index cannot be loaded" in checks["no_faiss"]
    assert "FAISS holds 301 vectors, not 300" in checks["fewer_rows"]
    assert "built for another database" in checks["other_text"]
    assert checks["adopted"] == [None, "20261101_000000", False]
