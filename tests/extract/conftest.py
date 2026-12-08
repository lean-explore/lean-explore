"""Fixtures for extraction pipeline tests."""

from pathlib import Path

import pytest

from lean_explore.config import Config
from lean_explore.extract import update as update_module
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
def sources(monkeypatch):
    """Set what the update finds: the parsed declarations and the versions."""
    found = {"declarations": [], "versions": dict(VERSIONS), "parses": 0}

    def extract(lean_root):
        found["parses"] += 1
        return list(found["declarations"])

    monkeypatch.setattr(update_module, "extract_all_packages", extract)
    monkeypatch.setattr(update_module, "incomplete_checkouts", lambda *_: [])
    monkeypatch.setattr(
        update_module, "current_versions", lambda root: found["versions"]
    )
    return found
