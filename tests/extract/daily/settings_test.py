"""Tests for reading the build and publish settings files."""

import inspect
import json
from pathlib import Path

import pytest

from lean_explore.extract.daily.settings import (
    EMBEDDING_MODEL_VARIABLE,
    INFORMALIZE_MODEL_VARIABLE,
    SettingsError,
    load_build_settings,
    load_publish_settings,
)
from lean_explore.search.engine import SearchEngine

EXAMPLES = Path(__file__).parents[3] / "deploy" / "daily-index"


def write(path, document) -> Path:
    """Write a settings document and return its path."""
    path.write_text(json.dumps(document))
    return path


def test_build_settings_convert_paths_and_nested_options(tmp_path):
    """Paths become paths and nested objects become option classes."""
    path = write(
        tmp_path / "build.json",
        {
            "work_directory": "/srv/index",
            "registries": ["/srv/a.json", "/srv/b.json"],
            "informalize": {"group_size": 4, "max_generated": 100},
            "transfer": {"enabled": True, "destination": "index@host:"},
        },
    )
    settings = load_build_settings(path)
    assert settings.work_directory.as_posix() == "/srv/index"
    assert [p.name for p in settings.registries] == ["a.json", "b.json"]
    assert settings.informalize.group_size == 4
    assert settings.informalize.max_generated == 100
    assert settings.transfer.enabled and settings.transfer.destination == "index@host:"
    assert settings.allow_file_urls is False


def test_build_settings_default_to_the_built_in_packages(tmp_path):
    """Only the work directory is required."""
    settings = load_build_settings(write(tmp_path / "b.json", {"work_directory": "/w"}))
    assert settings.registries == [] and settings.informalize.enabled


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"work_directory": "/w", "informalize": {"grup_size": 4}}, "grup_size"),
        ({"work_directory": "/w", "statement_exports": {}}, "statement_exports"),
        ({"registries": []}, "work_directory"),
        ({"work_directory": "/w", "transfer": True}, "expected a JSON object"),
        (["/w"], "expected a JSON object"),
    ],
)
def test_malformed_settings_are_refused(tmp_path, document, message):
    """A misspelt, missing or misshapen setting fails instead of being ignored."""
    with pytest.raises(SettingsError, match=message):
        load_build_settings(write(tmp_path / "build.json", document))


def test_models_can_come_from_the_environment(tmp_path, monkeypatch):
    """Model names are read from the environment when the file has none."""
    build = load_build_settings(write(tmp_path / "b.json", {"work_directory": "/w"}))
    publish = load_publish_settings(write(tmp_path / "p.json", {"index_root": "/i"}))
    monkeypatch.delenv(INFORMALIZE_MODEL_VARIABLE, raising=False)
    monkeypatch.delenv(EMBEDDING_MODEL_VARIABLE, raising=False)
    assert build.informalize.resolved_model is None
    engine_default = (
        inspect.signature(SearchEngine.__init__)
        .parameters["embedding_model_name"]
        .default
    )
    assert publish.resolved_embedding_model == engine_default
    monkeypatch.setenv(INFORMALIZE_MODEL_VARIABLE, "vendor/text-model")
    monkeypatch.setenv(EMBEDDING_MODEL_VARIABLE, "vendor/embedding-model")
    assert build.informalize.resolved_model == "vendor/text-model"
    assert publish.resolved_embedding_model == "vendor/embedding-model"
    assert publish.incoming.as_posix() == "/i/incoming"


@pytest.mark.parametrize("name", ["build.example.json", "publish.example.json"])
def test_example_settings_load(name):
    """The example settings files are valid."""
    loader = load_build_settings if name.startswith("build") else load_publish_settings
    loader(EXAMPLES / name)
