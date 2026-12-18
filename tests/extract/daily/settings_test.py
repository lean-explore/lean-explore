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


def test_every_problem_of_a_file_is_listed_in_one_error(tmp_path):
    """A string where a number is expected is found at once, not hours in."""
    document = {
        "index_root": 7,
        "keep_versions": "3",
        "health_timeout_seconds": "900",
        "embedding_devices": "all",
        "switch_command": "systemctl restart backend",
        "reuse_embeddings": "yes",
        "max_shrink_fraction": 1.5,
        "max_attempts": 0,
        "unknown": 1,
    }

    with pytest.raises(SettingsError) as raised:
        load_publish_settings(write(tmp_path / "publish.json", document))

    lines = str(raised.value).splitlines()
    assert len(lines) == len(document)
    for expected in (
        "index_root must be a path",
        "keep_versions must be an integer",
        "health_timeout_seconds must be an integer",
        "embedding_devices must be a list",
        "switch_command must be a list",
        "reuse_embeddings must be true or false",
        "max_shrink_fraction must be at least 0 and at most 1",
        "max_attempts must be at least 1 and at most 100",
        "unknown setting unknown",
    ):
        assert any(line.endswith(expected) for line in lines), expected


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"transfer": {"enabled": True}}, "transfer.destination is required"),
        ({"transfer": {"enabled": True, "destination": " "}}, "destination"),
        ({"informalize": {"provider": "other"}}, "provider must be one of"),
        ({"informalize": {"max_generated": -1}}, "max_generated must be at least 0"),
        ({"informalize": {"group_size": 2.5}}, "group_size must be an integer"),
        ({"informalize": {"enabled": 1}}, "enabled must be true or false"),
        ({"keep_builds": 0}, "keep_builds must be at least 1"),
        ({"registries": "/srv/a.json"}, "registries must be a list"),
        ({"registries": [3]}, "registries must be a path"),
        ({"notify_command": []}, "notify_command must name a program"),
        ({"prune_max_fraction": 2}, "prune_max_fraction must be at least 0"),
    ],
)
def test_build_settings_out_of_range_are_refused(tmp_path, document, message):
    """Each value is checked against the type and range of its setting."""
    document = {"work_directory": "/w", **document}
    with pytest.raises(SettingsError, match=message):
        load_build_settings(write(tmp_path / "build.json", document))


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"health_url": "backend/health"}, "health_url must start with http"),
        ({"health_version_field": ""}, "health_version_field must be a name"),
        ({"carry_forward": ["../model.txt"]}, "is not a path in a version"),
        ({"carry_forward": ["/etc/model.txt"]}, "is not a path in a version"),
        ({"incoming_directory": "/i"}, "must not be the index root"),
        ({"switch_command": [""]}, "switch_command must name a program"),
    ],
)
def test_publish_settings_that_cannot_work_are_refused(tmp_path, document, message):
    """What would only fail when a version arrives fails when the file is read."""
    document = {"index_root": "/i", **document}
    with pytest.raises(SettingsError, match=message):
        load_publish_settings(write(tmp_path / "publish.json", document))


def test_defaults_prune_nothing_and_ask_the_backend_for_its_version(tmp_path):
    """Without settings for them, the careful choices are in effect."""
    build = load_build_settings(write(tmp_path / "b.json", {"work_directory": "/w"}))
    publish = load_publish_settings(write(tmp_path / "p.json", {"index_root": "/i"}))

    assert not build.prune_removed and build.registry_allowed_hosts == ["github.com"]
    assert build.informalize.max_generated_in_window == 300000
    assert publish.health_version_field == "index_version"
    assert publish.carry_forward == [] and publish.max_attempts == 3
    plain = {"index_root": "/i", "health_version_field": None, "max_shrink_fraction": 0}
    relaxed = load_publish_settings(write(tmp_path / "p.json", plain))
    assert relaxed.health_version_field is None and relaxed.max_shrink_fraction == 0.0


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
