"""Tests for discovery settings."""

import json

import pytest

from lean_explore.extract.discovery.settings import (
    MODEL_ENVIRONMENT_VARIABLE,
    SETTINGS_ENVIRONMENT_VARIABLE,
    DiscoverySettings,
    Prices,
    load_settings,
)


def test_defaults_name_no_model(monkeypatch):
    """Without a file or environment, no model is configured."""
    monkeypatch.delenv(MODEL_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.delenv(SETTINGS_ENVIRONMENT_VARIABLE, raising=False)
    assert load_settings() == DiscoverySettings()
    assert load_settings().model is None


def test_file_and_environment(tmp_path, monkeypatch):
    """The file sets values; the environment overrides the model."""
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "model": "from-file",
                "min_stars": 2,
                "index_categories": ["library"],
                "prices": {"input": 0.1, "output": 0.2},
            }
        )
    )
    monkeypatch.setenv(SETTINGS_ENVIRONMENT_VARIABLE, str(path))
    monkeypatch.delenv(MODEL_ENVIRONMENT_VARIABLE, raising=False)
    settings = load_settings()
    assert settings.model == "from-file"
    assert settings.min_stars == 2
    assert settings.index_categories == ("library",)
    assert settings.prices == Prices(input=0.1, output=0.2)
    monkeypatch.setenv(MODEL_ENVIRONMENT_VARIABLE, "from-environment")
    assert load_settings(path).model == "from-environment"


def test_unknown_setting(tmp_path):
    """Misspelt settings are rejected."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"min_star": 2}))
    with pytest.raises(ValueError, match="min_star"):
        load_settings(path)
