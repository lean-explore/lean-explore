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


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"min_stars": "2"}, "min_stars must be an integer"),
        ({"min_stars": 2.5}, "min_stars must be an integer"),
        ({"min_stars": True}, "min_stars must be an integer"),
        ({"min_stars": -1}, "must not be negative"),
        ({"copy_share": "half"}, "copy_share must be a number"),
        ({"index_categories": "library"}, "must be a list of strings"),
        ({"index_categories": [1]}, "must be a list of strings"),
        ({"search_query": 3}, "search_query must be a string"),
        ({"model": 3}, "model must be a string"),
        ({"prices": [1]}, "prices must be an object"),
        ({"prices": {"input": "cheap"}}, "prices.input must be a number"),
        ({"prices": {"inptu": 1}}, "Unknown prices: inptu"),
        ({"max_answer_tokens": "300"}, "max_answer_tokens must be an integer"),
    ],
)
def test_values_of_the_wrong_type_are_rejected(tmp_path, values, message):
    """A mistyped value fails when the settings are loaded."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match=message):
        load_settings(path)


def test_integers_are_accepted_for_shares(tmp_path, monkeypatch):
    """A whole number is a valid value of a fractional setting."""
    monkeypatch.delenv(MODEL_ENVIRONMENT_VARIABLE, raising=False)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"copy_share": 1, "approved_repositories": ["a/b"]}))
    settings = load_settings(path)
    assert settings.copy_share == 1.0 and isinstance(settings.copy_share, float)
    assert settings.approved_repositories == ("a/b",)


def test_file_must_hold_an_object(tmp_path):
    """A settings file that is not a JSON object is rejected."""
    path = tmp_path / "settings.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_settings(path)
