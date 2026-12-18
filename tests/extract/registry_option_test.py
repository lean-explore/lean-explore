"""Tests for the command-line options that name registry files."""

import json

import pytest
from click.testing import CliRunner

from lean_explore.config import Config
from lean_explore.extract import __main__ as pipeline
from lean_explore.extract.__main__ import main


def _registry_file(path, repo="https://example.org/owner/demo", name="demo"):
    """Write a registry file with one package and return its path."""
    entry = {"name": name, "repo": repo, "ref": "HEAD", "licence": "MIT"}
    path.write_text(json.dumps({"version": 1, "packages": [entry]}))
    return path


@pytest.fixture
def installed(tmp_path, monkeypatch, registry) -> dict:
    """Record the package names the registry holds when the pipeline starts."""
    (tmp_path / "data" / "20260101_000000").mkdir(parents=True)
    monkeypatch.setattr(Config, "DATA_DIRECTORY", tmp_path / "data")
    monkeypatch.delenv("LEAN_EXPLORE_REGISTRY", raising=False)
    seen: dict = {}

    async def record(**kwargs):
        seen["packages"] = list(registry)

    monkeypatch.setattr(pipeline, "run_pipeline", record)
    return seen


def _invoke(*arguments: str):
    return CliRunner().invoke(main, ["--update", *arguments])


def test_built_in_packages_without_a_registry_file(installed, registry):
    """With no registry file the built-in list is what the pipeline reads."""
    built_in = list(registry)

    assert _invoke().exit_code == 0
    assert installed["packages"] == built_in


def test_registry_files_replace_the_built_in_packages(installed, tmp_path):
    """The files are merged in the order given before the pipeline starts."""
    first = _registry_file(tmp_path / "curated.json")
    second = _registry_file(tmp_path / "found.json", "https://x.org/f", "found")

    result = _invoke("--registry", str(first), "--registry", str(second))

    assert result.exit_code == 0, result.output
    assert installed["packages"] == ["demo", "found"]


def test_registry_files_from_the_environment(installed, tmp_path, monkeypatch):
    """The environment variable lists the files like a search path."""
    first = _registry_file(tmp_path / "curated.json")
    second = _registry_file(tmp_path / "found.json", "https://x.org/f", "found")
    monkeypatch.setenv("LEAN_EXPLORE_REGISTRY", f"{first}:{second}")

    assert _invoke().exit_code == 0
    assert installed["packages"] == ["demo", "found"]


def test_file_repository_needs_the_flag(installed, tmp_path):
    """A registry cannot name a directory of the machine unless allowed to."""
    path = _registry_file(tmp_path / "local.json", "file:///srv/mirror/demo")

    refused = _invoke("--registry", str(path))
    allowed = _invoke("--registry", str(path), "--registry-allow-file-urls")

    assert refused.exit_code == 2 and "https://" in refused.output
    assert allowed.exit_code == 0
    assert installed["packages"] == ["demo"]


def test_missing_or_malformed_registry_file_is_a_usage_error(installed, tmp_path):
    """Nothing runs when the registry cannot be read."""
    broken = tmp_path / "broken.json"
    broken.write_text("{}")

    assert _invoke("--registry", str(tmp_path / "missing.json")).exit_code == 2
    assert _invoke("--registry", str(broken)).exit_code == 2
    assert "packages" not in installed
