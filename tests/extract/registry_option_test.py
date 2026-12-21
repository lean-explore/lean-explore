"""Tests for the command-line options that name registry files."""

import dataclasses
import json

import pytest
from click.testing import CliRunner

from lean_explore.config import Config
from lean_explore.extract import __main__ as pipeline
from lean_explore.extract.__main__ import main
from lean_explore.extract.prune import Prune
from lean_explore.extract.source.fetch import FETCH_SETTINGS, FetchSettings
from lean_explore.extract.source.parse_worker import PARSE_SETTINGS, ParseSettings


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
        seen["prune"] = kwargs["prune"]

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
    second = _registry_file(tmp_path / "found.json", "https://github.com/x/f", "found")

    result = _invoke("--registry", str(first), "--registry", str(second))

    assert result.exit_code == 0, result.output
    assert installed["packages"] == ["demo", "found"]


def test_registry_files_from_the_environment(installed, tmp_path, monkeypatch):
    """The environment variable lists the files like a search path."""
    first = _registry_file(tmp_path / "curated.json")
    second = _registry_file(tmp_path / "found.json", "https://github.com/x/f", "found")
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


@pytest.fixture
def fetch_settings():
    """Restore the fetch settings that a command line changed."""
    saved = [(s, dataclasses.asdict(s)) for s in (FETCH_SETTINGS, PARSE_SETTINGS)]
    yield FETCH_SETTINGS
    for settings, values in saved:
        for name, value in values.items():
            setattr(settings, name, value)


def test_nothing_is_pruned_and_the_limits_are_the_defaults(installed, fetch_settings):
    """Without the options a run deletes nothing and fetches as documented."""
    assert _invoke().exit_code == 0

    assert installed["prune"] == Prune(False, max_fraction=0.05, after_days=7)
    assert fetch_settings == FetchSettings() and PARSE_SETTINGS == ParseSettings()


def test_prune_and_fetch_options_reach_the_pipeline(installed, fetch_settings):
    """The flags set what the update prunes and how packages are fetched."""
    result = _invoke(
        "--prune-removed",
        "--prune-max-fraction",
        "0.2",
        "--prune-after-days",
        "3",
        "--parse-timeout",
        "5",
        "--parse-max-megabytes",
        "500",
        "--parse-max-declarations",
        "50",
        "--fetch-parallel",
        "2",
        "--fetch-timeout",
        "60",
        "--fetch-max-megabytes",
        "10",
        "--fetch-max-files",
        "5",
        "--fetch-max-lean-file-megabytes",
        "1",
    )

    assert result.exit_code == 0, result.output
    assert installed["prune"] == Prune(True, max_fraction=0.2, after_days=3)
    assert PARSE_SETTINGS == ParseSettings(5, 500, 50)
    assert fetch_settings == FetchSettings(
        parallel=2,
        timeout_seconds=60,
        max_repository_megabytes=10,
        max_files=5,
        max_lean_file_megabytes=1,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ("--prune-max-fraction", "1.5"),
        ("--fetch-parallel", "0"),
        ("--fetch-timeout", "0"),
        ("--fetch-max-files", "-1"),
    ],
)
def test_values_out_of_range_are_usage_errors(installed, fetch_settings, arguments):
    """A limit that could not mean anything is refused before the run."""
    assert _invoke(*arguments).exit_code == 2


def test_hosts_for_found_packages_come_from_the_option(installed, tmp_path):
    """A later file may name only the hosts the operator allows."""
    first = _registry_file(tmp_path / "curated.json")
    second = _registry_file(
        tmp_path / "found.json", "https://git.example.org/x/f", "found"
    )
    files = ("--registry", str(first), "--registry", str(second))

    assert _invoke(*files).exit_code == 0
    assert installed["packages"] == ["demo"]

    _invoke(*files, "--registry-allowed-hosts", "github.com,Git.Example.org")
    assert installed["packages"] == ["demo", "found"]
