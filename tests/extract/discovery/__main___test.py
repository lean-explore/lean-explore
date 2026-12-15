"""Tests for the discovery command line, with the stages stubbed out."""

import json

import pytest
from click.testing import CliRunner

from lean_explore.extract.discovery import __main__ as cli
from lean_explore.extract.discovery.__main__ import main, resolve_pushed_since


@pytest.mark.parametrize(
    ("full", "pushed_since", "last", "expected"),
    [
        (True, None, "2026-12-14", None),
        (False, "2026-12-01", "2026-12-14", "2026-12-01"),
        (False, None, "2026-12-14", "2026-12-13"),
        (False, None, None, None),
    ],
)
def test_resolve_pushed_since(full, pushed_since, last, expected):
    """A listing after an earlier one overlaps it by one day."""
    assert resolve_pushed_since(full, pushed_since, last) == expected


@pytest.fixture
def calls(monkeypatch) -> list:
    """Replace every stage with a recorder."""
    recorded: list = []

    def record(name):
        def stage(*arguments, **keywords):
            recorded.append((name, arguments, keywords))
            return {"funnel": []} if name == "report" else 0

        return stage

    monkeypatch.setattr(cli, "GithubClient", lambda: "client")
    stages = {
        "list_repositories": "list",
        "probe_repositories": "probe",
        "run_sources": "sources",
        "write_report": "report",
    }
    for attribute, name in stages.items():
        monkeypatch.setattr(cli, attribute, record(name))
    monkeypatch.delenv("LEAN_EXPLORE_DISCOVERY_SETTINGS", raising=False)
    return recorded


def _invoke(tmp_path, *arguments):
    return CliRunner().invoke(main, ["--state-directory", str(tmp_path), *arguments])


def test_list_runs_full_then_incremental(tmp_path, calls):
    """The first listing is full, the next one incremental."""
    assert _invoke(tmp_path, "list").exit_code == 0
    assert _invoke(tmp_path, "list").exit_code == 0
    first, second = calls
    assert first[1][3].startswith("full-") and first[1][4] is None
    assert second[1][3].startswith("incremental-") and second[1][4] is not None


def test_probe_sources_and_report(tmp_path, calls):
    """Each stage command reaches its stage."""
    assert _invoke(tmp_path, "probe").exit_code == 0
    result = _invoke(tmp_path, "sources", "--jobs", "2", "--limit", "5")
    assert result.exit_code == 0
    report = _invoke(tmp_path, "report", "--prompt-sample", "3")
    assert report.exit_code == 0
    assert json.loads(report.output) == {"funnel": []}
    names = [name for name, _, _ in calls]
    assert names == ["probe", "sources", "report"]
    assert calls[1][1][3] == tmp_path / "clones"
    assert calls[2][1][2] == tmp_path / "report"


def test_classify_requires_a_key(tmp_path, calls, monkeypatch):
    """Classification refuses to start without an API key."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = _invoke(tmp_path, "classify")
    assert result.exit_code != 0
    assert "OPENROUTER_API_KEY" in result.output
