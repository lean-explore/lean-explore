"""Tests for the command line of the scheduled index update."""

import json
import sys

import pytest
from click.testing import CliRunner

from lean_explore.extract.daily.__main__ import LOCKED_EXIT_STATUS, main
from lean_explore.extract.daily.versions import publish
from lean_explore.extract.lock import run_lock
from tests.extract.daily.conftest import DECLARATIONS


@pytest.fixture
def settings_file(build_settings, tmp_path):
    """A build settings file that describes nothing and records notifications."""
    log = tmp_path / "notifications.log"
    script = (
        f"import os; log = open({str(log)!r}, 'a'); "
        "log.write(os.environ['LEAN_EXPLORE_INDEX_STATUS'] + ' ' "
        "+ os.environ['LEAN_EXPLORE_INDEX_SUMMARY'] + '\\n')"
    )
    path = tmp_path / "build.json"
    path.write_text(
        json.dumps(
            {
                "work_directory": str(build_settings.work_directory),
                "registries": [str(p) for p in build_settings.registries],
                "allow_file_urls": True,
                "informalize": {"enabled": False},
                "notify_command": [sys.executable, "-c", script],
            }
        )
    )
    return path


def _summary(result) -> dict:
    return json.loads(result.output.strip().splitlines()[-1])


@pytest.mark.usefixtures("line_parser")
def test_build_prints_a_summary_and_notifies_once(settings_file, tmp_path):
    """A new version is reported; a run that changes nothing is not."""
    runner = CliRunner()

    first = runner.invoke(main, ["build", str(settings_file)])
    second = runner.invoke(main, ["build", str(settings_file)])

    assert first.exit_code == 0, first.output
    assert _summary(first)["status"] == "built"
    assert _summary(first)["added"] == DECLARATIONS
    assert _summary(second) == {
        "status": "unchanged",
        "version": _summary(first)["version"],
    }
    notifications = (tmp_path / "notifications.log").read_text().splitlines()
    assert len(notifications) == 1 and notifications[0].startswith("success {")


@pytest.mark.usefixtures("line_parser")
def test_limit_can_be_set_for_one_run(settings_file, tmp_path, monkeypatch):
    """The option replaces the setting, and a run above it fails and notifies."""
    document = json.loads(settings_file.read_text())
    document["informalize"] = {"enabled": True, "provider": "claude"}
    settings_file.write_text(json.dumps(document))

    result = CliRunner().invoke(
        main, ["build", str(settings_file), "--max-generated", "1"]
    )

    assert result.exit_code == 1
    notification = (tmp_path / "notifications.log").read_text()
    assert notification.startswith("failure 5 declarations need a description")


def test_build_beside_another_exits_with_the_lock_status(settings_file, tmp_path):
    """A run that finds the lock held is not a failure and notifies nobody."""
    with run_lock(tmp_path / "work", "index build"):
        result = CliRunner().invoke(main, ["build", str(settings_file)])

    assert result.exit_code == LOCKED_EXIT_STATUS
    assert not (tmp_path / "notifications.log").exists()


def test_status_and_rollback(tmp_path):
    """The status lists the versions and a rollback moves the live one."""
    root = tmp_path / "index"
    for version in ("20261201_030000", "20261202_030000"):
        staged = tmp_path / "staging" / version
        staged.mkdir(parents=True)
        publish(root, staged)
    path = tmp_path / "publish.json"
    path.write_text(json.dumps({"index_root": str(root)}))
    runner = CliRunner()

    rolled = runner.invoke(main, ["rollback", str(path), "--no-switch"])
    status = runner.invoke(main, ["status", str(path)])

    assert rolled.exit_code == 0, rolled.output
    assert json.loads(status.output) == {
        "current": "20261201_030000",
        "previous": "20261202_030000",
        "versions": ["20261201_030000", "20261202_030000"],
    }
