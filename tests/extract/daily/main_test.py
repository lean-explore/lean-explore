"""Tests for the command line of the scheduled index update."""

import json
import sys

import pytest
from click.testing import CliRunner

from lean_explore.extract.daily.__main__ import (
    LOCKED_EXIT_STATUS,
    REPEATED_EXIT_STATUS,
    main,
)
from lean_explore.extract.daily.publisher import adoption as adopt_module
from lean_explore.extract.daily.versions import (
    Manifest,
    current_version,
    publish,
    read_manifest,
    write_manifest,
)
from lean_explore.extract.lock import run_lock
from tests.extract.builders import make_declaration, write_database
from tests.extract.daily.conftest import DECLARATIONS

FIRST, SECOND, THIRD = "20261201_030000", "20261202_030000", "20261203_030000"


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
                "informalize": {"enabled": False, "max_undescribed_fraction": 1},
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


@pytest.fixture
def index(tmp_path):
    """An index root with two versions and a publish settings file."""
    root = tmp_path / "index"
    for version in (FIRST, SECOND):
        staged = tmp_path / "staging" / version
        staged.mkdir(parents=True)
        (staged / "lean_explore.db").write_text(version)
        write_manifest(staged, Manifest(version, None, "now", [], {}))
        publish(root, staged)
    log = tmp_path / "log"
    record = (
        f"import os, sys; open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + ' ' + "
        "os.environ.get('LEAN_EXPLORE_INDEX_STATUS', '') + ' ' + "
        "os.environ.get('LEAN_EXPLORE_INDEX_SUMMARY', '') + ' ' + "
        "os.environ.get('SECRET_KEY', 'no-secret') + '\\n')"
    )
    document = {
        "index_root": str(root),
        "switch_command": [sys.executable, "-c", record, "switch"],
        "notify_command": [sys.executable, "-c", record, "notify"],
    }
    path = tmp_path / "publish.json"
    path.write_text(json.dumps(document))
    return {"root": root, "settings": path, "log": log, "document": document}


def _log(index) -> list[str]:
    return index["log"].read_text().splitlines() if index["log"].exists() else []


def test_status_and_rollback(index, monkeypatch):
    """A rollback moves the live version and restarts the backend."""
    monkeypatch.setenv("SECRET_KEY", "secret")
    runner = CliRunner()

    rolled = runner.invoke(main, ["rollback", str(index["settings"])])
    status = runner.invoke(main, ["status", str(index["settings"]), "--verify"])

    assert rolled.exit_code == 0, rolled.output
    assert json.loads(status.output) == {
        "current": FIRST,
        "previous": SECOND,
        "versions": [FIRST, SECOND],
        "problems": [],
    }
    switched, notified = _log(index)
    assert switched.startswith("switch") and switched.endswith("no-secret")
    assert notified.startswith(f"notify success rolled back from {SECOND} to {FIRST}")
    assert "unverified" in notified and notified.endswith("no-secret")


@pytest.mark.parametrize("target", ["../incoming", "20250101_000000", "current"])
def test_rollback_to_something_that_is_not_a_version_is_refused(index, target):
    """A name that is a path, or no kept version, moves no link."""
    (index["root"] / "incoming").mkdir()

    result = CliRunner().invoke(
        main, ["rollback", str(index["settings"]), "--to", target, "--no-switch"]
    )

    assert result.exit_code == 1 and "is not a published version" in result.output
    assert current_version(index["root"]) == SECOND and _log(index) == []


def test_rollback_waits_its_turn(index):
    """A rollback does not move links under a publish run."""
    with run_lock(index["root"], "index publish"):
        result = CliRunner().invoke(main, ["rollback", str(index["settings"])])

    assert result.exit_code == LOCKED_EXIT_STATUS
    assert current_version(index["root"]) == SECOND


def test_rollback_that_the_backend_does_not_follow_says_so(index):
    """The links moved, and the failure is reported, not a success."""
    document = {**index["document"], "health_url": "http://127.0.0.1:9/health"}
    document["health_timeout_seconds"] = 1
    index["settings"].write_text(json.dumps(document))

    result = CliRunner().invoke(main, ["rollback", str(index["settings"])])

    assert result.exit_code == 1
    assert current_version(index["root"]) == FIRST
    assert "notify failure rolled back" in _log(index)[-1]
    assert "did not follow and needs attention" in _log(index)[-1]


def test_status_verify_finds_a_damaged_live_version(index):
    """The live version's files are checked against its manifest."""
    (index["root"] / "current" / "lean_explore.db").write_text("x" * len(SECOND))

    result = CliRunner().invoke(main, ["status", str(index["settings"]), "--verify"])

    assert result.exit_code == 1
    assert json.loads(result.output)["problems"] == [
        "lean_explore.db does not match its checksum"
    ]


def test_publish_reports_a_final_failure_once_and_a_repeatable_one_not(index):
    """A person is told when a version is given up on, not on every try."""
    received = index["root"] / "incoming" / THIRD
    received.mkdir(parents=True)
    (received / "lean_explore.db").write_text("not the database")
    write_manifest(received, Manifest(THIRD, None, "now", [], {"declarations": 1}))
    (received / "lean_explore.db").write_text("changed afterwards")
    runner = CliRunner()

    codes = [
        runner.invoke(main, ["publish", str(index["settings"])]).exit_code
        for _ in range(5)
    ]

    assert codes == [REPEATED_EXIT_STATUS, REPEATED_EXIT_STATUS, 1, 0, 0]
    notifications = [line for line in _log(index) if line.startswith("notify")]
    assert len(notifications) == 1 and "attempt 3 of 3" in notifications[0]
    assert current_version(index["root"]) == SECOND


def test_adopt_makes_an_existing_index_the_first_version(tmp_path, monkeypatch):
    """The directory becomes a version with a manifest, and is live."""
    monkeypatch.setattr(adopt_module, "check_indices", lambda *_: {"names": 1})
    existing = tmp_path / "production"
    write_database(existing / "lean_explore.db", [make_declaration("A")])
    (existing / "tree_ranker.txt").write_text("model")
    root = tmp_path / "index"
    path = tmp_path / "publish.json"
    path.write_text(json.dumps({"index_root": str(root), "embedding_model": "model-a"}))
    runner = CliRunner()

    adopted = runner.invoke(main, ["adopt", str(path), str(existing), "--as", FIRST])
    again = runner.invoke(main, ["adopt", str(path), str(tmp_path), "--copy"])

    assert adopted.exit_code == 0, adopted.output
    assert json.loads(adopted.output) == {"status": "adopted", "version": FIRST}
    assert not existing.exists() and current_version(root) == FIRST
    manifest = read_manifest(root / "current")
    assert manifest.stage == "published" and manifest.counts["declarations"] == 1
    assert manifest.details["embedding"]["model"] == "model-a"
    assert set(manifest.files) == {"lean_explore.db", "tree_ranker.txt"}
    assert again.exit_code == 1 and "already has versions" in again.output
