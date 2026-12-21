"""Tests for the command line of the scheduled index update."""

import errno
import json
import sys

import pytest
from click.testing import CliRunner

from lean_explore.extract.daily.__main__ import (
    HELD_EXIT_STATUS,
    LOCKED_EXIT_STATUS,
    REPEATED_EXIT_STATUS,
    REPORTED_EXIT_STATUS,
    UNREPORTED_EXIT_STATUS,
    main,
)
from lean_explore.extract.daily.publisher import PublishError
from lean_explore.extract.daily.publisher import adoption as adopt_module
from lean_explore.extract.daily.versions import (
    Manifest,
    current_version,
    move_into_versions,
    previous_version,
    read_manifest,
    set_links,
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

    assert result.exit_code == REPORTED_EXIT_STATUS
    notification = (tmp_path / "notifications.log").read_text()
    assert notification.startswith("failure 5 declarations need a description")


@pytest.mark.usefixtures("line_parser")
def test_problem_that_does_not_stop_the_build_is_told_once(
    settings_file, build_settings, package, tmp_path
):
    """A package that is gone is news once, not success, and not every night."""
    registry = build_settings.registries[0]
    document = json.loads(registry.read_text())
    gone = {**document["packages"][0], "name": "gone", "repo": "file:///nowhere/gone"}
    document["packages"].append(gone)
    registry.write_text(json.dumps(document))
    runner = CliRunner()

    codes = [
        runner.invoke(main, ["build", str(settings_file)]).exit_code for _ in range(3)
    ]

    assert codes == [0, 0, 0]
    (told,) = (tmp_path / "notifications.log").read_text().splitlines()
    assert told.startswith("degraded Package gone could not be fetched")


@pytest.mark.usefixtures("line_parser")
def test_held_build_ends_with_its_own_status(settings_file, tmp_path):
    """The person is told why, and the status says that they were."""
    document = json.loads(settings_file.read_text())
    document["informalize"] = {"enabled": False}
    settings_file.write_text(json.dumps(document))

    result = CliRunner().invoke(main, ["build", str(settings_file)])

    assert result.exit_code == HELD_EXIT_STATUS
    told = (tmp_path / "notifications.log").read_text()
    assert told.startswith("held No version was made: 5 of 5 declarations lack")
    assert "Describing them is turned off" in told


@pytest.mark.usefixtures("line_parser")
@pytest.mark.parametrize("command", [None, ["false"]])
def test_failure_that_nobody_was_told_of_has_another_status(settings_file, command):
    """The unit's failure handler speaks for a run that could not."""
    document = json.loads(settings_file.read_text())
    document |= {"informalize": {"enabled": False}, "notify_command": command}
    settings_file.write_text(json.dumps(document))

    held = CliRunner().invoke(main, ["build", str(settings_file)])
    settings_file.write_text(json.dumps({**document, "registries": ["/nowhere"]}))
    failed = CliRunner().invoke(main, ["build", str(settings_file)])

    assert (held.exit_code, failed.exit_code) == (UNREPORTED_EXIT_STATUS,) * 2


@pytest.mark.parametrize("command", ["build", "publish", "rollback", "status"])
def test_settings_that_cannot_be_read_are_an_unreported_failure(tmp_path, command):
    """Without settings there is no notification command to run."""
    path = tmp_path / "settings.json"
    path.write_text('{"unknown": 1}')

    result = CliRunner().invoke(main, [command, str(path)])

    assert result.exit_code == UNREPORTED_EXIT_STATUS
    assert "unknown setting unknown" in result.output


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
    previous = None
    for version in (FIRST, SECOND):
        staged = tmp_path / "staging" / version
        staged.mkdir(parents=True)
        (staged / "lean_explore.db").write_text(version)
        write_manifest(staged, Manifest(version, None, "now", [], {}))
        move_into_versions(root, staged)
        set_links(root, version, previous)
        previous = version
    log = tmp_path / "log"
    record = (
        f"import os, sys; open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + ' ' + "
        "os.environ.get('LEAN_EXPLORE_INDEX_STATUS', '') + ' ' + "
        "os.environ.get('LEAN_EXPLORE_INDEX_SUMMARY', '') + ' ' + "
        "os.environ.get('SECRET_KEY', 'no-secret') + '\\n')"
    )
    document = {
        "index_root": str(root),
        "max_live_age_days": None,
        "min_free_gigabytes": 0,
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
        "unfinished": None,
        "problems": [],
    }
    switched, notified = _log(index)
    assert switched.startswith("switch") and switched.endswith("no-secret")
    assert notified.startswith(f"notify success Rolled back from {SECOND} to {FIRST}")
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

    assert result.exit_code == REPORTED_EXIT_STATUS
    assert current_version(index["root"]) == FIRST
    assert "notify failure Rolled back" in _log(index)[-1]
    assert "did not follow and needs attention" in _log(index)[-1]


def test_switch_command_is_told_what_to_do_and_gets_its_own_settings(
    index, monkeypatch
):
    """It learns the version, the time and the URL; other secrets stay here."""
    monkeypatch.setenv("LEAN_EXPLORE_WARM_UP", "7")
    monkeypatch.setenv("LEAN_EXPLORE_API_KEY", "secret")
    monkeypatch.setenv("LEAN_EXPLORE_HEALTH_URL", "http://elsewhere")
    output = index["root"].parent / "environment"
    save = f"import json, os; json.dump(dict(os.environ), open({str(output)!r}, 'w'))"
    document = {**index["document"], "switch_command": [sys.executable, "-c", save]}
    index["settings"].write_text(json.dumps(document | {"switch_timeout_seconds": 70}))

    result = CliRunner().invoke(main, ["rollback", str(index["settings"])])

    assert result.exit_code == 0, result.output
    given = json.loads(output.read_text())
    given = {key: value for key, value in given.items() if key.startswith("LEAN_")}
    assert given == {
        "LEAN_EXPLORE_INDEX_VERSION": FIRST,
        "LEAN_EXPLORE_SWITCH_TIMEOUT": "70",
        "LEAN_EXPLORE_WARM_UP": "7",
    }


def test_switch_command_that_takes_too_long_may_clean_up(index):
    """It is asked to stop, and waited for, before anything else is done."""
    cleaned = index["root"].parent / "cleaned"
    script = (
        f"trap 'sleep 0.3; touch {cleaned}; exit 1' TERM; while :; do sleep 0.1; done"
    )
    document = {**index["document"], "switch_command": ["/bin/sh", "-c", script]}
    index["settings"].write_text(json.dumps(document | {"switch_timeout_seconds": 1}))

    result = CliRunner().invoke(main, ["rollback", str(index["settings"])])

    assert result.exit_code == REPORTED_EXIT_STATUS and cleaned.exists()
    assert "it was stopped after 1 s" in _log(index)[-1]


@pytest.mark.parametrize("damage", ["database", "manifest"])
def test_rollback_to_a_version_that_is_not_whole_is_refused(index, damage):
    """A half deleted or damaged version is not made live."""
    directory = index["root"] / "versions" / FIRST
    name = "lean_explore.db" if damage == "database" else "manifest.json"
    (directory / name).unlink()

    result = CliRunner().invoke(main, ["rollback", str(index["settings"])])

    assert result.exit_code == 1 and "is not whole" in result.output
    assert current_version(index["root"]) == SECOND and _log(index) == []


def test_live_version_that_has_become_stale_is_told_once_a_day(index, monkeypatch):
    """A timer that finds nothing for days is not a success, beside a lock too."""
    index["settings"].write_text(
        json.dumps({**index["document"], "max_live_age_days": 1})
    )
    runner, arguments = CliRunner(), ["publish", str(index["settings"])]

    codes = [runner.invoke(main, arguments).exit_code for _ in range(3)]
    notices = index["root"] / "notices.json"
    notices.write_text(json.dumps({"stale": "2026-12-05T00:00:00+00:00"}))
    with run_lock(index["root"], "index publish"):
        codes.append(runner.invoke(main, arguments).exit_code)
        codes.append(runner.invoke(main, arguments).exit_code)

    told, quiet = REPORTED_EXIT_STATUS, REPEATED_EXIT_STATUS
    assert codes == [told, quiet, quiet, told, quiet]
    assert len(_log(index)) == 2 and "more than 1, and nothing newer" in _log(index)[0]

    set_links(index["root"], SECOND, None)
    for link in ("current", "previous"):
        (index["root"] / link).unlink(missing_ok=True)
    notices.unlink()
    assert runner.invoke(main, arguments).exit_code == told
    assert "No version is live" in _log(index)[-1]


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

    repeated = REPEATED_EXIT_STATUS
    assert codes == [repeated, repeated, REPORTED_EXIT_STATUS, 0, 0]
    notifications = [line for line in _log(index) if line.startswith("notify")]
    assert len(notifications) == 1 and "attempt 3 of 3" in notifications[0]
    assert current_version(index["root"]) == SECOND


@pytest.fixture
def production(tmp_path):
    """An index directory served so far, and settings of an empty index root."""
    existing = tmp_path / "production"
    write_database(existing / "lean_explore.db", [make_declaration("A")])
    (existing / "tree_ranker.txt").write_text("model")
    path = tmp_path / "publish.json"
    document = {"index_root": str(tmp_path / "index"), "embedding_model": "model-a"}
    path.write_text(json.dumps(document))
    return {"directory": existing, "settings": path, "root": tmp_path / "index"}


@pytest.mark.parametrize("copy", [(), ("--copy",)])
def test_index_that_fails_its_check_is_not_moved(production, monkeypatch, copy):
    """What may be the only copy stays where it is, for the next try too."""

    def check(directory, require_view=False):
        raise PublishError("The text index cannot be loaded")

    monkeypatch.setattr(adopt_module, "check_indices", check)
    before = sorted(production["directory"].iterdir())

    for _ in range(2):
        result = CliRunner().invoke(
            main,
            ["adopt", str(production["settings"]), str(production["directory"]), *copy],
        )
        assert result.exit_code == 1 and "cannot be loaded" in result.output

    assert sorted(production["directory"].iterdir()) == before
    assert current_version(production["root"]) is None


def test_index_that_cannot_be_moved_stays(production, monkeypatch):
    """Another file system is said to need a copy, and nothing is left behind."""
    monkeypatch.setattr(adopt_module, "check_indices", lambda *_: {"names": 1})

    def rename(source, target):
        raise OSError(errno.EXDEV, "Cross-device link")

    arguments = ["adopt", str(production["settings"]), str(production["directory"])]
    with monkeypatch.context() as patch:
        patch.setattr(adopt_module.os, "rename", rename)
        refused = CliRunner().invoke(main, arguments)

    assert refused.exit_code == 1 and "--copy copies it" in refused.output
    assert (production["directory"] / "lean_explore.db").exists()
    assert CliRunner().invoke(main, arguments).exit_code == 0


def test_adopt_makes_an_existing_index_the_first_version(
    production, tmp_path, monkeypatch
):
    """The directory becomes a version with a manifest, and is live."""
    monkeypatch.setattr(adopt_module, "check_indices", lambda *_: {"names": 1})
    existing, root, path = (production[k] for k in ("directory", "root", "settings"))
    runner = CliRunner()

    adopted = runner.invoke(main, ["adopt", str(path), str(existing), "--as", FIRST])
    again = runner.invoke(main, ["adopt", str(path), str(tmp_path), "--copy"])

    assert adopted.exit_code == 0, adopted.output
    assert json.loads(adopted.stdout) == {"status": "adopted", "version": FIRST}
    assert "The switch command was not run" in adopted.stderr
    assert not existing.exists() and current_version(root) == FIRST
    assert previous_version(root) is None
    manifest = read_manifest(root / "current")
    assert manifest.stage == "published" and manifest.counts["declarations"] == 1
    assert manifest.details["embedding"]["model"] == "model-a"
    assert set(manifest.files) == {"lean_explore.db", "tree_ranker.txt"}
    assert again.exit_code == 1 and "already has versions" in again.output
