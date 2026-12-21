"""Tests for the notification hook."""

import json
import sys
from datetime import datetime, timedelta, timezone

from lean_explore.extract.daily.notify import Notices, notify


def test_command_gets_the_outcome_in_its_environment(tmp_path):
    """The command sees the stage, status and summary."""
    output = tmp_path / "outcome.json"
    script = (
        "import json, os, sys; json.dump({k: v for k, v in os.environ.items() "
        "if k.startswith('LEAN_EXPLORE_INDEX_')}, open(sys.argv[1], 'w'))"
    )
    command = [sys.executable, "-c", script, str(output)]
    assert notify(command, "build", "failure", "boom")
    assert json.loads(output.read_text()) == {
        "LEAN_EXPLORE_INDEX_STAGE": "build",
        "LEAN_EXPLORE_INDEX_STATUS": "failure",
        "LEAN_EXPLORE_INDEX_SUMMARY": "boom",
    }


def test_failing_command_does_not_raise(tmp_path):
    """A broken notification never changes the outcome of a run."""
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    for command in (failing, [str(tmp_path / "absent")], None):
        assert not notify(command, "publish", "success", "ok")


def test_lasting_condition_is_due_again_after_a_day_or_when_it_comes_back(tmp_path):
    """A run every 30 minutes does not send 48 messages a day."""
    path, start = tmp_path / "notices.json", datetime(2026, 12, 1, tzinfo=timezone.utc)

    def notices(hours: float) -> Notices:
        return Notices(path, start + timedelta(hours=hours))

    assert notices(0).due("backend")
    notices(0).record(["backend"])
    assert not notices(23).due("backend") and notices(23).due("disk")
    assert notices(24).due("backend")
    assert not notices(24).due("backend", timedelta(days=7))
    notices(23).record([], still=["backend", "disk"])
    assert not notices(23).due("backend") and notices(24).due("backend")
    notices(1).record([])
    assert notices(1).due("backend")


def test_damaged_notices_make_no_condition_silent(tmp_path):
    """Being told twice is better than not at all."""
    path = tmp_path / "notices.json"
    for text in ("{", "[]", '{"backend": 3}', '{"backend": "2999-01-01T00:00:00Z"}'):
        path.write_text(text)
        assert Notices(path).due("backend")
