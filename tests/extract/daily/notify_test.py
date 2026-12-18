"""Tests for the notification hook."""

import json
import sys

from lean_explore.extract.daily.notify import notify


def test_command_gets_the_outcome_in_its_environment(tmp_path):
    """The command sees the stage, status and summary."""
    output = tmp_path / "outcome.json"
    script = (
        "import json, os, sys; json.dump({k: v for k, v in os.environ.items() "
        "if k.startswith('LEAN_EXPLORE_INDEX_')}, open(sys.argv[1], 'w'))"
    )
    notify([sys.executable, "-c", script, str(output)], "build", "failure", "boom")
    assert json.loads(output.read_text()) == {
        "LEAN_EXPLORE_INDEX_STAGE": "build",
        "LEAN_EXPLORE_INDEX_STATUS": "failure",
        "LEAN_EXPLORE_INDEX_SUMMARY": "boom",
    }


def test_failing_command_does_not_raise(tmp_path):
    """A broken notification never changes the outcome of a run."""
    notify([sys.executable, "-c", "raise SystemExit(3)"], "publish", "success", "ok")
    notify([str(tmp_path / "absent")], "publish", "success", "ok")
    notify(None, "publish", "success", "ok")
