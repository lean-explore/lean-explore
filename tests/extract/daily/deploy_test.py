"""Tests that the example units and script fit the exit statuses of the runs."""

import os
import re
import signal
import subprocess
from pathlib import Path

import pytest

from lean_explore.extract.daily.__main__ import (
    HELD_EXIT_STATUS,
    LOCKED_EXIT_STATUS,
    REPEATED_EXIT_STATUS,
    REPORTED_EXIT_STATUS,
    UNREPORTED_EXIT_STATUS,
)

EXAMPLES = Path(__file__).parents[3] / "deploy" / "daily-index"
UNIT = "lean-explore-index-publish.service"


@pytest.fixture
def report(tmp_path):
    """Run the notification script; return the messages it has sent so far."""
    shims, sent = tmp_path / "shims", tmp_path / "sent"
    shims.mkdir()
    (shims / "logger").write_text(f'#!/bin/sh\necho "$3" >> {sent}\n')
    (shims / "systemctl").write_text(
        '#!/bin/sh\ncase "$2" in *Code) echo "$CODE";; *) echo "$STATUS";; esac\n'
    )
    for shim in shims.iterdir():
        shim.chmod(0o755)

    def run(status: int, code: int = 1, *arguments: str, **variables: str) -> list[str]:
        environment = {
            "PATH": f"{shims}:{os.environ['PATH']}",
            "STATE_DIRECTORY": str(tmp_path),
            "STATUS": str(status),
            "CODE": str(code),
            **variables,
        }
        script = ["bash", str(EXAMPLES / "notify.example.sh"), *arguments]
        subprocess.run(script, env=environment, check=True)
        return sent.read_text().splitlines() if sent.exists() else []

    return run


def test_handler_speaks_for_a_unit_that_did_not_report_itself(report):
    """A run that told a person is not reported again; any other end is."""
    for status in (REPORTED_EXIT_STATUS, HELD_EXIT_STATUS):
        assert report(status, 1, UNIT) == []
    assert len(report(UNREPORTED_EXIT_STATUS, 1, UNIT)) == 1
    # Killed by a signal that has the number of a reported status.
    assert len(report(REPORTED_EXIT_STATUS, 2, UNIT)) == 2


def test_handler_does_not_repeat_itself_at_every_run(report, tmp_path):
    """The same end is told again only after most of a day, or a success."""
    for _ in range(3):
        sent = report(UNREPORTED_EXIT_STATUS, 1, UNIT)
    assert len(sent) == 1 and len(report(9, 2, UNIT)) == 2

    stamp = tmp_path / f"{UNIT}.told"
    old = stamp.stat().st_mtime - 21 * 3600
    os.utime(stamp, (old, old))
    assert len(report(9, 2, UNIT)) == 3
    stamp.unlink()
    assert len(report(9, 2, UNIT)) == 4


def test_script_sends_what_a_run_tells_it(report):
    """A run calls it without an argument and says everything itself."""
    told = {
        "LEAN_EXPLORE_INDEX_STAGE": "publish",
        "LEAN_EXPLORE_INDEX_STATUS": "degraded",
        "LEAN_EXPLORE_INDEX_SUMMARY": "a package is gone",
    }
    assert report(0, 1, **told) == ["publish degraded: a package is gone"]
    assert len(report(0, 1, **told)) == 2


def test_units_treat_only_quiet_statuses_as_success():
    """Whatever nobody was told of makes the unit fail, and so its handler run."""
    accepted = {}
    for unit in EXAMPLES.glob("*/lean-explore-index-*.service"):
        found = re.search(r"^SuccessExitStatus=(.*)$", unit.read_text(), re.MULTILINE)
        if found:
            assert "OnFailure=lean-explore-index-failure@%n.service" in unit.read_text()
            accepted[unit.stem] = {int(status) for status in found[1].split()}

    assert accepted == {
        "lean-explore-index-build": {LOCKED_EXIT_STATUS, 128 + signal.SIGTERM},
        "lean-explore-index-publish": {LOCKED_EXIT_STATUS, REPEATED_EXIT_STATUS},
    }
