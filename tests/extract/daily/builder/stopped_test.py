"""Tests that a build ended by SIGTERM leaves nothing behind but its lock files.

The real command line runs in a process of its own, and git or the parser is
made to wait until the test has ended it.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lean_explore.extract.daily.builder.assembly import WorkLayout
from lean_explore.extract.daily.builder.state import load_state
from tests.extract.daily.builder.building import change_package, rows

COMMAND_LINE = """
import sys, time
from pathlib import Path
from lean_explore.extract import update
from lean_explore.extract.daily.__main__ import main
from tests.extract.daily.conftest import read_definition_lines

wait = Path(sys.argv.pop(1))

def read(*arguments):
    if wait.exists():
        wait.with_name("reached").write_text("0")
        time.sleep(120)
    return read_definition_lines(*arguments)

update.extract_all_packages = read
main()
"""

GIT = """#!/bin/sh
if [ -e "{wait}" ]; then
  echo $$ > "{reached}.part" && mv "{reached}.part" "{reached}"
  exec sleep 120
fi
exec "{git}" "$@"
"""


@pytest.fixture
def start(build_settings, tmp_path):
    """Return a function that starts a build which can be made to wait."""
    shims = tmp_path / "shims"
    shims.mkdir()
    wait, reached = tmp_path / "wait-git", tmp_path / "reached"
    script = GIT.format(wait=wait, reached=reached, git=shutil.which("git"))
    (shims / "git").write_text(script)
    (shims / "git").chmod(0o755)
    settings = tmp_path / "build.json"
    document = {
        "work_directory": str(build_settings.work_directory),
        "registries": [str(path) for path in build_settings.registries],
        "allow_file_urls": True,
        "informalize": {"enabled": False, "max_undescribed_fraction": 1},
        "notify_command": ["/bin/sh", "-c", f"echo told >> {tmp_path / 'told'}"],
    }
    settings.write_text(json.dumps(document))
    environment = {**os.environ, "PATH": f"{shims}:{os.environ['PATH']}"}
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, sys.path))
    parser = tmp_path / "wait-parse"
    command = [sys.executable, "-c", COMMAND_LINE, str(parser), "build", str(settings)]
    return lambda: subprocess.Popen(
        command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def is_running(pid: int) -> bool:
    """Tell whether a process exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("step", ["git", "parse"])
def test_build_that_is_stopped_can_be_repeated(
    build_settings, package, start, tmp_path, step
):
    """Its git ends with it, its update is undone and its locks are free."""
    layout = WorkLayout(build_settings.work_directory)
    assert start().wait(120) == 0
    before, state = rows(layout.extraction / "lean_explore.db"), layout.state_file
    recorded, told = state.read_text(), (tmp_path / "told").read_text()
    change_package(package)
    wait, reached = tmp_path / f"wait-{step}", tmp_path / "reached"
    wait.touch()

    stopped = start()
    deadline = time.monotonic() + 120
    while not reached.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    stopped.send_signal(signal.SIGTERM)

    assert stopped.wait(60) == 128 + signal.SIGTERM
    child = int(Path(reached).read_text())
    assert not child or not is_running(child)
    assert rows(layout.extraction / "lean_explore.db") == before
    assert state.read_text() == recorded
    # Whoever stopped it knows, and the unit takes the status for a stop.
    assert (tmp_path / "told").read_text() == told

    wait.unlink()
    assert start().wait(120) == 0
    after = rows(layout.extraction / "lean_explore.db")
    assert load_state(state).version != json.loads(recorded)["version"]
    assert set(after) == set(before) | {"extra"}
