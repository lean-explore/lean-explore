"""Tests that no program an extraction starts outlives it."""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from lean_explore.extract.lock import ExtractionBusyError, sources_lock
from lean_explore.extract.source import child_processes
from lean_explore.extract.source.child_processes import (
    child_process,
    children_end_with_the_run,
)
from lean_explore.extract.source.git import run_git

RUN = """
import asyncio, signal, sys
from pathlib import Path
from lean_explore.extract.lock import sources_lock
from lean_explore.extract.packages.config import PackageConfig
from lean_explore.extract.source.fetch import fetch_sources

# A shell starts its background jobs with the signal ignored.
signal.signal(signal.SIGINT, signal.default_int_handler)

async def run():
    root = Path(sys.argv[1])
    configurations = [
        PackageConfig(name, "https://example.org/o/r", [], git_ref="main")
        for name in ("a", "b", "c", "d", "e", "f")
    ]
    with sources_lock(root):
        fetch_sources(configurations, root)

asyncio.run(run())
"""
"""A run that fetches six packages, four at a time."""


def _wait_until(condition, seconds: float = 20) -> None:
    """Wait for a condition, and fail the test if it does not come about."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.05)


def _is_running(process_id: int) -> bool:
    """Whether a process exists and is not just waiting to be collected."""
    listing = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(process_id)], capture_output=True, text=True
    )
    return bool(listing.stdout.strip()) and not listing.stdout.startswith("Z")


@pytest.fixture
def fetching(tmp_path):
    """Start a run whose git commands never end; return it with their ids."""
    program = tmp_path / "bin" / "git"
    program.parent.mkdir()
    started = tmp_path / "started"
    started.mkdir()
    # A child of git's own, as the program that speaks https is.
    program.write_text(
        "#!/bin/sh\nsleep 120 &\n"
        f"echo $$ $! > {started}/$$.partial\nmv {started}/$$.partial {started}/$$\n"
        "wait\n"
    )
    program.chmod(0o755)
    environment = os.environ | {
        "PATH": f"{program.parent}{os.pathsep}{os.environ['PATH']}"
    }
    process = subprocess.Popen(
        [sys.executable, "-c", RUN, str(tmp_path / "lean")],
        env=environment,
        start_new_session=True,
        stderr=subprocess.DEVNULL,
    )
    _wait_until(lambda: len(list(started.glob("*[0-9]"))) == 4)
    identifiers = [
        int(part)
        for path in started.glob("*[0-9]")
        for part in path.read_text().split()
    ]
    yield process, identifiers
    for identifier in [process.pid, *identifiers]:
        try:
            os.kill(identifier, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("number", "status"), [(signal.SIGINT, None), (signal.SIGTERM, 128 + 15)]
)
def test_signal_stops_a_run_and_its_git_commands(fetching, tmp_path, number, status):
    """One Ctrl-C, or a termination, ends everything within seconds."""
    process, identifiers = fetching

    process.send_signal(number)

    returned = process.wait(timeout=15)
    assert returned != 0 and status in (None, returned)
    assert not any(map(_is_running, identifiers))
    with sources_lock(tmp_path / "lean"):
        pass


@pytest.mark.slow
def test_git_that_survives_a_killed_run_holds_the_sources(fetching, tmp_path):
    """No other run gets the clones while something still works on them."""
    process, identifiers = fetching

    process.kill()
    process.wait()

    assert any(map(_is_running, identifiers))
    with pytest.raises(ExtractionBusyError):
        with sources_lock(tmp_path / "lean"):
            pass
    for identifier in identifiers:
        os.kill(identifier, signal.SIGKILL)
    _wait_until(lambda: not any(map(_is_running, identifiers)))
    with sources_lock(tmp_path / "lean"):
        pass


def test_signal_is_handled_while_the_program_is_waited_for():
    """The handler needs no lock that the wait it interrupts may hold."""
    with pytest.raises(SystemExit):
        with children_end_with_the_run(), child_process(["sleep", "60"]) as process:
            with process._waitpid_lock:
                signal.raise_signal(signal.SIGTERM)

    assert process.returncode is not None


def test_program_that_ignores_the_request_to_stop_is_killed(tmp_path, monkeypatch):
    """A fetch thread does not go on waiting for it once the run is ending."""
    monkeypatch.setattr(child_processes, "GRACE_SECONDS", 0.2)
    git = tmp_path / "git"
    git.write_text("#!/bin/sh\ntrap '' TERM\ntouch started\nsleep 60 & wait; wait\n")
    git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    begun = time.monotonic()

    with pytest.raises(SystemExit):
        with children_end_with_the_run(), ThreadPoolExecutor(1) as pool:
            fetch = pool.submit(run_git, ["fetch"], tmp_path)
            _wait_until((tmp_path / "started").exists)
            signal.raise_signal(signal.SIGTERM)

    assert isinstance(fetch.exception(), child_processes.RunEndingError)
    assert time.monotonic() - begun < 20


def test_handlers_are_restored(tmp_path):
    """After the sources are read, a signal does what it did before."""
    before = signal.getsignal(signal.SIGTERM)
    with sources_lock(tmp_path / "lean"):
        assert signal.getsignal(signal.SIGTERM) is not before
    assert signal.getsignal(signal.SIGTERM) is before
