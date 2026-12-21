"""Run the programs an extraction starts so that none outlives it.

Fetching and parsing start other programs, which work on the package sources
that the run holds a lock on. A program that went on after the run had ended
could change a clone that the next run is reading, so:

- Each program is started through ``child_process``, in a process group of
  its own, and is stopped with everything it started when the block that uses
  it is left, however that happens.
- While ``children_end_with_the_run`` is in effect, a signal that ends the
  run stops the programs first.
- Each program inherits the lock's file. A run that is killed outright cannot
  stop anything, but the lock is then held until its last program has ended.

A program is asked to stop with ``SIGTERM``, on which git removes its lock
files, and is killed if it has not after ``GRACE_SECONDS``.

The signal handler only asks the programs to stop and raises. It runs in the
middle of whatever the main thread was doing, which may be holding any lock,
so it takes none and waits for nothing: each program is waited for by the
block that uses it, in its own thread.
"""

import os
import signal
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import IO, NoReturn

GRACE_SECONDS = 5.0
"""How long a program may take to stop when asked to, before it is killed."""

_ENDING_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP")

_running: set[subprocess.Popen[str]] = set()
_inherited: set[int] = set()
_ending = threading.Event()


class RunEndingError(RuntimeError):
    """A program is not run any further, because a signal is ending the run."""


def _signal_group(process: subprocess.Popen[str], number: int) -> None:
    """Send a signal to a program and to everything it started."""
    try:
        os.killpg(process.pid, number)
    except (ProcessLookupError, PermissionError):
        # The group is gone, or holds only processes that have ended and
        # are waiting to be collected, which some systems refuse to signal.
        process.send_signal(number)


def stop(process: subprocess.Popen[str]) -> None:
    """End a program with everything it started, and wait until it has.

    Args:
        process: A program that ``child_process`` started.
    """
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    # Also when it has ended: what it started may not have.
    _signal_group(process, signal.SIGKILL)
    try:
        process.wait(GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass  # The system will not let go of it; waiting longer cannot help.


def check_run_goes_on() -> None:
    """Leave a loop that waits for a program when the run is being ended.

    Raises:
        RunEndingError: If a signal is ending the run.
    """
    if _ending.is_set():
        raise RunEndingError("the run is being stopped")


@contextmanager
def child_process(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    directory: Path | None = None,
    output: int = subprocess.DEVNULL,
    errors: int | IO[bytes] = subprocess.DEVNULL,
) -> Iterator[subprocess.Popen[str]]:
    """Start a program without input and stop it when the block is left.

    Args:
        command: The program and its arguments.
        environment: Its environment variables; None for those of this process.
        directory: The directory it runs in; None for the current one.
        output: Where its standard output goes, such as ``subprocess.PIPE``,
            which is read as text.
        errors: The same for its standard error; a file can be given too.

    Yields:
        The started program.

    Raises:
        RunEndingError: If the run is being ended by a signal.
    """
    check_run_goes_on()
    process = subprocess.Popen(
        command,
        cwd=directory,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=errors,
        text=True,
        errors="replace",
        start_new_session=True,
        pass_fds=tuple(_inherited),
    )
    _running.add(process)
    try:
        # A signal that came while it was started did not reach it.
        check_run_goes_on()
        yield process
    finally:
        if process.poll() is None:
            stop(process)
        for pipe in (process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()
        _running.discard(process)


def _end_run(number: int, frame: FrameType | None) -> NoReturn:
    """Handle a signal that ends the run: ask every program to stop, and raise."""
    _ending.set()
    for process in list(_running):
        _signal_group(process, signal.SIGTERM)
    if number == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + number)


@contextmanager
def children_end_with_the_run(lock_descriptor: int | None = None) -> Iterator[None]:
    """Make sure that programs started in the block do not outlive the run.

    Args:
        lock_descriptor: Descriptor of the file whose lock says that the run
            is using what the programs work on; None if there is no lock.

    Yields:
        Nothing. Signal handlers can only be set in the main thread, so in
        another one the programs do no more than inherit the lock.
    """
    previous: dict[int, Callable[[int, FrameType | None], object] | int] = {}
    if threading.current_thread() is threading.main_thread():
        for name in _ENDING_SIGNALS:
            number = getattr(signal, name, None)
            # One that is ignored, as under nohup, stays ignored.
            if number and signal.getsignal(number) is not signal.SIG_IGN:
                previous[number] = signal.signal(number, _end_run) or signal.SIG_DFL
    if lock_descriptor is not None:
        _inherited.add(lock_descriptor)
    try:
        yield
    finally:
        _inherited.discard(lock_descriptor)  # type: ignore[arg-type]
        for number, handler in previous.items():
            signal.signal(number, handler)
        _ending.clear()
