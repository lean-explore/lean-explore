"""Stop the processes that git and the parser run in."""

import contextlib
import os
import signal
import subprocess


def kill_process_group(process: subprocess.Popen[bytes]) -> None:
    """Kill a running process and everything it started.

    The process must have been started in a session of its own.
    """
    # A process that was already waited for has given its identifier back,
    # and the system may have handed it to an unrelated process group.
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
