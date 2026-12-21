"""Run the real command line and end it, by SIGKILL, at any step.

Run as a program it reads one JSON request a line from standard input: the
arguments of the command line and, optionally, the operation to stop at. Each
request is carried out in a fork of this process, so that the slow imports
happen once. Every operation that changes the index root counts: a rename, a
link, a deletion, half a deletion, the start and the end of the switch
command. At the chosen one the process kills itself, or finds the disk full.

Embedding and indexing are replaced; everything else is what runs on a
serving server.
"""

import errno
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from lean_explore.extract.daily import __main__ as command_line
from lean_explore.extract.daily.publisher import (
    adoption,
    health,
    run,
    staging,
    switching,
)


class Operations:
    """Counts the operations of one run and ends it at the chosen one."""

    def __init__(self, root: str, stop_at: int | None, how: str):
        """Prepare to stop; ``how`` is ``kill`` or ``full``."""
        self.root, self.stop_at, self.how = root, stop_at, how
        self.count = 0

    def reach(self, *paths: object) -> None:
        """Count an operation on these paths, if they are below the root."""
        if paths and not any(self.root in str(path) for path in paths):
            return
        self.count += 1
        if self.count != self.stop_at:
            return
        if self.how == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        raise OSError(errno.ENOSPC, "No space left on device")

    def before(self, function):
        """Return a function that counts itself, then runs."""

        def counted(*arguments, **options):
            self.reach(*arguments)
            return function(*arguments, **options)

        return counted

    def install(self) -> None:
        """Count every rename, link, deletion and switch from now on."""
        remove_tree = shutil.rmtree

        def remove_in_halves(path, ignore_errors=False):
            database = Path(path) / "lean_explore.db"
            if database.exists():
                self.reach(path)
                database.unlink()
                self.reach(path)
            remove_tree(path, ignore_errors=ignore_errors)

        shutil.rmtree = remove_in_halves
        for name in ("rename", "replace", "symlink"):
            setattr(os, name, self.before(getattr(os, name)))
        Path.unlink = self.before(Path.unlink)
        shutil.copyfile = self.before(shutil.copyfile)
        follow = switching.run_switch_command

        def switch(*arguments):
            if self.how == "kill":
                self.reach()
            follow(*arguments)
            if self.how == "kill":
                self.reach()

        switching.run_switch_command = switch


async def _embed_and_index(directory, settings, live):
    (directory / "indexed").write_text("yes")
    return staging.embedding_record(directory / "lean_explore.db", settings)


def _check_indices(directory, require_view=False):
    return {"names": 2}


def carry_out(request: dict) -> int:
    """Run one command in this process and write down how many steps it took."""
    operations = Operations(request["root"], request["stop_at"], request["how"])
    operations.install()
    try:
        command_line.main(request["arguments"], standalone_mode=False)
        return 0
    except SystemExit as stopped:
        return int(stopped.code or 0)
    except Exception as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        Path(request["report"]).write_text(str(operations.count))


def main() -> None:
    """Answer each request with the exit status, negative for a signal."""
    run.embed_and_index = _embed_and_index
    run.check_indices = adoption.check_indices = _check_indices
    health.POLL_SECONDS, health.CONFIRM_SECONDS = 0.02, 0.0
    health.NOTHING_SERVED_SECONDS = 0.05
    print("ready", flush=True)
    for line in sys.stdin:
        child = os.fork()
        if child == 0:
            log = os.open(json.loads(line)["log"], os.O_WRONLY | os.O_CREAT, 0o600)
            os.dup2(log, 1)
            os.dup2(log, 2)
            status = carry_out(json.loads(line))
            sys.stdout.flush()
            os._exit(status)
        _, result = os.waitpid(child, 0)
        print(os.waitstatus_to_exitcode(result), flush=True)


class Runner:
    """The program above, as a test uses it."""

    def __init__(self, directory: Path):
        """Start the program; reports and logs go into the directory."""
        self._directory = directory
        # No proxy settings are looked up: on macOS that fails in a fork.
        environment = {**os.environ, "no_proxy": "*"}
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, sys.path))
        self._process = subprocess.Popen(
            [sys.executable, "-m", "tests.extract.daily.publisher.interrupted"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=environment,
        )
        assert self._process.stdout.readline() == "ready\n"

    def run(
        self, root: Path, *arguments: object, stop_at: int | None = None, how="kill"
    ) -> tuple[int, int]:
        """Run a command; return its exit status and the operations counted."""
        report = self._directory / "steps"
        report.unlink(missing_ok=True)
        request = {
            "root": str(root),
            "arguments": [str(argument) for argument in arguments],
            "stop_at": stop_at,
            "how": how,
            "report": str(report),
            "log": str(self._directory / "log"),
        }
        self._process.stdin.write(json.dumps(request) + "\n")
        self._process.stdin.flush()
        status = int(self._process.stdout.readline())
        return status, int(report.read_text()) if report.exists() else 0

    def close(self) -> None:
        """End the program."""
        self._process.stdin.close()
        self._process.stdout.close()
        self._process.wait(30)


if __name__ == "__main__":
    main()
