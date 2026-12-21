"""Run git on repositories that nobody has vetted.

Every git command on a discovered repository goes through ``GitRunner``. It
gives git a configuration and an environment of its own, so that nothing the
user or the machine has configured applies and no credential or API key of the
calling process is visible to git or to anything git starts:

- no system or user configuration, no credential helper, no prompt;
- only HTTPS as a transport (and local files when a test asks for them);
- no hooks, no file system monitor, no submodules, no LFS or other filters, and
  symbolic links written as plain files;
- no download that git starts on its own: a missing object is an error;
- a time limit, and optionally a size limit on a directory, after which the
  whole process group is killed.
"""

import contextlib
import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from lean_explore.extract.discovery.sources.processes import kill_process_group

logger = logging.getLogger(__name__)

SAFETY_CONFIGURATION = (
    "core.hooksPath=/dev/null",
    "core.fsmonitor=false",
    "core.symlinks=false",
    "core.attributesFile=/dev/null",
    "core.askPass=",
    "credential.helper=",
    "protocol.allow=never",
    "protocol.https.allow=always",
    "submodule.recurse=false",
    "fetch.recurseSubmodules=false",
    "filter.lfs.smudge=",
    "filter.lfs.clean=",
    "filter.lfs.process=",
    "filter.lfs.required=false",
    "gc.auto=0",
    "maintenance.auto=false",
    "advice.detachedHead=false",
)
"""Configuration passed with ``-c`` to every command, in this order."""

_INHERITED_VARIABLES = (
    "PATH",
    "TMPDIR",
    "SYSTEMROOT",
    "HTTPS_PROXY",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)
"""The only variables of the calling process that git sees."""

_POLL_SECONDS = 0.2
_STDERR_CHARACTERS = 300

_EXTERNAL_MESSAGE = re.compile(
    # The connection: anything curl reports but an HTTP status, and the
    # statuses of a service that is overloaded.
    r"unable to access '[^']*': (?!The requested URL returned error: (?!429|50[234]))"
    # This machine.
    r"|No space left on device|Disk quota exceeded|Read-only file system"
    r"|Too many open files|Cannot allocate memory|Permission denied",
    re.IGNORECASE,
)
"""Messages of a git command whose failure says nothing about the repository."""


class FetchError(RuntimeError):
    """A git command that failed or ran out of time.

    Attributes:
        external: Whether the cause is known to be the connection, the service
            or this machine, and not the repository.
    """

    def __init__(self, message: str, external: bool = False):
        """Store the message and where the cause lies."""
        super().__init__(message)
        self.external = external


class SizeLimitExceeded(FetchError):
    """A git command that was killed because it wrote too much."""


@dataclass(frozen=True)
class SizeLimit:
    """The most bytes a directory may hold while a command runs."""

    directory: Path
    max_bytes: int

    def exceeded(self) -> bool:
        """Tell whether the directory holds more than that."""
        return directory_bytes(self.directory) > self.max_bytes


def git_environment() -> dict[str, str]:
    """Build the environment of a git command.

    Returns:
        A few inherited variables (path, temporary directory, proxy and
        certificate settings) and the variables that switch off user and system
        configuration, prompts, LFS downloads and lazy fetches. Nothing else of
        the calling process is passed on.
    """
    environment = {
        name: os.environ[name] for name in _INHERITED_VARIABLES if name in os.environ
    }
    environment.update(
        HOME=os.devnull,
        XDG_CONFIG_HOME=os.devnull,
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_SYSTEM=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_ATTR_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_ASKPASS="",
        GIT_LFS_SKIP_SMUDGE="1",
        GIT_NO_LAZY_FETCH="1",
        GIT_OPTIONAL_LOCKS="0",
        LC_ALL="C",
    )
    return environment


def directory_bytes(directory: Path) -> int:
    """Return the total size of the files below a directory, links not followed."""
    total = 0
    for root, _, names in os.walk(directory):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_size
    return total


@dataclass(frozen=True)
class GitRunner:
    """Run git commands with the safety configuration.

    Attributes:
        timeout_seconds: Time one command may take.
        allow_file_protocol: Also allow fetching from local repositories. Only
            tests set this; everything else stays as shipped.
    """

    timeout_seconds: float = 600.0
    allow_file_protocol: bool = False

    def command(self, arguments: list[str]) -> list[str]:
        """Return the full command line of a git command."""
        configuration = list(SAFETY_CONFIGURATION)
        if self.allow_file_protocol:
            configuration.append("protocol.file.allow=always")
        flags = [part for item in configuration for part in ("-c", item)]
        return ["git", *flags, *arguments]

    def _start(
        self,
        arguments: list[str],
        directory: Path,
        stdin: int | IO[bytes],
        stderr: int,
    ) -> subprocess.Popen[bytes]:
        """Start a git command in a process group of its own."""
        return subprocess.Popen(
            self.command(arguments),
            cwd=directory,
            env=git_environment(),
            start_new_session=True,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=stderr,
        )

    def run(
        self,
        arguments: list[str],
        directory: Path,
        stdin: bytes | None = None,
        size_limit: SizeLimit | None = None,
    ) -> bytes:
        """Run a git command and return its standard output.

        Args:
            arguments: Arguments after ``git``.
            directory: Directory to run in.
            stdin: Bytes for the command's standard input.
            size_limit: Limit on a directory, checked while the command runs.

        Returns:
            The command's standard output.

        Raises:
            SizeLimitExceeded: If the directory grew past its limit.
            FetchError: If git fails or runs out of time.
        """
        process = self._start(
            arguments,
            directory,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + self.timeout_seconds
        pending = stdin
        while True:
            try:
                output, errors = process.communicate(pending, timeout=_POLL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                pending = None
                self._enforce(process, arguments, deadline, size_limit)
        if process.returncode != 0:
            message = errors.decode("utf-8", "replace").strip()
            raise FetchError(
                f"git {arguments[0]} failed: {message[:_STDERR_CHARACTERS]}",
                external=bool(_EXTERNAL_MESSAGE.search(message)),
            )
        # A fast command can finish between two checks of the directory.
        if size_limit and size_limit.exceeded():
            raise SizeLimitExceeded(
                f"git {arguments[0]} wrote more than {size_limit.max_bytes} bytes"
            )
        return output

    def _enforce(
        self,
        process: subprocess.Popen[bytes],
        arguments: list[str],
        deadline: float,
        size_limit: SizeLimit | None,
    ) -> None:
        """Kill a running command that is over its time or size limit."""
        error: FetchError | None = None
        if time.monotonic() > deadline:
            error = FetchError(f"git {arguments[0]} timed out")
        elif size_limit and size_limit.exceeded():
            error = SizeLimitExceeded(
                f"git {arguments[0]} was writing more than {size_limit.max_bytes} bytes"
            )
        if error is None:
            return
        kill_process_group(process)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.communicate(timeout=5)
        raise error

    @contextlib.contextmanager
    def stream(
        self, arguments: list[str], directory: Path, stdin: Path | None = None
    ) -> Iterator[subprocess.Popen[bytes]]:
        """Start a git command whose output the caller reads as it comes.

        The command is killed when the block ends, so the caller may stop
        reading at any point, and when the time limit passes.

        Args:
            arguments: Arguments after ``git``.
            directory: Directory to run in.
            stdin: File the command reads as its standard input.

        Yields:
            The running process; read its ``stdout``.
        """
        with contextlib.ExitStack() as stack:
            source = stack.enter_context(stdin.open("rb")) if stdin else None
            process = self._start(
                arguments,
                directory,
                stdin=source if source else subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            timer = threading.Timer(self.timeout_seconds, kill_process_group, [process])
            timer.start()
            try:
                yield process
            finally:
                timer.cancel()
                kill_process_group(process)
                if process.stdout:
                    process.stdout.close()
                process.wait()
