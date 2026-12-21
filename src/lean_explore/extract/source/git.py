"""Run git on repositories that nobody has read.

Every git command of the extraction goes through ``run_git``, which decides
what git may do from a ``GitPolicy`` and from nothing else on the machine:

- The user's and the system's git configuration are not read, so no
  credential helper, URL rewrite, filter or hook of the machine takes part.
- The command gets a small environment of its own. Variables that hold
  keys, such as those of a model provider, are not passed on.
- Git never asks for a password, runs no hook, fetches no submodule, and
  does not download Git LFS objects.
- Only the transports the policy names are allowed: ``https``, and ``file``
  where the policy says so.
- The command is stopped, with every process it started, when it runs
  longer than the policy allows or when the directory it writes to grows
  past a limit.

The module knows nothing of packages or registries, so that another caller
with repositories of its own can use it as it is.
"""

import logging
import os
import signal
import subprocess
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_PASSED_VARIABLES = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "HTTPS_PROXY",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "GIT_SSL_CAINFO",
)
"""The only variables of this process that git is started with."""

_POLL_SECONDS = 1.0
"""How often a running command's time and disk use are looked at."""

_MESSAGE_LIMIT = 2000
"""Characters of git's error output kept in an exception."""


class GitError(RuntimeError):
    """A git command failed, ran too long or wrote too much."""


@dataclass(frozen=True)
class GitPolicy:
    """What git may do for one repository.

    Attributes:
        allow_file_urls: Allow the ``file`` transport, which reads a
            repository of this machine, beside ``https``.
        follow_redirects: Let the server send the first request to another
            address, as a renamed repository does. A server nobody chose
            could send it to a host inside the network.
        symbolic_links: Check symbolic links out as links. When off, a link
            is checked out as a small file holding its target, so nothing in
            the checkout leads out of it.
        timeout_seconds: How long one command may run.
    """

    allow_file_urls: bool = False
    follow_redirects: bool = False
    symbolic_links: bool = False
    timeout_seconds: float = 3600.0


TRUSTED = GitPolicy(allow_file_urls=True, follow_redirects=True, symbolic_links=True)
"""The policy for a repository that the operator named."""

UNTRUSTED = GitPolicy()
"""The policy for a repository that a tool found."""


@dataclass(frozen=True)
class SizeLimit:
    """A bound on what a command may write.

    Attributes:
        directory: The directory the command writes to.
        max_bytes: Size of the directory at which the command is stopped.
    """

    directory: Path
    max_bytes: int


def git_environment() -> dict[str, str]:
    """Return the environment git commands are started with.

    Returns:
        The variables of ``_PASSED_VARIABLES`` that are set, and those that
        keep git from reading configuration, asking for a password or
        downloading Git LFS objects.
    """
    environment = {
        name: os.environ[name] for name in _PASSED_VARIABLES if name in os.environ
    }
    environment.update(
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_SYSTEM=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_LFS_SKIP_SMUDGE="1",
        GIT_ASKPASS="",
        SSH_ASKPASS="",
    )
    return environment


def git_options(policy: GitPolicy) -> list[str]:
    """Return the ``-c`` options that put a policy into effect.

    Args:
        policy: What git may do.

    Returns:
        Arguments to place between ``git`` and its subcommand.
    """
    settings = {
        "protocol.allow": "never",
        "protocol.https.allow": "always",
        "http.followRedirects": "initial" if policy.follow_redirects else "false",
        "credential.helper": "",
        "transfer.credentialsInUrl": "die",
        "core.hooksPath": os.devnull,
        "core.fsmonitor": "false",
        "submodule.recurse": "false",
        "fetch.recurseSubmodules": "false",
        "filter.lfs.smudge": "",
        "filter.lfs.process": "",
        "filter.lfs.required": "false",
        # A collection that git starts in the background would outlive the
        # command and escape its time limit.
        "gc.auto": "0",
        "maintenance.auto": "false",
        "advice.detachedHead": "false",
    }
    if policy.allow_file_urls:
        settings["protocol.file.allow"] = "always"
    if not policy.symbolic_links:
        settings["core.symlinks"] = "false"
    options: list[str] = []
    for key, value in settings.items():
        options += ["-c", f"{key}={value}"]
    return options


def directory_size(directory: Path) -> int:
    """Return the bytes the files below a directory take, links not followed.

    Args:
        directory: Directory to measure; a missing one measures zero.

    Returns:
        The sum of the sizes of the files, each as ``lstat`` reports it.
    """
    total = 0
    for root, _, names in os.walk(directory):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue  # Removed while the walk was on its way.
    return total


def _stop(process: subprocess.Popen) -> None:
    """Kill a command with every process it started."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # The group is gone, or holds only processes that have ended and
        # are waiting to be collected, which some systems refuse to signal.
        process.kill()
    process.communicate()


def _wait(
    process: subprocess.Popen,
    command: str,
    timeout_seconds: float,
    size_limit: SizeLimit | None,
) -> tuple[str, str]:
    """Wait for a command, stopping it when it passes a limit.

    Raises:
        GitError: If the command ran too long or wrote too much.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return process.communicate(timeout=_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() > deadline:
            _stop(process)
            raise GitError(f"{command} was stopped after {timeout_seconds:.0f}s")
        if size_limit and directory_size(size_limit.directory) > size_limit.max_bytes:
            _stop(process)
            raise GitError(
                f"{command} was stopped: {size_limit.directory} grew past "
                f"{size_limit.max_bytes} bytes"
            )


def run_git(
    arguments: list[str],
    cwd: Path | None = None,
    policy: GitPolicy = TRUSTED,
    size_limit: SizeLimit | None = None,
) -> str:
    """Run a git command under a policy and return its standard output.

    Args:
        arguments: Arguments after ``git``. The caller puts ``--`` before an
            address or a ref that it did not choose itself.
        cwd: Directory to run the command in.
        policy: What git may do.
        size_limit: A directory the command writes to and the size at which
            to stop it.

    Returns:
        The command's standard output, stripped.

    Raises:
        GitError: If git exits with a non-zero status, runs longer than the
            policy allows or writes more than ``size_limit`` allows.
    """
    command = f"git {' '.join(arguments)}"
    process = subprocess.Popen(
        ["git", *git_options(policy), *arguments],
        cwd=cwd,
        env=git_environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    output, errors = _wait(process, command, policy.timeout_seconds, size_limit)
    if process.returncode != 0:
        raise GitError(f"{command} failed: {errors.strip()[:_MESSAGE_LIMIT]}")
    return output.strip()


def git_lines(
    arguments: list[str], cwd: Path | None = None, policy: GitPolicy = TRUSTED
) -> Generator[str]:
    """Run a git command and yield its output a line at a time.

    The output is never held whole, so a caller can stop reading a listing
    that turns out to have no end; the command is then stopped.

    Args:
        arguments: Arguments after ``git``.
        cwd: Directory to run the command in.
        policy: What git may do.

    Yields:
        The lines of the command's standard output, without line ends.

    Raises:
        GitError: If git exits with a non-zero status or runs longer than
            the policy allows.
    """
    command = f"git {' '.join(arguments)}"
    process = subprocess.Popen(
        ["git", *git_options(policy), *arguments],
        cwd=cwd,
        env=git_environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    deadline = time.monotonic() + policy.timeout_seconds
    finished = False
    try:
        assert process.stdout is not None
        for line in process.stdout:
            if time.monotonic() > deadline:
                raise GitError(
                    f"{command} was stopped after {policy.timeout_seconds:.0f}s"
                )
            yield line.rstrip("\n")
        finished = True
    finally:
        if not finished:
            _stop(process)
    if process.wait() != 0:
        raise GitError(f"{command} failed with status {process.returncode}")
