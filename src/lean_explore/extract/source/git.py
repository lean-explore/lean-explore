"""Run git, also on repositories that nobody has read.

Every git command of the extraction goes through ``run_git``. Whatever the
repository:

- Git never asks for a password, runs no hook, fetches no submodule, and
  does not download Git LFS objects.
- The command is stopped, with every process it started, when it runs
  longer than the policy allows, when it writes more than a limit, or when
  the run ends (see :mod:`lean_explore.extract.source.child_processes`).

A repository that the operator named is otherwise fetched as the user who
runs the extraction would fetch it, so proxies, certificates, credentials
and URL rewrites of the machine's git configuration work. For any other
repository git is isolated, and decides from its ``GitPolicy`` alone:

- The user's and the system's git configuration are not read, so no
  credential helper, URL rewrite or filter of the machine takes part.
- The command gets a small environment of its own. Variables that hold
  keys, such as those of a model provider, are not passed on.
- Only the transports the policy names are allowed: ``https``, and ``file``
  where the policy says so. Redirects are not followed, as a server nobody
  chose could send git to a host inside the network.
- A symbolic link is checked out as a small file holding its target, so
  nothing in the checkout leads out of it.

The module knows nothing of packages or registries, so that another caller
with repositories of its own can use it as it is.
"""

import os
import subprocess
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract.source.child_processes import (
    check_run_goes_on,
    child_process,
    stop,
)

_PASSED_VARIABLES = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "GIT_SSL_CAINFO",
)
"""The only variables of this process that an isolated git is started with."""

_REPOSITORY_VARIABLES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
"""Variables that would point git at another repository than its directory's."""

_POLL_SECONDS = 1.0
"""How often a running command's time and disk use are looked at."""

_MESSAGE_LIMIT = 2000
"""Characters of git's error output kept in an exception."""


class GitError(RuntimeError):
    """A git command failed, ran too long or wrote too much."""


class GitLimitError(GitError):
    """A git command, or what it was asked for, passed a limit.

    Unlike another failure, it says nothing against the clone the command
    was run in, and trying again would only pass the limit again.
    """


@dataclass(frozen=True)
class GitPolicy:
    """What git may do for one repository.

    Attributes:
        isolated: Keep git from the machine's configuration and environment,
            and hold it to the restrictions the module describes.
        allow_file_urls: Allow an isolated git the ``file`` transport, which
            reads a repository of this machine, beside ``https``.
        timeout_seconds: How long one command may run.
    """

    isolated: bool = True
    allow_file_urls: bool = False
    timeout_seconds: float = 3600.0


TRUSTED = GitPolicy(isolated=False)
"""The policy for a repository that the operator named."""


@dataclass(frozen=True)
class SizeLimit:
    """A bound on what a command may write.

    Attributes:
        directory: The directory the command writes to.
        max_bytes: How much the directory may grow before the command is
            stopped. What was in it before does not count.
    """

    directory: Path
    max_bytes: int


def git_environment(policy: GitPolicy) -> dict[str, str]:
    """Return the environment git commands are started with.

    Args:
        policy: What git may do.

    Returns:
        This process's environment, or for an isolated git the variables of
        ``_PASSED_VARIABLES`` alone; with those that keep git from asking for
        a password or downloading Git LFS objects.
    """
    quiet = {"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    if not policy.isolated:
        return {
            name: value
            for name, value in os.environ.items()
            if name not in _REPOSITORY_VARIABLES
        } | quiet
    passed = {
        name: os.environ[name] for name in _PASSED_VARIABLES if name in os.environ
    }
    return passed | {
        **quiet,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
    }


def git_options(policy: GitPolicy) -> list[str]:
    """Return the ``-c`` options that put a policy into effect.

    Args:
        policy: What git may do.

    Returns:
        Arguments to place between ``git`` and its subcommand.
    """
    settings = {
        "core.hooksPath": os.devnull,
        # A clone on a mounted volume can belong to another user. Nothing it
        # configures is run: its hooks and monitor are turned off here.
        "safe.directory": "*",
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
        # Nothing reads the reflog, and it would keep every earlier commit.
        "core.logAllRefUpdates": "false",
        # A command whose run was killed has nobody left to time it, and it
        # still holds the sources; a server that went silent must end it.
        "http.lowSpeedLimit": "1000",
        "http.lowSpeedTime": "900",
        "advice.detachedHead": "false",
    }
    if policy.isolated:
        settings |= {
            "protocol.allow": "never",
            "protocol.https.allow": "always",
            "protocol.file.allow": "always" if policy.allow_file_urls else "never",
            "http.followRedirects": "false",
            "credential.helper": "",
            "transfer.credentialsInUrl": "die",
            "core.symlinks": "false",
        }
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


def _wait(
    process: subprocess.Popen,
    command: str,
    timeout_seconds: float,
    size_limit: SizeLimit | None,
) -> tuple[str, str]:
    """Wait for a command until it ends or passes a limit.

    Raises:
        GitLimitError: If the command ran too long or wrote too much.
    """
    deadline = time.monotonic() + timeout_seconds
    size_before = directory_size(size_limit.directory) if size_limit else 0
    while True:
        try:
            return process.communicate(timeout=_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            check_run_goes_on()
        if time.monotonic() > deadline:
            raise GitLimitError(f"{command} was stopped after {timeout_seconds:.0f}s")
        if size_limit is None:
            continue
        written = directory_size(size_limit.directory) - size_before
        if written > size_limit.max_bytes:
            raise GitLimitError(
                f"{command} was stopped: it wrote more than "
                f"{size_limit.max_bytes} bytes to {size_limit.directory}"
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
        size_limit: A directory the command writes to and how much it may
            write there.

    Returns:
        The command's standard output, stripped.

    Raises:
        GitLimitError: If git runs longer than the policy allows or writes
            more than ``size_limit`` allows.
        GitError: If git exits with a non-zero status.
    """
    command = f"git {' '.join(arguments)}"
    with child_process(
        ["git", *git_options(policy), *arguments],
        cwd=cwd,
        env=git_environment(policy),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    ) as process:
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
        GitLimitError: If git runs longer than the policy allows.
        GitError: If git exits with a non-zero status.
    """
    command = f"git {' '.join(arguments)}"
    expired = threading.Event()
    with child_process(
        ["git", *git_options(policy), *arguments],
        cwd=cwd,
        env=git_environment(policy),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    ) as process:

        def expire() -> None:
            expired.set()
            stop(process)

        # A command that prints nothing would never return to a loop that
        # looks at the time.
        timer = threading.Timer(policy.timeout_seconds, expire)
        timer.daemon = True
        timer.start()
        try:
            assert process.stdout is not None
            for line in process.stdout:
                yield line.rstrip("\n")
            process.wait()
        finally:
            timer.cancel()
    if expired.is_set():
        raise GitLimitError(
            f"{command} was stopped after {policy.timeout_seconds:.0f}s"
        )
    if process.returncode != 0:
        raise GitError(f"{command} failed with status {process.returncode}")
