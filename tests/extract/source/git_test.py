"""Tests for running git on repositories that nobody has read."""

import os
import sys
import time

import pytest

from lean_explore.extract.source import git as git_module
from lean_explore.extract.source.git import (
    TRUSTED,
    GitError,
    GitPolicy,
    SizeLimit,
    directory_size,
    git_environment,
    git_lines,
    git_options,
    run_git,
)
from tests.extract.source.fixtures import make_repository


def test_environment_carries_no_secrets_and_reads_no_configuration(monkeypatch):
    """Keys of this process, and the machine's git configuration, stay out."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i key")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")

    environment = git_environment(GitPolicy())

    assert "OPENROUTER_API_KEY" not in environment
    assert "GIT_SSH_COMMAND" not in environment and "HOME" not in environment
    assert environment["HTTPS_PROXY"] == "http://proxy.example:3128"
    assert environment["GIT_CONFIG_GLOBAL"] == os.devnull
    assert environment["GIT_CONFIG_NOSYSTEM"] == "1"
    assert environment["GIT_TERMINAL_PROMPT"] == "0"
    assert environment["GIT_LFS_SKIP_SMUDGE"] == "1"


def test_configuration_of_the_machine_is_not_read(tmp_path, monkeypatch):
    """The user's settings count for a named repository alone."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[user]\n\tname = From The Machine\n")
    monkeypatch.setenv("HOME", str(home))
    repository = make_repository(tmp_path / "r", {"A.lean": "def a := 1\n"})

    asked = ["config", "--default", "none", "user.name"]
    assert run_git(asked, repository, GitPolicy()) == "none"
    assert run_git(asked, repository, TRUSTED) == "From The Machine"


def test_options_of_the_untrusted_policy():
    """A repository a tool found gets https alone, no redirects and no links."""
    options = git_options(GitPolicy())
    settings = dict(option.split("=", 1) for option in options[1::2])

    assert options[0::2] == ["-c"] * (len(options) // 2)
    assert settings["protocol.allow"] == "never"
    assert settings["protocol.https.allow"] == "always"
    assert settings["protocol.file.allow"] == "never"
    assert settings["http.followRedirects"] == "false"
    assert settings["core.symlinks"] == "false"
    assert settings["core.hooksPath"] == os.devnull
    assert settings["credential.helper"] == ""
    assert settings["submodule.recurse"] == "false"


def test_named_repository_is_fetched_as_the_user_would(monkeypatch):
    """Proxies, credentials and transports of the machine are left alone."""
    monkeypatch.setenv("GIT_SSH_COMMAND", "ssh -i key")
    monkeypatch.setenv("GIT_DIR", "/elsewhere/.git")
    settings = dict(option.split("=", 1) for option in git_options(TRUSTED)[1::2])
    environment = git_environment(TRUSTED)

    assert not any(key.startswith(("protocol.", "http.follow")) for key in settings)
    assert "credential.helper" not in settings and "core.symlinks" not in settings
    assert settings["core.hooksPath"] == os.devnull
    assert environment["GIT_SSH_COMMAND"] == "ssh -i key"
    assert environment["GIT_TERMINAL_PROMPT"] == "0"
    assert "GIT_CONFIG_GLOBAL" not in environment and "GIT_DIR" not in environment


@pytest.mark.parametrize(
    "address", ["{path}", "file://{path}", "ssh://localhost{path}", "ext::sh -c id"]
)
def test_other_transports_are_refused(tmp_path, address):
    """Without leave to read this machine, only https reaches a repository."""
    origin = make_repository(tmp_path / "origin", {"A.lean": "def a := 1\n"})
    with pytest.raises(GitError):
        run_git(["ls-remote", "--", address.format(path=origin)], policy=GitPolicy())
    allowed = GitPolicy(allow_file_urls=True)
    assert run_git(["ls-remote", "--", origin.as_uri()], policy=allowed)


def test_hooks_of_a_clone_do_not_run(tmp_path):
    """A hook that got into a clone's directory is not run on checkout."""
    repository = make_repository(tmp_path / "r", {"A.lean": "def a := 1\n"})
    marker = tmp_path / "ran"
    hook = repository / ".git" / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)

    run_git(["checkout", "--force", "--detach", "HEAD"], repository, GitPolicy())

    assert not marker.exists()


def _fake_git(tmp_path, monkeypatch, script: str) -> None:
    """Put a program named git, written in Python, first on the search path."""
    directory = tmp_path / "bin"
    directory.mkdir()
    program = directory / "git"
    program.write_text(f"#!{sys.executable}\n{script}")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(git_module, "_POLL_SECONDS", 0.05)


def test_command_that_runs_too_long_is_stopped_with_its_children(tmp_path, monkeypatch):
    """The time limit ends the command and every process it started."""
    child = tmp_path / "child.pid"
    _fake_git(
        tmp_path,
        monkeypatch,
        "import subprocess, sys, time\n"
        "sleep = [sys.executable, '-c', 'import time; time.sleep(60)']\n"
        "child = subprocess.Popen(sleep)\n"
        f"open({str(child)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n",
    )
    started = time.monotonic()

    with pytest.raises(GitError, match="stopped after"):
        run_git(["fetch"], policy=GitPolicy(timeout_seconds=4))

    assert time.monotonic() - started < 40
    with pytest.raises(ProcessLookupError):
        for _ in range(100):  # Until the system has removed the process.
            os.kill(int(child.read_text()), 0)
            time.sleep(0.1)


def test_command_that_writes_too_much_is_stopped(tmp_path, monkeypatch):
    """A download that outgrows its limit is ended, not waited for."""
    target = tmp_path / "clone"
    target.mkdir()
    _fake_git(
        tmp_path,
        monkeypatch,
        "import time\n"
        f"open({str(target / 'pack')!r}, 'wb').write(b'x' * 200_000)\n"
        "time.sleep(60)\n",
    )

    with pytest.raises(GitError, match="wrote more than"):
        run_git(["fetch"], size_limit=SizeLimit(target, 100_000))

    assert directory_size(target) == 200_000


def test_limit_counts_what_the_command_writes(tmp_path, monkeypatch):
    """A clone that already holds more than the limit can still be fetched into."""
    target = tmp_path / "clone"
    target.mkdir()
    (target / "earlier").write_bytes(b"x" * 200_000)
    _fake_git(
        tmp_path,
        monkeypatch,
        "import time\n"
        f"open({str(target / 'pack')!r}, 'wb').write(b'x' * 50_000)\n"
        "time.sleep(0.5)\n",
    )

    run_git(["fetch"], size_limit=SizeLimit(target, 100_000))

    assert directory_size(target) == 250_000


def test_listing_can_be_left_early(tmp_path, monkeypatch):
    """Output is read a line at a time, and leaving it stops the command."""
    _fake_git(
        tmp_path,
        monkeypatch,
        "import sys\nfor index in range(10**9):\n    print(index, flush=True)\n",
    )
    lines = git_lines(["ls-tree"])

    assert [next(lines) for _ in range(3)] == ["0", "1", "2"]
    lines.close()


def test_failure_carries_the_message_of_git(tmp_path):
    """A failed command raises with what git said."""
    with pytest.raises(GitError, match="git rev-parse HEAD failed"):
        run_git(["rev-parse", "HEAD"], tmp_path)
    with pytest.raises(GitError, match="failed with status"):
        list(git_lines(["rev-parse", "HEAD"], tmp_path))
