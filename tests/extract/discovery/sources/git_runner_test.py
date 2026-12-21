"""Tests for the hardened git runner, with its shipped configuration."""

import os
import time

import pytest

from lean_explore.extract.discovery.sources import (
    SAFETY_CONFIGURATION,
    FetchError,
    GitRunner,
    SizeLimit,
    SizeLimitExceeded,
    directory_bytes,
    git_environment,
)
from tests.extract.discovery.helpers import LOCAL_RUNNER, serve


def test_command_carries_every_safety_setting():
    """The shipped settings come first; a test runner only adds the file transport."""
    shipped = GitRunner().command(["status"])
    for setting in SAFETY_CONFIGURATION:
        assert shipped[shipped.index(setting) - 1] == "-c"
    assert "protocol.allow=never" in shipped
    assert "protocol.https.allow=always" in shipped
    assert "core.symlinks=false" in shipped
    assert not any("protocol.file" in part for part in shipped)
    local = LOCAL_RUNNER.command(["status"])
    assert local[: len(shipped) - 1] == shipped[:-1]
    assert local[-3:] == ["-c", "protocol.file.allow=always", "status"]


def test_environment_drops_secrets_and_user_configuration(monkeypatch):
    """Git gets a small environment of its own."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.setenv("GH_TOKEN", "secret-token")
    monkeypatch.setenv("GIT_SSH_COMMAND", "touch /tmp/owned")
    environment = git_environment()
    assert "secret-key" not in environment.values()
    assert "secret-token" not in environment.values()
    assert "GIT_SSH_COMMAND" not in environment
    assert environment["GIT_CONFIG_GLOBAL"] == os.devnull
    assert environment["GIT_CONFIG_NOSYSTEM"] == "1"
    assert environment["GIT_TERMINAL_PROMPT"] == "0"
    assert environment["GIT_NO_LAZY_FETCH"] == "1"
    assert environment["PATH"] == os.environ["PATH"]


def test_git_sees_neither_secrets_nor_the_user_configuration(tmp_path, monkeypatch):
    """A real git process has no API key and ignores the user's configuration."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[user]\n\tname = leaked-configuration\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-key")
    monkeypatch.setenv("GH_TOKEN", "secret-token")
    runner = GitRunner(timeout_seconds=30)
    runner.run(["init", "--quiet"], tmp_path)
    configuration = runner.run(["config", "--list"], tmp_path).decode()
    assert "leaked-configuration" not in configuration
    assert "protocol.allow=never" in configuration
    environment = runner.run(["-c", "alias.environment=!env", "environment"], tmp_path)
    assert b"secret-key" not in environment
    assert b"secret-token" not in environment


def test_only_https_is_allowed_as_shipped(tmp_path):
    """The shipped runner refuses the file and ext transports."""
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "A.lean").write_text("theorem a : True := trivial\n")
    address, _ = serve(origin)
    clone = tmp_path / "clone"
    clone.mkdir()
    runner = GitRunner(timeout_seconds=30)
    runner.run(["init", "--quiet"], clone)
    with pytest.raises(FetchError, match="not allowed"):
        runner.run(["fetch", "--quiet", "--", address], clone)
    marker = tmp_path / "ran"
    with pytest.raises(FetchError):
        runner.run(["fetch", "--quiet", "--", f"ext::touch {marker}"], clone)
    assert not marker.exists()
    assert LOCAL_RUNNER.run(["ls-remote", "--", address], clone)


def test_failure_carries_the_message(tmp_path):
    """A failing command raises with git's error text."""
    with pytest.raises(FetchError, match="git rev-parse failed"):
        GitRunner(timeout_seconds=30).run(["rev-parse", "HEAD"], tmp_path)


@pytest.mark.parametrize(
    ("message", "external"),
    [
        ("unable to access 'https://github.com/a/b/': Could not resolve host: x", True),
        ("unable to access 'https://x/': Failed to connect to x port 443", True),
        ("unable to access 'https://x/': The requested URL returned error: 503", True),
        ("unable to access 'https://x/': The requested URL returned error: 429", True),
        ("unable to access 'https://x/': The requested URL returned error: 403", False),
        ("unable to access 'https://x/': The requested URL returned error: 500", False),
        ("could not read Username for 'https://github.com'", False),
        ("write error: No space left on device", True),
        ("could not open '.git/objects': Permission denied", True),
        ("early EOF", False),
    ],
)
def test_failures_outside_the_repository_are_told_apart(tmp_path, message, external):
    """The connection, a busy service and this machine are not the repository."""
    script = tmp_path / "fail.sh"
    script.write_text(f"cat >&2 <<'EOF'\nfatal: {message}\nEOF\nexit 128\n")
    with pytest.raises(FetchError) as raised:
        GitRunner(timeout_seconds=30).run(
            ["-c", f"alias.broken=!sh '{script}'", "broken"], tmp_path
        )
    assert message in str(raised.value)
    assert raised.value.external is external


def _process_exists(process_id: int) -> bool:
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    return True


def test_timeout_kills_the_whole_process_group(tmp_path):
    """A command over its time limit is killed with everything it started."""
    runner = GitRunner(timeout_seconds=1)
    runner.run(["init", "--quiet"], tmp_path)
    script = "!sh -c 'echo $$ > child.pid; sleep 60'"
    started = time.monotonic()
    with pytest.raises(FetchError, match="timed out"):
        runner.run(["-c", f"alias.wait={script}", "wait"], tmp_path)
    assert time.monotonic() - started < 20
    child = int((tmp_path / "child.pid").read_text())
    deadline = time.monotonic() + 5
    while _process_exists(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _process_exists(child)


def test_size_limit_kills_a_command_that_writes_too_much(tmp_path):
    """A command is killed once the watched directory passes its limit."""
    runner = GitRunner(timeout_seconds=60)
    runner.run(["init", "--quiet"], tmp_path)
    script = "!sh -c 'head -c 3000000 /dev/zero > big.bin; sleep 60'"
    started = time.monotonic()
    with pytest.raises(SizeLimitExceeded):
        runner.run(
            ["-c", f"alias.fill={script}", "fill"],
            tmp_path,
            size_limit=SizeLimit(tmp_path, 1_000_000),
        )
    assert time.monotonic() - started < 20


def test_stream_can_be_abandoned(tmp_path):
    """A streamed command is killed when the caller stops reading."""
    runner = GitRunner(timeout_seconds=60)
    runner.run(["init", "--quiet"], tmp_path)
    script = "!sh -c 'yes path'"
    with runner.stream(["-c", f"alias.flood={script}", "flood"], tmp_path) as process:
        assert process.stdout.read(10) == b"path\npath\n"
    assert process.poll() is not None


def test_directory_bytes_does_not_follow_links(tmp_path):
    """Sizes are summed without following symbolic links."""
    (tmp_path / "a").write_bytes(b"x" * 10)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"y" * 5)
    os.symlink("/etc", tmp_path / "link")
    assert 15 <= directory_bytes(tmp_path) < 200
