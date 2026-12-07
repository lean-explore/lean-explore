"""Tests for the provider that keeps one Codex app server running."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

from lean_explore.util import codex_app_server, text_generation
from lean_explore.util.codex_app_server import CodexAppServerGenerator
from lean_explore.util.text_generation import (
    DEFAULT_MODELS,
    ProviderConfigurationError,
    create_text_generator,
)

FAKE_SERVER = Path(__file__).with_name("fake_codex_app_server.py")


@pytest.fixture
def installed(monkeypatch):
    """Pretend the ``codex`` command is installed."""
    monkeypatch.setattr(text_generation.shutil, "which", lambda program: program)


@pytest.fixture
async def server(installed):
    """Create generators that talk to the stand-in server, and stop them."""
    started = []

    def create(behaviour: str = "answers") -> CodexAppServerGenerator:
        generator = CodexAppServerGenerator("gpt-test")
        generator.command = lambda: [sys.executable, str(FAKE_SERVER), behaviour]
        started.append(generator)
        return generator

    yield create
    for generator in started:
        await generator.close()


def test_command_switches_off_what_a_text_request_does_not_need(installed):
    """The server is started without the tool features."""
    command = CodexAppServerGenerator("gpt-test").command()

    assert command[:2] == ["codex", "app-server"]
    assert ["--disable", "shell_tool"] == command[command.index("shell_tool") - 1 :][:2]


def test_server_gets_a_home_with_only_the_sign_in(tmp_path, monkeypatch):
    """The user's configuration is left out; the stored sign-in is linked."""
    user_home = tmp_path / "user"
    user_home.mkdir()
    (user_home / "auth.json").write_text("{}")
    (user_home / "config.toml").write_text("[mcp_servers.x]")
    monkeypatch.setenv("CODEX_HOME", str(user_home))
    directory = tmp_path / "run"
    directory.mkdir()

    home = Path(codex_app_server._environment(directory)["CODEX_HOME"])

    assert [path.name for path in home.iterdir()] == ["auth.json"]
    assert (home / "auth.json").resolve() == (user_home / "auth.json").resolve()


def test_home_is_kept_when_there_is_no_stored_sign_in(tmp_path, monkeypatch):
    """With an API key and no sign-in file, the user's home is used."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))

    environment = codex_app_server._environment(tmp_path)

    assert environment["CODEX_HOME"] == str(tmp_path)


def test_missing_program(monkeypatch):
    """Without the ``codex`` command the provider cannot be created."""
    monkeypatch.setattr(text_generation.shutil, "which", lambda program: None)

    with pytest.raises(RuntimeError, match="codex"):
        CodexAppServerGenerator("gpt-test")


def test_provider_is_registered(installed):
    """The provider is created by name, with reasoning off by default."""
    generator = create_text_generator("codex-server")

    assert isinstance(generator, CodexAppServerGenerator)
    assert generator.model == DEFAULT_MODELS["codex-server"]
    assert generator.reasoning_effort == "none"


async def test_many_prompts_share_one_server(server):
    """Each prompt gets its own answer from the same process."""
    generator = server()

    answers = await asyncio.gather(*(generator.generate(f"P{i}") for i in range(12)))

    assert answers == [f"Answer to: P{i}" for i in range(12)]
    process = generator._process
    assert await generator.generate("again") == "Answer to: again"
    assert generator._process is process


async def test_server_is_restarted_after_it_stops(server):
    """A request that the server dies on fails; the next one starts it again."""
    generator = server("crash")

    assert await generator.generate("first") == "Answer to: first"
    assert await generator.generate("second") is None
    assert await generator.generate("third") == "Answer to: third"


async def test_server_that_stops_during_a_turn(server, caplog):
    """A turn the server never finishes gives no answer."""
    caplog.set_level("WARNING")

    assert await server("dies").generate("Prompt.") is None
    assert "stopped" in caplog.text


@pytest.mark.parametrize("behaviour", ["failed", "silent"])
async def test_turn_without_an_answer(server, behaviour, caplog):
    """A failed or empty turn gives no answer and does not end the run."""
    caplog.set_level("WARNING")

    assert await server(behaviour).generate("Prompt.") is None
    assert ("stream disconnected" in caplog.text) == (behaviour == "failed")


async def test_error_that_the_server_retries_is_not_a_failure(server):
    """An error reported with a retry to come does not hide the answer."""
    assert await server("retried").generate("Prompt.") == "Answer to: Prompt."


@pytest.mark.parametrize("behaviour", ["rejected", "refused"])
async def test_rejection_ends_the_run(server, behaviour):
    """A missing sign-in is permanent, in a turn or when the server starts."""
    with pytest.raises(ProviderConfigurationError):
        await server(behaviour).generate("Prompt.")


async def test_request_that_runs_out_of_time(server, monkeypatch, caplog):
    """A turn that does not finish in time gives no answer."""
    caplog.set_level("WARNING")
    monkeypatch.setattr(codex_app_server, "REQUEST_TIMEOUT_SECONDS", 0.2)

    assert await server("slow").generate("Prompt.") is None
    assert "timed out" in caplog.text


@pytest.mark.parametrize("behaviour", ["mute", "hangs"])
async def test_server_that_never_answers_a_request(server, behaviour, monkeypatch):
    """A server that hangs while starting or opening a thread gives no answer."""
    monkeypatch.setattr(codex_app_server, "REQUEST_TIMEOUT_SECONDS", 0.5)

    assert await server(behaviour).generate("Prompt.") is None


async def test_server_that_was_never_greeted_is_stopped(server, monkeypatch):
    """A start that runs out of time leaves no half-started server behind."""
    monkeypatch.setattr(codex_app_server, "REQUEST_TIMEOUT_SECONDS", 0.5)
    generator = server("mute")

    await generator.generate("Prompt.")

    assert generator._process is None
    assert generator._reader is None


async def test_request_after_the_reader_has_ended(server):
    """A request sent once the server's output has closed fails at once."""
    generator = server()
    await generator.generate("Prompt.")
    generator._reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await generator._reader

    with pytest.raises(codex_app_server.CodexServerError):
        await generator._request("thread/start", {})


async def test_close_stops_the_server(server):
    """Closing stops the process, and closing twice is harmless."""
    generator = server()
    await generator.generate("Prompt.")
    process_id = generator._process.pid

    await generator.close()
    await generator.close()

    with pytest.raises(ProcessLookupError):
        os.kill(process_id, 0)
    with pytest.raises(codex_app_server.CodexServerError):
        await generator._send({"method": "initialized"})
