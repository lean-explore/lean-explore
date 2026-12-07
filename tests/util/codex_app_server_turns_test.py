"""Tests for how the Codex app server provider reads and ends a turn."""

import asyncio
import os
from pathlib import Path

import pytest

from lean_explore.util import codex_app_server
from lean_explore.util.text_generation import ProviderConfigurationError


def _methods(log: Path) -> list[str]:
    """List the methods the stand-in server received."""
    return log.read_text().split()


async def _until(condition) -> None:
    """Wait for something the server does after the answer is back."""
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the server did not get the message")


async def test_commentary_is_not_the_answer(server):
    """Words the model says around its answer are passed over."""
    assert await server("narrates").generate("Prompt.") == "Answer to: Prompt."


async def test_failed_turn_gives_no_answer_whatever_was_said(server):
    """A rejection ends the run even after the model has said something."""
    with pytest.raises(ProviderConfigurationError):
        await server("narrates-then-fails").generate("Prompt.")


async def test_interrupted_turn_gives_no_answer(server, caplog):
    """Text from a turn that was cut short is not kept."""
    caplog.set_level("WARNING")

    assert await server("interrupted").generate("Prompt.") is None
    assert "interrupted" in caplog.text


async def test_last_line_of_a_failure_decides(server):
    """A rejection after the retries ran out ends the run."""
    with pytest.raises(ProviderConfigurationError):
        await server("gives-up").generate("Prompt.")


def test_reason_keeps_the_lines_of_a_message():
    """An error's message is read as written, and anything else as JSON."""
    error = {"message": "first\nsecond", "additionalDetails": "third"}

    assert codex_app_server._reason(error) == "first\nsecond\nthird"
    assert codex_app_server._reason({"code": 1}) == '{"code": 1}'


async def test_finished_thread_is_given_up(server, tmp_path, monkeypatch):
    """The server is told when a thread is no longer wanted."""
    log = tmp_path / "log"
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))

    await server().generate("Prompt.")

    await _until(lambda: "thread/unsubscribe" in _methods(log))
    assert "turn/interrupt" not in _methods(log)


async def test_turn_that_ran_out_of_time_is_interrupted(server, tmp_path, monkeypatch):
    """The server stops working on a turn nobody waits for."""
    log = tmp_path / "log"
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.setattr(codex_app_server, "REQUEST_TIMEOUT_SECONDS", 0.5)

    assert await server("slow").generate("Prompt.") is None

    await _until(lambda: "thread/unsubscribe" in _methods(log))
    assert _methods(log)[-2:] == ["turn/interrupt", "thread/unsubscribe"]


async def test_turn_is_interrupted_by_the_name_it_was_announced_with(
    server, tmp_path, monkeypatch
):
    """A turn whose start was never answered is still interrupted."""
    log = tmp_path / "log"
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.setattr(codex_app_server, "REQUEST_TIMEOUT_SECONDS", 0.5)

    assert await server("late").generate("Prompt.") is None

    await _until(lambda: "thread/unsubscribe" in _methods(log))
    assert _methods(log)[-2:] == ["turn/interrupt", "thread/unsubscribe"]


async def test_answer_is_kept_when_the_server_stops_after_it(server):
    """A turn that finished keeps its answer when the server then stops."""
    generator = server("answers-then-exits")
    release = asyncio.Event()

    async def held(thread, turn):
        await release.wait()

    # Hold the caller where the server's exit is seen before it returns.
    original = generator._answer

    async def answer(prompt):
        turn = await original(prompt)
        await generator._reader
        return turn

    generator._release = held
    generator._answer = answer

    assert await generator.generate("Prompt.") == "Answer to: Prompt."
    release.set()


async def test_release_does_not_hold_up_the_caller(server, monkeypatch):
    """A server that takes no more input cannot delay an answer."""
    monkeypatch.setattr(codex_app_server, "_RELEASE_SECONDS", 0.2)
    generator = server()

    async def stuck(thread, turn):
        await asyncio.Event().wait()

    generator._release = stuck

    assert await generator.generate("Prompt.") == "Answer to: Prompt."
    assert len(generator._releases) == 1
    await _until(lambda: not generator._releases)


async def test_close_stops_a_start_that_hangs(server):
    """Closing does not wait for a server that never greets."""
    generator = server("mute")
    request = asyncio.create_task(generator.generate("Prompt."))
    await _until(lambda: generator._reader is not None)

    await asyncio.wait_for(generator.close(), 5)

    assert await request is None
    assert generator._process is None


async def test_close_waits_for_a_start_under_way(server, monkeypatch):
    """Closing while the server starts leaves nothing running."""
    generator = server()
    create = asyncio.create_subprocess_exec
    creating = asyncio.Event()

    async def slow_create(*arguments, **options):
        creating.set()
        await asyncio.sleep(0.1)
        return await create(*arguments, **options)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_create)
    request = asyncio.create_task(generator.generate("Prompt."))
    await creating.wait()

    await generator.close()

    assert generator._process is None
    assert generator._reader is None
    assert generator._directory is None
    # The request loses its server, so it has no answer.
    assert await request is None


def test_relative_home_is_linked_by_its_full_path(tmp_path, monkeypatch):
    """A home given relative to the caller still leads to the sign-in."""
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "auth.json").write_text("{}")
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_HOME", "home")

    environment = codex_app_server._environment(tmp_path / "run")

    link = Path(environment["CODEX_HOME"]) / "auth.json"
    assert os.path.isabs(os.readlink(link))
    assert link.read_text() == "{}"


def test_relative_home_is_made_absolute_when_it_is_kept(tmp_path, monkeypatch):
    """The server runs elsewhere, so a home it keeps must not be relative."""
    (tmp_path / "home").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_HOME", "home")

    environment = codex_app_server._environment(tmp_path)

    assert environment["CODEX_HOME"] == os.path.abspath("home")


def test_sign_in_that_is_a_link_is_not_pinned_to_its_target(tmp_path, monkeypatch):
    """The link leads to the user's sign-in file, wherever that then points."""
    (tmp_path / "first.json").write_text("first")
    (tmp_path / "auth.json").symlink_to(tmp_path / "first.json")
    (tmp_path / "run").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))

    environment = codex_app_server._environment(tmp_path / "run")

    link = Path(environment["CODEX_HOME"]) / "auth.json"
    assert os.readlink(link) == str(tmp_path / "auth.json")


def test_home_is_kept_when_the_sign_in_cannot_be_linked(tmp_path, monkeypatch):
    """Where links cannot be made, the user's own home is used."""
    (tmp_path / "auth.json").write_text("{}")
    (tmp_path / "run").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))

    def refuse(self, target):
        raise OSError("A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)

    environment = codex_app_server._environment(tmp_path / "run")

    assert environment["CODEX_HOME"] == str(tmp_path)
