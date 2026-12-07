"""Fixtures shared by the tests of the text providers."""

import sys
from pathlib import Path

import pytest

from lean_explore.util import text_generation
from lean_explore.util.codex_app_server import CodexAppServerGenerator

FAKE_SERVER = Path(__file__).with_name("fake_codex_app_server.py")


@pytest.fixture
def codex_installed(monkeypatch):
    """Pretend the ``codex`` command is installed."""
    monkeypatch.setattr(text_generation.shutil, "which", lambda program: program)


@pytest.fixture
async def server(codex_installed):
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
