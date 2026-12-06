"""Tests for stopping a provider that the pipeline started."""

from lean_explore.extract.informalize import pipeline
from tests.extract.builders import FakeTextGenerator, make_declaration
from tests.extract.informalize.pipeline_test import _informalize


class ClosingGenerator(FakeTextGenerator):
    """A model that keeps something running until it is closed."""

    closed = 0

    async def close(self) -> None:
        """Count the call."""
        self.closed += 1


async def test_provider_created_by_the_run_is_closed(
    tmp_path, previous_runs, monkeypatch
):
    """A provider the pipeline creates is stopped when the run ends."""
    generator = ClosingGenerator()
    monkeypatch.setattr(pipeline, "create_text_generator", lambda *settings: generator)

    stored = await _informalize(tmp_path, [make_declaration("Base")])

    assert stored["Base"].informalization
    assert generator.closed == 1


async def test_provider_passed_in_is_left_running(tmp_path, previous_runs):
    """A provider the caller made is the caller's to stop."""
    generator = ClosingGenerator()

    await _informalize(tmp_path, [make_declaration("Base")], generator)

    assert generator.closed == 0
