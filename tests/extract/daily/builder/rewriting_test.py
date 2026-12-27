"""Tests for the second pass of a build, which rewrites long descriptions."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from lean_explore.extract.daily.builder import describing
from lean_explore.extract.daily.builder.rewriting import run_rewriting
from lean_explore.extract.daily.settings import InformalizeOptions
from lean_explore.extract.daily.versions import read_manifest
from lean_explore.extract.informalize.structured import Outcome
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from tests.extract.builders import FakeTextGenerator
from tests.extract.daily.builder.building import build, change_package
from tests.extract.daily.builder.limits_test import query
from tests.extract.daily.conftest import DECLARATIONS
from tests.extract.informalize.structured.helpers import (
    DESCRIPTION,
    REWRITTEN,
    FakeRewriter,
)

pytestmark = pytest.mark.usefixtures("line_parser")


class LongWinded(FakeTextGenerator):
    """Describes at length, and rewrites what it is asked to."""

    def __init__(self):
        """Start with no requests."""
        super().__init__()
        self.rewriter = FakeRewriter()

    async def generate(self, prompt: str) -> str | None:
        """Tell the two passes apart by what they ask."""
        if not self.NAME_PATTERN.search(prompt):
            return await self.rewriter.generate(prompt)
        answer = await super().generate(prompt)
        names = self.requests[-1]
        many = len(names) > 1
        return json.dumps(dict.fromkeys(names, DESCRIPTION)) if many else answer


def rewriting(settings, **changes):
    """Turn the second pass on."""
    options = InformalizeOptions(max_generated=None, rewrite_long=True, **changes)
    return replace(settings, informalize=options)


def stored(settings) -> list[str]:
    """Return the different descriptions of the working database."""
    rows = query(settings, "SELECT DISTINCT informalization FROM declarations")
    return [description for (description,) in rows]


async def test_a_build_rewrites_what_it_described(build_settings):
    """The version has the new texts and their count, and not the records."""
    settings = rewriting(build_settings)
    result = await build(settings, 1, LongWinded())
    assert stored(settings) == [REWRITTEN]
    manifest = read_manifest(result.directory)
    assert manifest.counts["rewritten"] == DECLARATIONS
    with closing(sqlite3.connect(result.directory / "lean_explore.db")) as built:
        tables = {name for (name,) in built.execute("SELECT name FROM sqlite_master")}
    assert "declarations" in tables and "description_rewrites" not in tables


async def test_the_next_build_keeps_the_new_texts(build_settings, package):
    """A rewritten description still belongs to its fingerprint."""
    settings = rewriting(build_settings)
    await build(settings, 1, LongWinded())
    before = query(settings, "SELECT name FROM declarations WHERE name != 'd3'")
    change_package(package)
    model = LongWinded()
    await build(settings, 2, model)
    assert sorted(model.order) == ["d3", "extra"]
    kept = query(
        settings,
        f"SELECT name FROM declarations WHERE informalization = '{REWRITTEN}' "
        "AND name NOT IN ('d3', 'extra')",
    )
    assert sorted(kept) == sorted(before)


async def test_the_second_pass_is_off_by_default(build_settings):
    """Descriptions stay as the first pass wrote them."""
    model = LongWinded()
    await build(build_settings, 1, model)
    assert stored(build_settings) == [DESCRIPTION] and model.rewriter.asked == []


async def test_a_failure_of_the_second_pass_does_not_end_a_build(
    build_settings, monkeypatch
):
    """The descriptions are complete without it; somebody is told."""

    async def fail(*arguments, **options):
        raise OSError("disk full")

    monkeypatch.setattr(describing, "rewrite_long_descriptions", fail)
    result = await build(rewriting(build_settings), 1, LongWinded())
    assert result.status == "built" and result.counts["rewritten"] == 0
    assert stored(build_settings) == [DESCRIPTION]
    assert "disk full" in result.problems["long descriptions"]


async def test_earlier_descriptions_are_rewritten_on_request(build_settings):
    """The next build then makes a version of them."""
    first = await build(build_settings, 1, LongWinded())
    done = await run_rewriting(build_settings, 2, FakeRewriter())
    assert done.outcomes == {Outcome.REWRITTEN: 2}
    assert sorted(stored(build_settings)) == sorted([DESCRIPTION, REWRITTEN])
    second = await build(build_settings, 2, LongWinded())
    assert second.status == "built" and second.version != first.version
    assert second.counts["newly_described"] == 2


async def test_a_request_does_not_run_beside_a_build(build_settings):
    """Both would write to the working database."""
    with pytest.raises(FileNotFoundError):
        await run_rewriting(build_settings, 1, FakeRewriter())
    await build(build_settings, 1, LongWinded())
    with run_lock(build_settings.work_directory, "index build"):
        with pytest.raises(ExtractionBusyError):
            await run_rewriting(build_settings, 1, FakeRewriter())
