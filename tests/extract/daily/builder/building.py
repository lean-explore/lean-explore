"""Helpers for the build tests: run a build, and look at its databases."""

import sqlite3
from contextlib import closing

from lean_explore.extract.daily.builder import BuildOptions, run_build
from lean_explore.extract.daily.builder.assembly import WorkLayout
from tests.extract.builders import FakeTextGenerator
from tests.extract.daily.conftest import DECLARATIONS, at, lean_file
from tests.extract.source.fixtures import commit_files


def rows(database) -> dict[str, tuple]:
    """Read each declaration's id, description and embedding."""
    with closing(sqlite3.connect(database)) as connection:
        found = connection.execute(
            "SELECT name, id, informalization, informalization_embedding "
            "FROM declarations"
        )
        return {name: tuple(rest) for name, *rest in found}


def described(settings) -> dict[str, bool]:
    """Say which declarations of the working database have a description."""
    layout = WorkLayout(settings.work_directory)
    stored = rows(layout.extraction / "lean_explore.db")
    return {name: row[1] is not None for name, row in stored.items()}


async def build(settings, day: int, model=None, **options):
    """Run one build on a day of December 2026 with a fake model."""
    generator = model or FakeTextGenerator()
    return await run_build(
        settings, BuildOptions(generator=generator, now=at(day), **options)
    )


def change_package(package) -> str:
    """Change one definition and add one; return the new commit."""
    values = {i: i for i in range(DECLARATIONS)} | {3: 30}
    text = lean_file(values, "\ndef extra : Nat := 7\n")
    return commit_files(package, {"Demo.lean": text}, "Change d3, add extra")


def define(package, values: dict[int, int]) -> str:
    """Make the package define exactly these values; return the new commit."""
    return commit_files(package, {"Demo.lean": lean_file(values)}, "Define")
