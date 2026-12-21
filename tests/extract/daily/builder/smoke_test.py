"""End-to-end test of the build run with the real parser.

A small package in a local git repository, named by a registry file with a
``file://`` address, is built three times: once from nothing, once with no
change, and once after a commit that changes one declaration.
"""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from lean_explore.extract.daily.builder import BuildOptions, run_build
from lean_explore.extract.daily.settings import InformalizeOptions
from lean_explore.extract.daily.versions import read_manifest, verify_files
from tests.extract.builders import FakeTextGenerator
from tests.extract.daily.conftest import at
from tests.extract.source.fixtures import commit_files, git, make_repository

pytest.importorskip("lean_source_parser")

BASIC = """namespace Demo

/-- Doubles a natural number. -/
def double (n : Nat) : Nat := n + n

/-- Doubling zero gives zero. -/
theorem double_zero : double 0 = 0 := rfl

def triple (n : Nat) : Nat := n + n + n

end Demo
"""


@pytest.fixture
def package(tmp_path):
    """A repository with a library module and a ``Main`` module."""
    files = {"Demo/Basic.lean": BASIC, "Main.lean": "def main : IO Unit := pure ()\n"}
    return make_repository(tmp_path / "origins" / "demo", files)


def names(database) -> set[str]:
    """Read the declaration names of a version."""
    with closing(sqlite3.connect(database)) as connection:
        return {name for (name,) in connection.execute("SELECT name FROM declarations")}


async def test_three_builds_of_a_local_package(build_settings, package):
    """Build, find nothing to do, then report exactly the changed declaration."""
    quiet = replace(
        build_settings,
        informalize=InformalizeOptions(enabled=False, max_undescribed_fraction=1.0),
    )

    first = await run_build(quiet, BuildOptions(now=at(1)))

    assert first.status == "built" and first.directory.name == "20261201_030000"
    expected = {"Demo.double", "Demo.double_zero", "Demo.triple", "main"}
    assert names(first.directory / "lean_explore.db") == expected
    manifest = read_manifest(first.directory)
    assert verify_files(first.directory, manifest) == []
    assert manifest.packages[0]["commit"] == git(package, "rev-parse", "HEAD")
    assert manifest.counts["added"] == 4

    second = await run_build(quiet, BuildOptions(now=at(2)))

    assert (second.status, second.version) == ("unchanged", first.version)

    changed = BASIC.replace("n + n + n", "3 * n")
    commit = commit_files(package, {"Demo/Basic.lean": changed}, "Change triple")
    third = await run_build(quiet, BuildOptions(now=at(3)))

    assert third.status == "built"
    assert third.counts == {
        "declarations": 4,
        "described": 0,
        "added": 0,
        "changed": 1,
        "removed": 0,
        "newly_described": 0,
        "undescribed": 4,
        "sent": 0,
        "given_up": 0,
    }
    assert read_manifest(third.directory).packages[0]["commit"] == commit


async def test_only_the_changed_declaration_is_described_again(build_settings, package):
    """After a one-line change the model is asked about that declaration only."""
    await run_build(
        build_settings, BuildOptions(generator=FakeTextGenerator(), now=at(1))
    )
    changed = BASIC.replace("n + n + n", "3 * n")
    commit_files(package, {"Demo/Basic.lean": changed}, "Change triple")
    model = FakeTextGenerator()

    result = await run_build(build_settings, BuildOptions(generator=model, now=at(2)))

    assert model.order == ["Demo.triple"]
    # The fake model words the new description as it worded the old one.
    assert result.counts["changed"] == 1
    assert result.counts["newly_described"] == 0
