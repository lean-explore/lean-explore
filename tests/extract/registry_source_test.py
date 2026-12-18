"""Tests for extracting registry-file packages from real checkouts.

Two packages that index every Lean file of their repository are fetched from
local repositories and read by the build-free parser, then updated in place.
"""

import json
import logging

import pytest

from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.registry_file import install_registry_files
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.source.fetch import (
    FETCH_SETTINGS,
    fetch_package_sources,
    fetch_sources,
)
from lean_explore.extract.update import update_declarations
from tests.extract.builders import create_database, load_by_name
from tests.extract.source.fixtures import commit_files, git, make_repository

FIRST_MAIN = """/-- Doubles a number. -/
def double (n : Nat) : Nat := n + n

def First.one : Nat := 1
"""

SECOND_MAIN = """/-- Doubles a number, again. -/
def double (n : Nat) : Nat := 2 * n

def Second.two : Nat := 2

def Second.three : Nat := 3
"""


@pytest.fixture
def lean_root(tmp_path, registry, previous_runs):
    """Two fetched packages that both have a module ``Main`` and a ``double``."""
    pytest.importorskip("lean_source_parser")
    entries = []
    for name, text in (("first", FIRST_MAIN), ("second", SECOND_MAIN)):
        origin = make_repository(
            tmp_path / "origins" / name,
            {"Main.lean": text, "lakefile.lean": "def lakefileOnly := 0\n"},
        )
        entries.append(
            {"name": name, "repo": origin.as_uri(), "ref": "HEAD", "licence": "MIT"}
        )
    path = tmp_path / "packages.json"
    path.write_text(json.dumps({"version": 1, "packages": entries}))
    install_registry_files([path], allow_file_urls=True)
    return tmp_path / "lean"


def _fetch(lean_root):
    for name in get_extraction_order():
        fetch_package_sources(PACKAGE_REGISTRY[name], lean_root)


async def test_two_packages_with_one_module_and_one_name(lean_root, tmp_path, caplog):
    """Each row belongs to the repository it was read from, through an update."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", [])
    _fetch(lean_root)

    with caplog.at_level(logging.WARNING, logger="lean_explore.extract"):
        summary = await update_declarations(engine, lean_root)

    rows = await load_by_name(engine)
    assert summary.added == 4
    assert set(rows) == {"double", "First.one", "Second.two", "Second.three"}
    assert {row.module for row in rows.values()} == {"Main"}
    assert "/origins/first/blob/" in rows["double"].source_link
    assert "/origins/second/blob/" in rows["Second.two"].source_link
    assert "[second] 1 declarations skipped" in caplog.text
    assert "(for example double)" in caplog.text

    # The second package drops a declaration; the first is untouched.
    commit_files(
        tmp_path / "origins" / "second",
        {"Main.lean": SECOND_MAIN.replace("def Second.three : Nat := 3\n", "")},
        "Drop three",
    )
    _fetch(lean_root)
    identifiers = {name: row.id for name, row in rows.items()}

    summary = await update_declarations(engine, lean_root)

    rows = await load_by_name(engine)
    assert (summary.added, summary.removed) == (0, 1)
    assert set(rows) == {"double", "First.one", "Second.two"}
    assert all(row.id == identifiers[name] for name, row in rows.items())
    assert "/origins/first/blob/" in rows["double"].source_link

    # The first package drops the shared name; the second's takes the row.
    commit_files(
        tmp_path / "origins" / "first",
        {"Main.lean": "def First.one : Nat := 1\n"},
        "Drop double",
    )
    _fetch(lean_root)

    summary = await update_declarations(engine, lean_root)

    rows = await load_by_name(engine)
    assert summary.removed == 0
    assert rows["double"].id == identifiers["double"]
    assert "/origins/second/blob/" in rows["double"].source_link
    assert rows["double"].docstring == "Doubles a number, again. "
    await engine.dispose()


@pytest.fixture
def found_root(tmp_path, registry, previous_runs, monkeypatch):
    """A curated package and two that a discovery tool found, all fetched."""
    pytest.importorskip("lean_source_parser")
    monkeypatch.setattr(FETCH_SETTINGS, "allow_file_urls", True)
    files = []
    sources = {
        "kept": "def Kept.a : Nat := 1\n",
        "one": "def main : Nat := 1\ndef One.a : Nat := 1\n",
        "two": "def main : Nat := 2\n",
    }
    for index, names in enumerate((["kept"], ["one", "two"])):
        entries = []
        for name in names:
            origin = make_repository(
                tmp_path / "origins" / name, {"Main.lean": sources[name]}
            )
            entries.append(
                {"name": name, "repo": origin.as_uri(), "ref": "HEAD", "licence": "MIT"}
            )
        files.append(tmp_path / f"registry{index}.json")
        files[-1].write_text(json.dumps({"version": 1, "packages": entries}))
    install_registry_files(files, allow_file_urls=True, allowed_hosts=None)
    return tmp_path / "lean"


def _fetch_all(lean_root):
    return fetch_sources(
        [PACKAGE_REGISTRY[n] for n in get_extraction_order()], lean_root
    )


async def test_found_packages_fail_and_empty_out_on_their_own(found_root, tmp_path):
    """One repository that vanishes or empties does not hold up the others."""
    engine = await create_database(tmp_path / "run" / "lean_explore.db", [])
    _fetch_all(found_root)
    await update_declarations(engine, found_root)
    rows = await load_by_name(engine)
    assert set(rows) == {"Kept.a", "main", "One.a"}
    assert "/origins/one/blob/" in rows["main"].source_link

    origins = tmp_path / "origins"
    commit_files(origins / "kept", {"Main.lean": "def Kept.b : Nat := 2\n"}, "Rename")
    git(origins / "one", "rm", "-q", "Main.lean")
    commit_files(origins / "one", {"README.md": "moved\n"}, "Drop Lean")
    (origins / "two").rename(origins / "two-deleted")

    report = _fetch_all(found_root)
    summary = await update_declarations(engine, found_root)

    assert set(report.failed) == {"two"}
    assert [name for name, _ in summary.refused] == ["one"]
    assert set(await load_by_name(engine)) == {"Kept.b", "main", "One.a"}
    assert (await update_declarations(engine, found_root)).skipped
    await engine.dispose()
