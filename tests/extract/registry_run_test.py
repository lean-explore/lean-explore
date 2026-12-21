"""Tests for whole runs of the command over repositories of this machine."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest
from click.testing import CliRunner

from lean_explore.config import Config
from lean_explore.extract.__main__ import main
from lean_explore.extract.packages.registry import (
    BUILT_IN_PACKAGES,
    PACKAGE_REGISTRY,
    REGISTRY_FILES,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.source import checkout, fetch
from tests.extract.source.fixtures import commit_files, make_repository

PRUNE = ("--prune-removed", "--prune-after-days", "0")


class Machine:
    """A directory with repositories, registry files and an extraction."""

    def __init__(self, directory):
        """Keep the directory that everything is in."""
        self.directory = directory

    def repository(self, name: str, text: str) -> str:
        """Make a repository with one Lean file and return its address."""
        origin = self.directory / "origins" / name
        return make_repository(origin, {f"{name}.lean": text}).as_uri()

    def registry(self, file_name: str, **addresses: str) -> None:
        """Write a registry file with packages at the given addresses."""
        entries = [
            {"name": name, "repo": address, "ref": "HEAD", "licence": "MIT"}
            for name, address in addresses.items()
        ]
        document = {"version": 1, "packages": entries}
        (self.directory / file_name).write_text(json.dumps(document))

    def run(self, *arguments: str, files=("curated.json", "found.json")):
        """Run the command with the registry files and return its result."""
        options = [part for name in files for part in ("--registry", name)]
        if files:
            options.append("--registry-allow-file-urls")
        return CliRunner().invoke(main, [*arguments, *options])

    def names(self) -> set[str]:
        """Return the names of the latest extraction's declarations."""
        database = sorted((self.directory / "data").glob("*/lean_explore.db"))[-1]
        with closing(sqlite3.connect(database)) as connection:
            return {
                name for (name,) in connection.execute("select name from declarations")
            }

    def clones(self) -> set[str]:
        """Return the names of the packages that have a clone."""
        return {path.parent.name for path in self.directory.glob("lean/*/source")}


@pytest.fixture
def machine(tmp_path, monkeypatch, registry) -> Machine:
    """A curated package and two found ones, extracted into a database."""
    pytest.importorskip("lean_source_parser")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Config, "DATA_DIRECTORY", tmp_path / "data")
    monkeypatch.delenv("LEAN_EXPLORE_REGISTRY", raising=False)
    machine = Machine(tmp_path)
    many = "".join(f"def c{i} : Nat := {i}\n" for i in range(40))
    machine.curated = machine.repository("curated", many)
    machine.found = machine.repository("found", "def found : Nat := 1\n")
    machine.registry("curated.json", curated=machine.curated)
    two = "def stays : Nat := 1\ndef too : Nat := 1\n"
    machine.stays = machine.repository("stays", two)
    machine.registry("found.json", found=machine.found, stays=machine.stays)
    result = machine.run("--run-doc-gen4", "--parse-docs")
    assert result.exit_code == 0, result.output
    assert "found" in machine.names() and len(machine.names()) == 43
    return machine


def test_package_that_left_its_file_is_pruned_when_asked(machine):
    """Its declarations and its clone go, and only with the option."""
    machine.registry("found.json", stays=machine.stays)

    assert machine.run("--update").exit_code == 0
    assert "found" in machine.names() and "found" in machine.clones()

    assert machine.run("--update", *PRUNE).exit_code == 0
    assert "found" not in machine.names() and len(machine.names()) == 42
    assert machine.clones() == {"curated", "stays"}


@pytest.mark.parametrize("damage", ["missing", "truncated", "malformed", "forgotten"])
def test_registry_file_that_is_wrong_prunes_nothing(machine, damage):
    """Neither rows nor clones go on the evidence of such a file."""
    machine.run("--update")
    path = machine.directory / "found.json"
    files = ("curated.json", "found.json")
    if damage == "missing":
        path.unlink()
    elif damage == "truncated":
        path.write_text(path.read_text()[:30])
    elif damage == "malformed":
        machine.registry("found.json", FOUND=machine.found, stays=machine.stays)
    else:
        files = ("curated.json",)

    result = machine.run("--update", *PRUNE, "--prune-max-fraction", "1", files=files)

    assert result.exit_code == 0, result.output
    assert "found" in machine.names()
    assert machine.clones() == {"curated", "found", "stays"}


def test_clone_without_rows_waits_for_a_registry_file_that_is_right(machine):
    """A malformed entry is no reason to delete the clone of its package."""
    packages = {"found": machine.found, "stays": machine.stays}
    empty = machine.repository("empty", "-- nothing\n")
    machine.registry("found.json", **packages, empty=empty)
    machine.run("--run-doc-gen4", "--update")

    machine.registry("found.json", **packages, EMPTY=empty)
    assert machine.run("--update", *PRUNE).exit_code == 0
    assert "empty" in machine.clones()

    machine.registry("found.json", **packages)
    commit_files(machine.directory / "origins" / "stays", {"New.lean": ""}, "Move")
    assert machine.run("--run-doc-gen4", "--update", *PRUNE).exit_code == 0
    assert "empty" not in machine.clones()


def test_file_that_lost_most_of_its_packages_prunes_nothing(machine):
    """A file cut down to a well-formed rest is taken to be wrong."""
    machine.registry("found.json", found=machine.found)
    result = machine.run("--update", *PRUNE)
    assert result.exit_code == 0, result.output
    assert {"stays", "too"} <= machine.names() and "stays" in machine.clones()


def test_package_absent_for_a_short_time_is_not_pruned(machine):
    """The first update that misses it only starts the clock."""
    machine.registry("found.json", stays=machine.stays)
    machine.run("--update", "--prune-removed")
    machine.run("--update", "--prune-removed")
    assert "found" in machine.names() and "found" in machine.clones()


def test_clones_are_removed_package_by_package(machine):
    """Each waits its days, and none with files that are nowhere else goes."""
    empty, notes = (
        machine.repository(name, "-- nothing\n") for name in ("empty", "notes")
    )
    packages = {"stays": machine.stays, "found": machine.found}
    machine.registry("found.json", **packages, empty=empty, notes=notes)
    assert machine.run("--run-doc-gen4", "--update").exit_code == 0
    (machine.directory / "lean" / "notes" / "source" / "mine.txt").write_text("work")

    machine.registry("found.json", **packages)
    assert machine.run("--update", "--prune-removed").exit_code == 0
    assert machine.clones() == {"curated", "found", "stays", "empty", "notes"}

    # The declarations of another absent package do not hold up a clone.
    machine.registry("found.json", stays=machine.stays)
    assert machine.run("--update", *PRUNE, "--prune-max-fraction", "0").exit_code == 0
    assert "found" in machine.names()
    assert machine.clones() == {"curated", "found", "stays", "notes"}


def test_run_without_registry_files_is_as_in_a_new_process(machine):
    """What an earlier run installed is not in effect any more."""
    machine.registry("found.json", FOUND=machine.found)
    machine.run("--update")
    assert REGISTRY_FILES and UNREAD_REGISTRY_FILES

    machine.run("--no-parse-docs", files=())

    assert PACKAGE_REGISTRY == BUILT_IN_PACKAGES
    assert not REGISTRY_FILES and not UNREAD_REGISTRY_FILES


def test_failed_fetch_fails_a_run_without_registry_files(machine, registry):
    """Nothing is stored, although the package has an earlier checkout."""
    before = machine.names()
    machine.run("--no-parse-docs", files=())
    package = BUILT_IN_PACKAGES["batteries"]
    registry.clear()
    registry["curated"] = _at(package, "curated", machine.directory / "gone")
    registry["found"] = _at(package, "found", machine.directory / "origins" / "found")

    result = machine.run("--run-doc-gen4", "--fresh", "--parse-docs", files=())

    assert result.exit_code == 1 and isinstance(result.exception, RuntimeError)
    assert "curated" in str(result.exception)
    assert before != machine.names() == set()


def _at(package, name, directory):
    """Return a built-in package under another name and address."""
    return replace(package, name=name, git_url=directory.as_uri(), depends_on=[])


def test_fetch_options_reach_git(machine, monkeypatch):
    """The time limit is in the policy of every command, of either kind."""
    asked = []
    run_git = checkout.run_git

    def record(arguments, cwd=None, policy=None, size_limit=None):
        asked.append((policy.isolated, policy.timeout_seconds, size_limit))
        return run_git(arguments, cwd, policy, size_limit)

    monkeypatch.setattr(checkout, "run_git", record)
    monkeypatch.setattr(fetch, "run_git", record)
    workers = []
    executor = fetch.ThreadPoolExecutor
    monkeypatch.setattr(
        fetch, "ThreadPoolExecutor", lambda count: workers.append(count) or executor(1)
    )
    result = machine.run(
        *("--run-doc-gen4", "--update"),
        *("--fetch-timeout", "77", "--fetch-parallel", "3"),
        *("--fetch-max-megabytes", "9"),
    )

    assert result.exit_code == 0, result.output
    assert {isolated for isolated, _, _ in asked} == {True, False}
    assert {seconds for _, seconds, _ in asked} == {77}
    limits = {(isolated, size.max_bytes) for isolated, _, size in asked if size}
    assert limits == {(True, 9 * 1024 * 1024)}
    assert workers == [3]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"depends_on": ["curatedd"]}, "depends_on names curatedd"),
        ({"include": ["src"]}, "No declarations were read"),
        ({"module_root": "source"}, "No declarations were read"),
        ({"module_prefixes": ["Wrong"]}, "No declarations were read"),
    ],
)
def test_entry_that_selects_nothing_is_warned_about(machine, caplog, fields, message):
    """A slip in a registry file does not pass in silence."""
    path = machine.directory / "curated.json"
    document = json.loads(path.read_text())
    document["packages"].append(
        {"name": "d", "repo": machine.found, "ref": "HEAD", "licence": "MIT", **fields}
    )
    path.write_text(json.dumps(document))
    machine.registry("found.json")

    with caplog.at_level("WARNING"):
        machine.run("--run-doc-gen4", "--parse-docs")

    assert message in caplog.text
