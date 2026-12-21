"""Tests that a package nobody curated cannot hold up a nightly build.

The packages are fetched with git and read by the real parser, those of the
second registry file each in a process of its own.
"""

import asyncio
import dataclasses
import json

import pytest
from click.testing import CliRunner

from lean_explore.extract.daily.__main__ import main
from lean_explore.extract.daily.builder.assembly import WorkLayout
from lean_explore.extract.daily.settings import InformalizeOptions
from lean_explore.extract.daily.versions import read_manifest
from tests.extract.builders import FakeTextGenerator
from tests.extract.daily.builder.building import build, rows
from tests.extract.source.fixtures import commit_files, make_repository

TOO_DEEP = "def Broken.a : Nat := " + "(" * 3000 + "1" + ")" * 3000 + "\n"
"""Source that ends the recursion of whatever reads it."""


def definitions(prefix: str, count: int) -> str:
    """Return a Lean file with this many definitions."""
    return "".join(f"def {prefix}.a{i} : Nat := {i}\n\n" for i in range(count))


@pytest.fixture
def found(build_settings, registry_file, tmp_path) -> dict:
    """Repositories of two found packages, one with a cap of three."""
    pytest.importorskip("lean_source_parser")
    entry = json.loads(registry_file.read_text())["packages"][0]
    origins, entries = {}, []
    for name, fields in (("broken", {}), ("large", {"max_declarations": 3})):
        files = {"Main.lean": definitions(name.capitalize(), 3)}
        origins[name] = make_repository(tmp_path / "origins" / name, files)
        entries.append(entry | {"name": name, "repo": origins[name].as_uri()} | fields)
    document = {"version": 1, "packages": entries}
    build_settings.registries[1].write_text(json.dumps(document))
    return origins


def notified(settings, tmp_path) -> list[str]:
    """Run ``build`` from the command line; return what a person was told."""
    log = tmp_path / "told"
    script = 'echo "$LEAN_EXPLORE_INDEX_STATUS $LEAN_EXPLORE_INDEX_SUMMARY" >> "$1"'
    document = {
        "work_directory": str(settings.work_directory),
        "registries": [str(path) for path in settings.registries],
        "allow_file_urls": True,
        "informalize": {"enabled": False, "max_undescribed_fraction": 1},
        "notify_command": ["/bin/sh", "-c", script, "notify", str(log)],
    }
    path = tmp_path / "build.json"
    path.write_text(json.dumps(document))
    result = CliRunner().invoke(main, ["build", str(path)])
    assert result.exit_code == 0, result.output
    return log.read_text().splitlines()


def test_found_package_that_fails_is_left_out_and_reported(
    build_settings, package, found, tmp_path
):
    """The night goes on, its rows stay, and a person hears of it once."""
    settings = dataclasses.replace(
        build_settings, informalize=InformalizeOptions(max_generated=None)
    )
    database = WorkLayout(settings.work_directory).extraction / "lean_explore.db"
    first = asyncio.run(build(settings, 1))
    before = rows(database)
    assert first.problems == {} and len(before) == 11

    commit_files(found["broken"], {"Main.lean": TOO_DEEP}, "Break")
    commit_files(found["large"], {"Main.lean": definitions("Large", 8)}, "Grow")
    commit_files(package, {"More.lean": "def more : Nat := 1\n"}, "Add")
    model = FakeTextGenerator()
    second = asyncio.run(build(settings, 2, model))

    after = rows(database)
    assert second.status == "built" and "more" in after and "more" in model.order
    assert {name: row for name, row in after.items() if "Broken" in name} == {
        name: row for name, row in before.items() if "Broken" in name
    }
    assert sum(name.startswith("Large") for name in after) == 3
    assert sorted(second.problems) == ["left out broken", "limited large"]
    manifest = read_manifest(second.directory)
    assert list(manifest.details["left_out"]) == ["broken"]
    assert list(manifest.details["limited"]) == ["large"]
    commits = {entry["name"]: entry.get("commit") for entry in manifest.packages}
    assert commits["broken"] is None and commits["large"] and commits["demo"]

    # Nothing moves, so nothing is parsed; the packages are as they were.
    third = asyncio.run(build(settings, 3))
    assert third.status == "unchanged" and third.problems == second.problems

    for _ in range(2):
        (told,) = notified(settings, tmp_path)
    assert told.startswith("degraded Package broken was left out and keeps")
    assert "Package large was not taken whole" in told
