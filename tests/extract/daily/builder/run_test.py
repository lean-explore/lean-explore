"""Tests for the build run: versions, change counts, the limit and transfer.

Each test builds versions of a small Lean package from a local git
repository with a fake model. The package is read by a stand-in for the
parser; everything else, from the fetch to the manifest, is what runs on a
build server.
"""

import json
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import replace

import pytest

from lean_explore.extract.daily.builder import (
    BuildOptions,
    InformalizationBudgetError,
    run_build,
)
from lean_explore.extract.daily.builder.assembly import WorkLayout
from lean_explore.extract.daily.builder.state import load_state
from lean_explore.extract.daily.settings import (
    InformalizeOptions,
    TransferOptions,
)
from lean_explore.extract.daily.versions import read_manifest, verify_files
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from tests.extract.builders import FakeTextGenerator, describe
from tests.extract.daily.builder.building import build, change_package, rows
from tests.extract.daily.conftest import DECLARATIONS, at, lean_file, requires_rsync
from tests.extract.source.fixtures import commit_files, git, make_repository

pytestmark = pytest.mark.usefixtures("line_parser")

FIRST, SECOND = "20261201_030000", "20261202_030000"


async def test_first_build_makes_a_version_with_a_manifest(build_settings, package):
    """The version is named after the time and records what it was made from."""
    result = await build(build_settings, 1)

    assert (result.status, result.version) == ("built", FIRST)
    assert result.directory == build_settings.work_directory / "builds" / FIRST
    manifest = read_manifest(result.directory)
    assert manifest.previous_version is None and manifest.stage == "built"
    assert manifest.packages == [
        {
            "name": "demo",
            "repo": package.as_uri(),
            "commit": git(package, "rev-parse", "HEAD"),
            "ref": "HEAD",
            "licence": "MIT",
        }
    ]
    assert manifest.counts == {
        "declarations": DECLARATIONS,
        "described": DECLARATIONS,
        "added": DECLARATIONS,
        "changed": 0,
        "removed": 0,
        "newly_described": DECLARATIONS,
        "undescribed": 0,
        "sent": DECLARATIONS,
        "given_up": 0,
        "rewritten": 0,
    }
    assert set(manifest.files) == {"lean_explore.db", "index_size.json"}
    assert verify_files(result.directory, manifest) == []
    stored = rows(result.directory / "lean_explore.db")
    assert stored["d2"][1] == describe("d2")
    state = load_state(build_settings.work_directory / "state.json")
    assert state.version == FIRST and state.sent_version is None
    assert state.sources["demo"].startswith(git(package, "rev-parse", "HEAD"))


async def test_version_says_how_much_it_holds(build_settings):
    """The lines and kinds are counted into a file that the manifest lists."""
    result = await build(build_settings, 1)

    assert json.loads((result.directory / "index_size.json").read_text()) == {
        "lines": 2 * DECLARATIONS - 1,  # A blank line between each two.
        "kinds": {
            "theorems": 0,
            "definitions": DECLARATIONS,
            "instances": 0,
            "other": 0,
        },
    }


async def test_nothing_changed_means_no_version(build_settings):
    """A run at the same commits with no new description makes nothing."""
    await build(build_settings, 1)
    model = FakeTextGenerator()

    result = await build(build_settings, 2, model)

    assert (result.status, result.version) == ("unchanged", FIRST)
    assert model.requests == []
    builds = build_settings.work_directory / "builds"
    assert [path.name for path in builds.iterdir()] == [FIRST]


async def test_second_build_counts_and_describes_only_what_changed(
    build_settings, package
):
    """Unchanged declarations keep their id and description."""
    first = await build(build_settings, 1)
    change_package(package)
    model = FakeTextGenerator()

    second = await build(build_settings, 2, model)

    assert sorted(model.order) == ["d3", "extra"]
    assert second.counts == {
        "declarations": DECLARATIONS + 1,
        "described": DECLARATIONS + 1,
        "added": 1,
        "changed": 1,
        "removed": 0,
        "newly_described": 1,
        "undescribed": 0,
        "sent": 2,
        "given_up": 0,
        "rewritten": 0,
    }
    before = rows(first.directory / "lean_explore.db")
    after = rows(second.directory / "lean_explore.db")
    assert {name: after[name][0] for name in before} == {
        name: row[0] for name, row in before.items()
    }
    assert after["extra"][0] == max(row[0] for row in before.values()) + 1
    assert read_manifest(second.directory).previous_version == FIRST


async def test_removed_declarations_are_counted(build_settings, package):
    """A declaration that is gone from the sources is gone from the version."""
    await build(build_settings, 1)
    commit_files(package, {"Demo.lean": lean_file({0: 0, 1: 1})}, "Drop three")

    result = await build(build_settings, 2)

    assert result.counts["removed"] == DECLARATIONS - 2
    assert set(rows(result.directory / "lean_explore.db")) == {"d0", "d1"}


async def test_limit_stops_the_run_before_any_request(build_settings):
    """A run above its limit sends nothing and makes no version."""
    capped = replace(build_settings, informalize=InformalizeOptions(max_generated=2))
    model = FakeTextGenerator()

    with pytest.raises(InformalizationBudgetError, match="5 declarations") as raised:
        await build(capped, 1, model)

    assert (raised.value.needed, raised.value.allowed) == (DECLARATIONS, 2)
    assert model.requests == []
    assert load_state(build_settings.work_directory / "state.json").version is None
    assert not (build_settings.work_directory / "builds").exists()

    # With the limit raised, the next run describes them and makes the version.
    result = await build(build_settings, 2, model)

    assert (result.status, result.version) == ("built", SECOND)
    assert len(model.order) == DECLARATIONS
    assert result.counts["described"] == DECLARATIONS


async def test_limit_allows_a_run_within_it(build_settings):
    """A run that needs exactly as many descriptions as allowed goes ahead."""
    exact = InformalizeOptions(max_generated=DECLARATIONS)

    result = await build(replace(build_settings, informalize=exact), 1)

    assert result.counts["described"] == DECLARATIONS


async def test_build_without_informalization(build_settings):
    """With informalization off, declarations stay without a description."""
    model = FakeTextGenerator()
    quiet = replace(build_settings, informalize=InformalizeOptions(enabled=False))

    held = await build(quiet, 1, model)
    result = await build(quiet, 2, model, allow_undescribed=True)

    assert held.status == "held" and "turned off" in held.note
    assert result.status == "built" and model.requests == []
    assert result.counts["described"] == 0 == result.counts["newly_described"]


async def test_force_makes_a_version_of_the_same_sources(build_settings):
    """A forced run makes a version although nothing changed."""
    await build(build_settings, 1)

    result = await build(build_settings, 2, force=True)

    assert (result.status, result.version) == ("built", SECOND)
    assert result.counts["added"] == 0


async def test_a_version_carries_no_embeddings(build_settings):
    """Embeddings in the working database are not copied into a version."""
    await build(build_settings, 1)
    layout = WorkLayout(build_settings.work_directory)
    with closing(sqlite3.connect(layout.extraction / "lean_explore.db")) as working:
        working.execute("UPDATE declarations SET informalization_embedding = x'00'")
        working.commit()

    result = await build(build_settings, 2, force=True)

    stored = rows(result.directory / "lean_explore.db")
    assert all(row[2] is None for row in stored.values())
    assert stored["d1"][1] == describe("d1")


async def test_oldest_builds_are_deleted(build_settings, package):
    """Only the newest builds are kept, and no unfinished one."""
    settings = replace(build_settings, keep_builds=2)
    builds = settings.work_directory / "builds"
    (builds / ".20261130_030000.partial").mkdir(parents=True)
    for day in (1, 2, 3):
        await build(settings, day, force=True)

    assert sorted(path.name for path in builds.iterdir()) == [
        SECOND,
        "20261203_030000",
    ]


async def test_second_run_at_once_is_refused(build_settings):
    """A run that finds another in the work directory does nothing."""
    model = FakeTextGenerator()
    with run_lock(build_settings.work_directory, "index build"):
        with pytest.raises(ExtractionBusyError, match="index build"):
            await build(build_settings, 1, model)
    assert model.requests == []


async def test_openrouter_key_is_needed_before_anything_is_fetched(
    build_settings, monkeypatch
):
    """A run that could not describe anything fails at once."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        await run_build(build_settings, BuildOptions(now=at(1)))

    assert not (build_settings.work_directory / "lean").exists()


@requires_rsync
async def test_failed_transfer_is_retried_by_the_next_run(
    build_settings, registry_file, tmp_path
):
    """A version that did not reach the serving side is sent by the next run."""
    incoming = tmp_path / "incoming"
    # No directory can be made below a file, whatever rsync is installed.
    broken = TransferOptions(enabled=True, destination=f"{registry_file}/x/")
    with pytest.raises(subprocess.CalledProcessError):
        await build(replace(build_settings, transfer=broken), 1)
    state = load_state(build_settings.work_directory / "state.json")
    assert state.version == FIRST and state.sent_version is None

    incoming.mkdir()
    working = TransferOptions(enabled=True, destination=f"{incoming}/")
    model = FakeTextGenerator()
    result = await build(replace(build_settings, transfer=working), 2, model)

    assert result.status == "unchanged" and model.requests == []
    assert (incoming / FIRST / "lean_explore.db").is_file()
    received = json.loads((incoming / FIRST / "manifest.json").read_text())
    assert received["version"] == FIRST
    sent = load_state(build_settings.work_directory / "state.json").sent_version
    assert sent == FIRST


async def test_package_that_cannot_be_fetched_is_named_in_the_manifest(
    build_settings, package, registry_file, tmp_path
):
    """One repository that is gone does not stop the build."""
    other = make_repository(
        tmp_path / "origins" / "other", {"Other.lean": "def o : Nat := 1\n"}
    )
    document = json.loads(registry_file.read_text())
    document["packages"].append({**document["packages"][0], "name": "other"})
    document["packages"][1]["repo"] = other.as_uri()
    registry_file.write_text(json.dumps(document))
    await build(build_settings, 1)
    other.rename(tmp_path / "gone")
    change_package(package)

    result = await build(build_settings, 2)

    details = read_manifest(result.directory).details
    assert list(details["not_fetched"]) == ["other"] and details["left_out"] == {}
    assert list(result.problems) == ["fetch other"]
    unchanged = await build(build_settings, 3)
    assert unchanged.status == "unchanged"
    assert "other could not be fetched" in unchanged.problems["fetch other"]
    assert result.counts["declarations"] == DECLARATIONS + 2
    assert result.counts["removed"] == 0

    package.rename(tmp_path / "gone-too")
    with pytest.raises(RuntimeError, match="No package could be fetched"):
        await build(build_settings, 4)


async def test_curated_package_without_any_checkout_stops_the_build(
    build_settings, registry_file
):
    """What was read from the others would pass for the whole index."""
    await build(build_settings, 1)
    document = json.loads(registry_file.read_text())
    gone = {**document["packages"][0], "name": "gone", "repo": "file:///nowhere/gone"}
    document["packages"].append(gone)
    registry_file.write_text(json.dumps(document))

    with pytest.raises(RuntimeError, match="Could not fetch gone"):
        await build(build_settings, 2)

    layout = WorkLayout(build_settings.work_directory)
    assert load_state(layout.state_file).version == FIRST
    assert len(rows(layout.extraction / "lean_explore.db")) == DECLARATIONS


async def test_package_that_left_the_registry_is_pruned_after_the_days_set(
    build_settings, tmp_path
):
    """The setting reaches the update, and the clone goes with the rows."""
    origin = make_repository(
        tmp_path / "origins" / "other", {"Other.lean": "def o : Nat := 1\n"}
    )
    curated, found = build_settings.registries
    document = json.loads(curated.read_text())
    document["packages"][0] |= {"name": "other", "repo": origin.as_uri()}
    found.write_text(json.dumps(document))
    waiting = replace(build_settings, prune_removed=True, prune_max_fraction=1.0)
    assert (await build(waiting, 1)).counts["declarations"] == DECLARATIONS + 1
    found.write_text(json.dumps({"version": 1, "packages": []}))

    assert (await build(waiting, 2)).counts["removed"] == 0
    result = await build(replace(waiting, prune_after_days=0.0), 3)

    assert result.status == "built" and result.counts["removed"] == 1
    assert not (waiting.work_directory / "lean" / "other").exists()


async def test_version_is_named_after_the_start_of_its_run(build_settings):
    """The name does not depend on how long the build took."""
    result = await build(build_settings, 1)
    assert result.version == FIRST
    assert read_manifest(result.directory).created_at > "2026-12-01T03:00:00"


async def test_attempt_records_are_not_part_of_a_version(build_settings):
    """The build server's bookkeeping stays in the working database."""
    result = await build(build_settings, 1, allow_undescribed=True)
    with closing(sqlite3.connect(result.directory / "lean_explore.db")) as connection:
        tables = {
            name for (name,) in connection.execute("SELECT name FROM sqlite_master")
        }
    assert "declarations" in tables
    assert not tables & {"description_attempts", "description_requests"}
