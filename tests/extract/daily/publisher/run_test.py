"""Tests for the publish run: verify, embed what is new, switch, roll back.

Versions are received as a build would send them, a database and its
manifest in a directory of the version's name, and published with the
embedding and index step replaced; ``real_indices_test.py`` runs the real
one.
"""

import json
import os
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from lean_explore.extract.daily.publisher import PublishError, read_journal
from lean_explore.extract.daily.publisher import run as publish_module
from lean_explore.extract.daily.publisher.journal import failure_marker
from lean_explore.extract.daily.publisher.staging import stage_received
from lean_explore.extract.daily.versions import (
    FileRecord,
    current_version,
    list_versions,
    previous_version,
    read_manifest,
    write_manifest,
)
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from tests.extract.daily.publisher.publishing import (
    FIRST,
    SECOND,
    THIRD,
    first_version,
    publish,
    receive,
    two_versions,
)


async def test_nothing_received_means_nothing_to_do(settings, indexed):
    """A run with an empty incoming directory does nothing."""
    result = await publish(settings)
    assert result.status == "nothing" and indexed == []


async def test_first_version_is_made_live_without_restarting_the_backend(
    settings, indexed, backend
):
    """There is nothing to go back to, so the backend is left to a person."""
    receive(settings.incoming, FIRST, ["A", "B"])

    result = await publish(settings)

    root = settings.index_root
    assert "the switch command was not run" in result.notes[0]
    assert (result.status, result.version) == ("published", FIRST)
    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert backend.switches == [] and backend.requests == 0
    manifest = read_manifest(root / "current")
    assert manifest.stage == "published" and manifest.counts["names"] == 2
    assert set(manifest.files) == {"lean_explore.db", "indexed"}
    assert manifest.details["embedding"].model == "model-a"
    assert not (root / "staging").exists() and read_journal(root) is None
    again = await publish(settings)
    assert again.status == "nothing" and backend.switches == []


async def test_first_version_that_fails_a_forced_switch_stays_live(
    settings, indexed, backend
):
    """There is nothing to go back to, and the backend may be reading it."""
    receive(settings.incoming, FIRST, ["A", "B"])
    backend.broken.add(FIRST)

    with pytest.raises(PublishError, match="no earlier version") as raised:
        await publish(settings, switch_first=True)

    root = settings.index_root
    assert raised.value.condition == "following" and backend.switches == [FIRST]
    assert current_version(root) == FIRST and backend.missing() == []
    assert not failure_marker(root, FIRST).exists() and read_journal(root) is None
    assert (await publish(settings)).status == "nothing"


async def test_second_version_reuses_the_live_one_and_restarts_the_backend(
    settings, indexed, backend
):
    """The live database is the embedding cache, and old copies are deleted."""
    root = await two_versions(settings)

    result = await publish(settings)

    assert indexed == [None, root / "versions" / FIRST / "lean_explore.db"]
    assert (result.before, result.version, result.notes) == (FIRST, SECOND, [])
    assert (current_version(root), previous_version(root)) == (SECOND, FIRST)
    assert backend.switches == [SECOND] and backend.served == SECOND
    assert [path.name for path in settings.incoming.iterdir()] == [SECOND]


@pytest.mark.parametrize(
    "change",
    [
        {"embedding_model": "model-b"},
        {"embedding_max_seq_length": 256},
        {"reuse_embeddings": False},
    ],
)
async def test_embeddings_of_another_model_are_not_reused(settings, indexed, change):
    """A version embedded differently is embedded in full, never mixed."""
    root = await two_versions(settings)

    await publish(replace(settings, **change))

    assert indexed == [None, None]
    recorded = read_manifest(root / "current").details["embedding"]
    assert recorded.model == change.get("embedding_model", "model-a")


async def test_live_version_without_a_recorded_model_is_not_reused(settings, indexed):
    """What the live vectors were made with must be known to reuse them."""
    root = await two_versions(settings)
    manifest = read_manifest(root / "current")
    del manifest.details["embedding"]
    write_manifest(root / "versions" / FIRST, manifest)

    await publish(settings)

    assert indexed == [None, None]


async def test_version_the_backend_fails_on_is_withdrawn_and_marked(
    settings, indexed, backend
):
    """The earlier version is served again, and nothing retries by itself."""
    root = await two_versions(settings)
    backend.broken.add(SECOND)

    with pytest.raises(PublishError, match="which the backend serves") as raised:
        await publish(settings)

    assert raised.value.final and f"Rolled back to {FIRST}" in str(raised.value)
    assert "reports that no version is served" in str(raised.value)
    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert list_versions(root) == [FIRST] and backend.switches == [SECOND, FIRST]
    assert failure_marker(root, SECOND).exists() and read_journal(root) is None
    assert not (root / "staging").exists()
    assert (await publish(settings)).status == "nothing"
    backend.broken.clear()
    retried = await publish(settings, retry=True)
    assert retried.status == "published" and backend.served == SECOND


async def test_version_the_backend_may_still_read_is_kept_until_it_is_not(
    settings, indexed, backend, tmp_path
):
    """Nothing is deleted, nor called done, before the backend is back."""
    root = await two_versions(settings)
    only_new = 'test "$LEAN_EXPLORE_INDEX_VERSION" = ' + SECOND
    stuck = [*settings.switch_command]
    stuck[2] = f"{only_new} || exit 3\n{stuck[2]}"
    backend.broken.add(SECOND)

    for _ in range(2):
        with pytest.raises(PublishError, match="needs attention") as raised:
            await publish(replace(settings, switch_command=stuck))
        assert raised.value.condition == "following" and not raised.value.final
        assert backend.served == SECOND and backend.missing() == []
        assert current_version(root) == FIRST and read_journal(root) is not None

    with pytest.raises(PublishError, match="which the backend serves") as raised:
        await publish(settings)

    assert raised.value.final and backend.served == FIRST
    assert list_versions(root) == [FIRST] and read_journal(root) is None
    assert failure_marker(root, SECOND).exists()


async def test_without_a_health_url_a_failed_version_is_kept(
    settings, indexed, backend
):
    """Nobody can say what the backend reads, so nothing is deleted."""
    settings = replace(settings, health_url=None, keep_versions=1)
    root = await two_versions(settings)
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    flaky = ["/bin/sh", "-c", f'test "$LEAN_EXPLORE_INDEX_VERSION" = {FIRST}']

    with pytest.raises(PublishError, match="stays in versions") as raised:
        await publish(replace(settings, switch_command=flaky))

    assert raised.value.final and list_versions(root) == [FIRST, SECOND]
    with pytest.raises(PublishError, match="delete it by hand"):
        await publish(settings, retry=True)
    receive(settings.incoming, THIRD, ["A", "B"])
    result = await publish(settings)
    assert list_versions(root) == [FIRST, SECOND, THIRD]
    assert "unverified" in result.notes[0] and "by hand" in result.notes[1]
    with pytest.raises(PublishError, match="needs attention"):
        receive(settings.incoming, "20261204_030000", ["A", "B"])
        await publish(replace(settings, switch_command=failing))


async def test_failed_version_that_was_kept_is_deleted_once_it_is_not_read(
    settings, indexed, backend
):
    """The next publication that the backend confirms cleans up."""
    root = await two_versions(settings)
    flaky = ["/bin/sh", "-c", f'test "$LEAN_EXPLORE_INDEX_VERSION" = {FIRST}']
    with pytest.raises(PublishError, match="stays in versions"):
        await publish(replace(settings, switch_command=flaky, health_url=None))
    receive(settings.incoming, THIRD, ["A", "B"])

    await publish(settings)

    assert list_versions(root) == [FIRST, THIRD] and backend.served == THIRD


async def test_failing_switch_command_rolls_back(settings, indexed, backend):
    """A switch command that fails once leaves the earlier version served."""
    root = await two_versions(settings)
    failing = [*settings.switch_command]
    failing[2] += f'test "$LEAN_EXPLORE_INDEX_VERSION" = {FIRST}'

    with pytest.raises(PublishError, match="failed with status 1") as raised:
        await publish(replace(settings, switch_command=failing))

    assert raised.value.final and backend.served == FIRST
    assert current_version(root) == FIRST and list_versions(root) == [FIRST]


async def test_nothing_is_switched_while_the_backend_is_unhealthy(
    settings, indexed, backend
):
    """A stopped backend costs no switch, no embedding and no attempt."""
    root = await two_versions(settings)
    backend.down = True

    for _ in range(5):
        with pytest.raises(PublishError, match="Not publishing") as raised:
            await publish(settings)
        assert raised.value.condition == "backend" and not raised.value.final

    assert not failure_marker(root, SECOND).exists()
    assert backend.switches == [] and len(indexed) == 1
    assert current_version(root) == FIRST and list_versions(root) == [FIRST]
    backend.down = False
    assert (await publish(settings)).status == "published"


async def test_backend_that_stops_while_a_version_is_embedded_costs_no_attempt(
    settings, indexed, backend, monkeypatch
):
    """The version is not to blame, so it is tried again and not marked."""
    root = await two_versions(settings)

    def check_indices(staging, require_view=False):
        backend.down = True
        return {"names": 2}

    with monkeypatch.context() as patch:
        patch.setattr(publish_module, "check_indices", check_indices)
        with pytest.raises(PublishError) as raised:
            await publish(settings)

    assert raised.value.condition == "backend" and backend.switches == []
    assert read_journal(root) is None and list_versions(root) == [FIRST]
    backend.down = False
    assert (await publish(settings)).status == "published"


async def test_damaged_transfer_is_tried_again_and_then_marked(settings, indexed):
    """A received database that does not match its manifest is not published."""
    receive(settings.incoming, FIRST, ["A", "B"])
    database = settings.incoming / FIRST / "lean_explore.db"
    data = bytearray(database.read_bytes())
    data[-1] ^= 0xFF
    database.write_bytes(bytes(data))
    root = settings.index_root

    for final in (False, False, True):
        with pytest.raises(PublishError, match="does not match its checksum") as raised:
            await publish(settings)
        assert raised.value.final is final

    assert indexed == [] and list_versions(root) == []
    assert current_version(root) is None and not (root / "staging").exists()
    assert failure_marker(root, FIRST).exists()


async def test_malformed_manifest_is_reported_once(settings, indexed):
    """A manifest that cannot be read does not fail every run of the timer."""
    receive(settings.incoming, FIRST, ["A"])
    path = settings.incoming / FIRST / "manifest.json"
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "version": "../../outside"}))

    with pytest.raises(PublishError, match="version") as raised:
        await publish(settings)

    assert raised.value.final
    for _ in range(3):
        assert (await publish(settings)).status == "nothing"
    assert not (settings.index_root / "staging").exists()
    path.write_text("{")
    with pytest.raises(PublishError, match="cannot be used"):
        await publish(settings)


async def test_manifest_for_another_directory_is_refused(settings, indexed):
    """A version is published under the name of the directory it came in."""
    receive(settings.incoming, FIRST, ["A"])
    (settings.incoming / FIRST).rename(settings.incoming / SECOND)

    with pytest.raises(PublishError, match=f"names version {FIRST}"):
        await publish(settings)


@pytest.mark.parametrize(("names", "described"), [(3, 3), (10, 3)])
async def test_version_that_lost_much_is_refused_unless_forced(
    settings, indexed, backend, names, described
):
    """Losing a large part of the declarations, or of the descriptions, is told."""
    every = [f"D{index}" for index in range(10)]
    root = await first_version(settings, every)
    receive(settings.incoming, SECOND, every[:names], described)

    with pytest.raises(PublishError, match="a drop of more than 10%") as raised:
        await publish(settings)
    assert raised.value.final and "publish --force accepts it" in str(raised.value)
    assert current_version(root) == FIRST and backend.switches == []
    assert (await publish(settings)).status == "nothing"

    result = await publish(settings, force=True)
    assert result.status == "published" and backend.served == SECOND


async def test_database_that_is_not_the_one_described_is_refused(settings, indexed):
    """The manifest's count and its file list must fit the database."""
    receive(settings.incoming, FIRST, ["A", "B"])
    directory = settings.incoming / FIRST
    manifest = read_manifest(directory)
    manifest.counts["declarations"] = 1000
    write_manifest(directory, manifest)

    with pytest.raises(PublishError, match="holds 2 declarations; its manifest says"):
        await publish(settings)

    manifest.counts["declarations"] = 2
    write_manifest(directory, manifest)
    document = json.loads((directory / "manifest.json").read_text())
    document["files"] = {}
    (directory / "manifest.json").write_text(json.dumps(document))
    with pytest.raises(PublishError, match="does not list lean_explore.db"):
        await publish(settings)


async def test_files_the_build_does_not_make_are_carried_forward(
    settings, indexed, backend
):
    """A tree ranker model of the live version is part of the next one."""
    settings = replace(settings, carry_forward=["tree_ranker.txt", "meta/ranker.json"])
    receive(settings.incoming, FIRST, ["A", "B"])
    (settings.incoming / FIRST / "tree_ranker.txt").write_text("model")
    (settings.incoming / FIRST / "meta").mkdir()
    (settings.incoming / FIRST / "meta" / "ranker.json").write_text("{}")
    write_manifest(settings.incoming / FIRST, read_manifest(settings.incoming / FIRST))
    await publish(settings)
    backend.load(FIRST)
    receive(settings.incoming, SECOND, ["A", "B", "C"])

    await publish(settings)

    live = settings.index_root / "current"
    assert (live / "tree_ranker.txt").read_text() == "model"
    assert {"tree_ranker.txt", "meta/ranker.json"} <= set(read_manifest(live).files)


async def test_missing_file_to_carry_forward_stops_the_publication(settings, indexed):
    """A version the backend could not rank with is not made live."""
    root = await two_versions(settings)

    with pytest.raises(PublishError, match="the live version does not have"):
        await publish(replace(settings, carry_forward=["tree_ranker.txt"]))

    assert current_version(root) == FIRST


async def test_failure_to_delete_old_versions_does_not_mark_the_live_one(
    settings, indexed, monkeypatch
):
    """The version is live and healthy; what is left is deleted later."""
    root = await two_versions(settings)

    def prune(root, keep):
        raise OSError("disk says no")

    monkeypatch.setattr(publish_module, "prune", prune)

    result = await publish(settings)

    assert result.status == "published" and current_version(root) == SECOND
    assert not failure_marker(root, SECOND).exists()


async def test_incoming_directory_that_is_an_index_root_is_refused(settings, indexed):
    """Settings that name the wrong directory do not publish from it."""
    root = await two_versions(settings)
    wrong = replace(settings, incoming_directory=root)

    with pytest.raises(PublishError, match="cannot be the incoming directory"):
        await publish(wrong)


def test_only_listed_files_that_are_not_links_are_staged(settings, tmp_path):
    """A file the manifest does not list, or a link, is not part of the version."""
    receive(settings.incoming, FIRST, ["A"])
    received = settings.incoming / FIRST
    (received / "extra.sh").write_text("echo")
    secret = tmp_path / "secret"
    secret.write_text("key")
    manifest = read_manifest(received)
    manifest.files["linked"] = FileRecord(3, "")
    os.symlink(secret, received / "linked")

    staging = stage_received(received, settings.index_root, manifest)

    assert [path.name for path in staging.iterdir()] == ["lean_explore.db"]


async def test_second_run_at_once_is_refused(settings, indexed):
    """A run that finds another on the index root does nothing."""
    receive(settings.incoming, FIRST, ["A"])
    with run_lock(settings.index_root, "index publish"):
        with pytest.raises(ExtractionBusyError, match="index publish"):
            await publish(settings)
    assert indexed == []


async def test_superseded_transfers_are_deleted_although_nothing_is_published(
    settings, indexed, backend
):
    """Only the newest whole version and a newer transfer in progress stay."""
    await first_version(settings)
    backend.down = True
    for version in (SECOND, THIRD, "20261204_030000", "20261205_030000"):
        receive(settings.incoming, version, ["A", "B"])
    for version in (SECOND, "20261205_030000"):
        (settings.incoming / version / "manifest.json").unlink()

    with pytest.raises(PublishError, match="Not publishing"):
        await publish(settings)

    left = sorted(path.name for path in settings.incoming.iterdir())
    assert left == ["20261204_030000", "20261205_030000"]


async def test_version_dated_in_the_future_does_not_go_live(settings, indexed):
    """It would make every later version look old; an earlier one is published."""
    now = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    receive(settings.incoming, FIRST, ["A"])
    receive(settings.incoming, "20270101_000000", ["A"])

    assert (await publish(settings, now=now)).version == FIRST
    with pytest.raises(PublishError, match="dated in the future") as raised:
        await publish(settings, now=now)
    assert raised.value.condition == "future"


async def test_nothing_is_staged_on_a_disk_that_would_fill_up(settings, indexed):
    """The host that serves production keeps the room the settings ask for."""
    root = await two_versions(settings)
    free = shutil.disk_usage(root).free / 1e9
    full = replace(settings, min_free_gigabytes=free * 2)

    with pytest.raises(PublishError, match="must stay free") as raised:
        await publish(full)

    assert raised.value.condition == "disk" and len(indexed) == 1
    assert (await publish(settings)).status == "published"
