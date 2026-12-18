"""Tests for the publish run: verify, embed what is new, switch, roll back.

Versions are received as a build would send them, a database and its
manifest in a directory of the version's name, and published with the
embedding and index step replaced; ``publish_real_test.py`` runs the real
one.
"""

import json
import os
import sys
from dataclasses import replace

import pytest

from lean_explore.extract.daily import publish as publish_module
from lean_explore.extract.daily.journal import failure_marker, read_journal
from lean_explore.extract.daily.manifest import read_manifest, write_manifest
from lean_explore.extract.daily.publish import PublishError
from lean_explore.extract.daily.staging import stage_received
from lean_explore.extract.daily.versions import (
    current_version,
    list_versions,
    previous_version,
    rollback,
)
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from tests.extract.daily.publishing import (
    FIRST,
    SECOND,
    cannot_serve,
    down,
    publish,
    receive,
    switch_count,
    two_versions,
)


async def test_nothing_received_means_nothing_to_do(settings, indexed):
    """A run with an empty incoming directory does nothing."""
    result = await publish(settings)
    assert result.status == "nothing" and indexed == []


async def test_first_version_is_made_live_without_restarting_the_backend(
    settings, indexed
):
    """There is nothing to go back to, so the backend is left to a person."""
    receive(settings.incoming, FIRST, ["A", "B"])

    result = await publish(settings, check=down)

    root = settings.index_root
    assert (result.status, result.version) == ("published", FIRST)
    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert switch_count(settings) == 0
    manifest = read_manifest(root / "current")
    assert manifest.stage == "published" and manifest.counts["names"] == 2
    assert set(manifest.files) == {"lean_explore.db", "indexed"}
    assert manifest.details["embedding"]["model"] == "model-a"
    assert not (root / "staging").exists() and read_journal(root) is None
    again = await publish(settings)
    assert again.status == "nothing" and switch_count(settings) == 0


async def test_first_version_that_fails_a_forced_switch_leaves_nothing_live(
    settings, indexed
):
    """Asked to switch with no earlier version, a failure is said plainly."""
    receive(settings.incoming, FIRST, ["A", "B"])

    with pytest.raises(PublishError, match="nothing is live now") as raised:
        await publish(settings, check=down, switch_first=True)

    root = settings.index_root
    assert raised.value.final and switch_count(settings) == 1
    assert current_version(root) is None and list_versions(root) == []
    assert not (root / "current").is_symlink()
    assert failure_marker(root, FIRST).exists()


async def test_second_version_reuses_the_live_one_and_restarts_the_backend(
    settings, indexed
):
    """The live database is the embedding cache, and old copies are deleted."""
    root = await two_versions(settings)

    result = await publish(settings)

    assert indexed == [None, root / "versions" / FIRST / "lean_explore.db"]
    assert (result.switch.before, result.switch.after) == (FIRST, SECOND)
    assert (current_version(root), previous_version(root)) == (SECOND, FIRST)
    assert switch_count(settings) == 1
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
    assert recorded["model"] == change.get("embedding_model", "model-a")


async def test_live_version_without_a_recorded_model_is_not_reused(settings, indexed):
    """What the live vectors were made with must be known to reuse them."""
    root = await two_versions(settings)
    manifest = read_manifest(root / "current")
    del manifest.details["embedding"]
    write_manifest(root / "versions" / FIRST, manifest)

    await publish(settings)

    assert indexed == [None, None]


async def test_version_the_backend_fails_on_is_withdrawn_and_marked(settings, indexed):
    """The earlier version is served again, and nothing retries by itself."""
    root = await two_versions(settings)

    with pytest.raises(PublishError, match="backend serves again") as raised:
        await publish(settings, check=cannot_serve(SECOND))

    assert raised.value.final and f"Rolled back to {FIRST}" in str(raised.value)
    assert (current_version(root), previous_version(root)) == (FIRST, None)
    assert list_versions(root) == [FIRST] and switch_count(settings) == 2
    assert failure_marker(root, SECOND).exists() and read_journal(root) is None
    assert not (root / "staging").exists()
    assert (await publish(settings)).status == "nothing"
    retried = await publish(settings, retry=True)
    assert retried.status == "published" and current_version(root) == SECOND


async def test_backend_that_does_not_come_back_is_reported_as_such(settings, indexed):
    """The message does not claim a rollback that was not verified."""
    root = await two_versions(settings)
    calls = []

    def check(settings, version, timeout):
        calls.append(version)
        if len(calls) > 2:
            raise PublishError("backend did not answer")

    with pytest.raises(PublishError, match="did not come back") as raised:
        await publish(settings, check=check)

    assert "serves again" not in str(raised.value)
    assert calls == [FIRST, FIRST, SECOND, FIRST]
    assert current_version(root) == FIRST and list_versions(root) == [FIRST]


async def test_failing_switch_command_rolls_back(settings, indexed):
    """A switch command that fails leaves the earlier version live."""
    root = await two_versions(settings)
    failing = [sys.executable, "-c", "raise SystemExit(3)"]

    with pytest.raises(PublishError, match="Switch command failed") as raised:
        await publish(replace(settings, switch_command=failing))

    assert raised.value.final
    assert current_version(root) == FIRST and list_versions(root) == [FIRST]


async def test_error_of_any_kind_after_the_links_moved_rolls_back(settings, indexed):
    """A mistake that is not a publish error is undone like one."""
    root = await two_versions(settings)

    def check(settings, version, timeout):
        if version == SECOND:
            raise TypeError("'<' not supported between 'float' and 'str'")

    with pytest.raises(PublishError, match="not supported"):
        await publish(settings, check=check)

    assert current_version(root) == FIRST and list_versions(root) == [FIRST]
    assert switch_count(settings) == 2


async def test_nothing_is_switched_while_the_backend_is_unhealthy(settings, indexed):
    """A wrong health URL or a stopped backend costs no restart, then a marker."""
    root = await two_versions(settings)

    for attempt in (1, 2):
        with pytest.raises(PublishError, match="Not switching") as raised:
            await publish(settings, check=down)
        assert not raised.value.final and f"Attempt {attempt} of 3" in str(raised.value)
    with pytest.raises(PublishError, match="attempt 3 of 3") as raised:
        await publish(settings, check=down)

    assert raised.value.final and failure_marker(root, SECOND).exists()
    assert switch_count(settings) == 0 and len(indexed) == 1
    assert current_version(root) == FIRST and list_versions(root) == [FIRST]
    assert (await publish(settings, check=down)).status == "nothing"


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


async def test_shrunken_database_is_refused_unless_forced(settings, indexed):
    """A version that lost a large part of the index is not made live."""
    names = [f"D{index}" for index in range(10)]
    receive(settings.incoming, FIRST, names)
    await publish(settings)
    receive(settings.incoming, SECOND, names[:3])
    root = settings.index_root

    with pytest.raises(PublishError, match="a drop of more than 10%"):
        await publish(settings)
    assert current_version(root) == FIRST and switch_count(settings) == 0

    result = await publish(settings, force=True)
    assert result.status == "published" and current_version(root) == SECOND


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


async def test_files_the_build_does_not_make_are_carried_forward(settings, indexed):
    """A tree ranker model of the live version is part of the next one."""
    settings = replace(settings, carry_forward=["tree_ranker.txt", "meta/ranker.json"])
    receive(settings.incoming, FIRST, ["A", "B"])
    (settings.incoming / FIRST / "tree_ranker.txt").write_text("model")
    (settings.incoming / FIRST / "meta").mkdir()
    (settings.incoming / FIRST / "meta" / "ranker.json").write_text("{}")
    write_manifest(settings.incoming / FIRST, read_manifest(settings.incoming / FIRST))
    await publish(settings)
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

    assert current_version(root) == FIRST and switch_count(settings) == 0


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
    manifest.files["linked"] = {"size": 3, "sha256": ""}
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


async def test_rollback_and_back(settings, indexed):
    """A rollback makes the previous version live, and a second one undoes it."""
    root = await two_versions(settings)
    await publish(settings)

    rollback(root)
    assert (current_version(root), previous_version(root)) == (FIRST, SECOND)
    rollback(root)
    assert (current_version(root), previous_version(root)) == (SECOND, FIRST)
    assert (await publish(settings)).status == "nothing"
