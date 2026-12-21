"""Tests for publishing, rolling back and pruning index versions."""

import os

import pytest

from lean_explore.extract.daily.versions import (
    Switch,
    current_version,
    list_versions,
    looks_like_index_root,
    move_into_versions,
    new_version_name,
    point,
    previous_version,
    prune,
    publish,
    rollback,
    undo_publish,
    withdraw,
)

VERSIONS = ["20261201_030000", "20261202_030000", "20261203_030000"]


def stage(root, version: str):
    """Create a staged version directory holding one file."""
    staged = root / "staging" / version
    staged.mkdir(parents=True)
    (staged / "lean_explore.db").write_text(version)
    return staged


def publish_all(root, versions=VERSIONS) -> None:
    """Publish versions in order."""
    for version in versions:
        publish(root, stage(root, version))


def live_text(root) -> str:
    """Read the live version's file through the ``current`` link."""
    return (root / "current" / "lean_explore.db").read_text()


def test_version_names_are_utc_timestamps():
    """A version is named after the time its build started."""
    from datetime import datetime, timezone

    moment = datetime(2026, 12, 15, 4, 5, 6, tzinfo=timezone.utc)
    assert new_version_name(moment) == "20261215_040506"


def test_publish_moves_links_forward(tmp_path):
    """Each publication makes the new version current and the old previous."""
    first = publish(tmp_path, stage(tmp_path, VERSIONS[0]))
    assert first == Switch(None, VERSIONS[0])
    assert previous_version(tmp_path) is None
    second = publish(tmp_path, stage(tmp_path, VERSIONS[1]))
    assert second == Switch(VERSIONS[0], VERSIONS[1])
    assert (current_version(tmp_path), previous_version(tmp_path)) == (
        VERSIONS[1],
        VERSIONS[0],
    )
    assert live_text(tmp_path) == VERSIONS[1]
    assert os.readlink(tmp_path / "current") == f"versions/{VERSIONS[1]}"


def test_publishing_a_version_twice_fails(tmp_path):
    """A published version is never overwritten."""
    publish_all(tmp_path, VERSIONS[:1])
    with pytest.raises(FileExistsError):
        publish(tmp_path, stage(tmp_path / "again", VERSIONS[0]))


def test_rollback_to_previous_and_to_a_named_version(tmp_path):
    """Rollback defaults to previous and accepts any kept version."""
    publish_all(tmp_path)
    assert rollback(tmp_path) == Switch(VERSIONS[2], VERSIONS[1])
    assert live_text(tmp_path) == VERSIONS[1]
    assert rollback(tmp_path, VERSIONS[0]) == Switch(VERSIONS[1], VERSIONS[0])
    assert previous_version(tmp_path) == VERSIONS[1]
    for unknown in ("20250101_000000", "../incoming", ""):
        with pytest.raises(ValueError):
            rollback(tmp_path, unknown or "current")
    assert live_text(tmp_path) == VERSIONS[0]


def test_withdrawing_twice_or_half_way_ends_in_the_same_place(tmp_path):
    """A withdrawal finishes whatever an interrupted one left to do."""
    publish_all(tmp_path, VERSIONS[:2])
    move_into_versions(tmp_path, stage(tmp_path, VERSIONS[2]))
    point(tmp_path, "previous", VERSIONS[1])

    for _ in range(2):
        withdraw(tmp_path, VERSIONS[2], VERSIONS[1], VERSIONS[0])
        assert current_version(tmp_path) == VERSIONS[1]
        assert previous_version(tmp_path) == VERSIONS[0]
        assert list_versions(tmp_path) == VERSIONS[:2]

    withdraw(tmp_path, VERSIONS[1], None, None)
    assert current_version(tmp_path) is None and previous_version(tmp_path) is None


def test_index_root_is_recognised(tmp_path):
    """A directory with versions or a live link is not an incoming one."""
    assert not looks_like_index_root(tmp_path)
    publish_all(tmp_path, VERSIONS[:1])
    assert looks_like_index_root(tmp_path)
    assert not looks_like_index_root(tmp_path / "versions" / VERSIONS[0])


def test_rollback_needs_a_previous_version(tmp_path):
    """Without a previous version there is nothing to roll back to."""
    publish_all(tmp_path, VERSIONS[:1])
    with pytest.raises(ValueError):
        rollback(tmp_path)


def test_undo_restores_links_and_deletes_the_version(tmp_path):
    """Undoing a publication puts both links back."""
    publish_all(tmp_path, VERSIONS[:2])
    switch = publish(tmp_path, stage(tmp_path, VERSIONS[2]))
    undo_publish(tmp_path, switch, VERSIONS[0])
    assert (current_version(tmp_path), previous_version(tmp_path)) == (
        VERSIONS[1],
        VERSIONS[0],
    )
    assert list_versions(tmp_path) == VERSIONS[:2]


def test_undo_of_the_first_version_leaves_no_links(tmp_path):
    """Undoing the first publication removes the ``current`` link."""
    switch = publish(tmp_path, stage(tmp_path, VERSIONS[0]))
    undo_publish(tmp_path, switch, None)
    assert current_version(tmp_path) is None
    assert not (tmp_path / "current").is_symlink()
    assert list_versions(tmp_path) == []


def test_prune_keeps_the_newest_and_the_linked_versions(tmp_path):
    """Pruning never deletes the current or previous version."""
    publish_all(tmp_path)
    rollback(tmp_path, VERSIONS[0])
    # The current version is the oldest and the previous one the newest.
    assert prune(tmp_path, keep=1) == [VERSIONS[1]]
    assert list_versions(tmp_path) == [VERSIONS[0], VERSIONS[2]]
    publish(tmp_path, stage(tmp_path, "20261204_030000"))
    assert prune(tmp_path, keep=1) == [VERSIONS[2]]
    assert list_versions(tmp_path) == [VERSIONS[0], "20261204_030000"]
