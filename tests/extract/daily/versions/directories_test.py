"""Tests for linking, deleting and pruning index versions."""

import os
import shutil
from datetime import datetime, timezone

import pytest

from lean_explore.extract.daily.versions import (
    check_version_name,
    current_version,
    delete_version,
    finish_deletions,
    list_versions,
    looks_like_index_root,
    move_into_versions,
    new_version_name,
    previous_version,
    prune,
    set_links,
    version_time,
)

VERSIONS = ["20261201_030000", "20261202_030000", "20261203_030000"]


def stage(root, version: str):
    """Create a staged version directory holding one file."""
    staged = root / "staging" / version
    staged.mkdir(parents=True)
    (staged / "lean_explore.db").write_text(version)
    return staged


def publish(root, version: str) -> None:
    """Move a version into place and make it live."""
    before = current_version(root)
    move_into_versions(root, stage(root, version))
    set_links(root, version, before)


def publish_all(root, versions=VERSIONS) -> None:
    """Publish versions in order."""
    for version in versions:
        publish(root, version)


def links(root) -> tuple[str | None, str | None]:
    """Return the live and the previous version."""
    return current_version(root), previous_version(root)


def live_text(root) -> str:
    """Read the live version's file through the ``current`` link."""
    return (root / "current" / "lean_explore.db").read_text()


def test_version_names_are_utc_timestamps():
    """A version is named after the time its build started."""
    moment = datetime(2026, 12, 15, 4, 5, 6, tzinfo=timezone.utc)
    assert new_version_name(moment) == "20261215_040506"
    assert version_time("20261215_040506") == moment
    with pytest.raises(ValueError):
        version_time("20261315_040506")


def test_links_move_forward_and_back(tmp_path):
    """Both links are set, and a link that is not wanted is removed."""
    publish(tmp_path, VERSIONS[0])
    assert links(tmp_path) == (VERSIONS[0], None)
    publish(tmp_path, VERSIONS[1])
    assert links(tmp_path) == (VERSIONS[1], VERSIONS[0])
    assert live_text(tmp_path) == VERSIONS[1]
    assert os.readlink(tmp_path / "current") == f"versions/{VERSIONS[1]}"

    for _ in range(2):
        set_links(tmp_path, VERSIONS[0], None)
        assert links(tmp_path) == (VERSIONS[0], None)
    with pytest.raises(FileNotFoundError):
        set_links(tmp_path, VERSIONS[2], None)
    assert live_text(tmp_path) == VERSIONS[0]


def test_publishing_a_version_twice_fails(tmp_path):
    """A published version is never overwritten."""
    publish_all(tmp_path, VERSIONS[:1])
    with pytest.raises(FileExistsError):
        publish(tmp_path, VERSIONS[0])


@pytest.mark.parametrize("name", ["20250101_000000", "../incoming", "current", ""])
def test_only_kept_versions_have_a_valid_name(tmp_path, name):
    """A path, a link or a version that is gone is not a version."""
    publish_all(tmp_path, VERSIONS[:1])
    check_version_name(tmp_path, VERSIONS[0])
    with pytest.raises(ValueError, match="is not a published version"):
        check_version_name(tmp_path, name)


def test_half_deleted_version_is_no_version(tmp_path, monkeypatch):
    """A deletion that is interrupted leaves nothing with a version's name."""
    publish_all(tmp_path, VERSIONS[:2])
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", lambda *arguments, **options: None)
        delete_version(tmp_path, VERSIONS[0])

    assert list_versions(tmp_path) == [VERSIONS[1]]
    assert len(list((tmp_path / "versions").iterdir())) == 2
    finish_deletions(tmp_path)
    assert len(list((tmp_path / "versions").iterdir())) == 1
    delete_version(tmp_path, VERSIONS[0])


def test_index_root_is_recognised(tmp_path):
    """A directory with versions or a live link is not an incoming one."""
    assert not looks_like_index_root(tmp_path)
    publish_all(tmp_path, VERSIONS[:1])
    assert looks_like_index_root(tmp_path)
    assert not looks_like_index_root(tmp_path / "versions" / VERSIONS[0])


def test_prune_keeps_the_newest_and_the_linked_versions(tmp_path):
    """Pruning never deletes the current or previous version."""
    publish_all(tmp_path)
    set_links(tmp_path, VERSIONS[0], VERSIONS[2])
    # The current version is the oldest and the previous one the newest.
    assert prune(tmp_path, keep=1) == [VERSIONS[1]]
    assert list_versions(tmp_path) == [VERSIONS[0], VERSIONS[2]]
    publish(tmp_path, "20261204_030000")
    assert prune(tmp_path, keep=1) == [VERSIONS[2]]
    assert list_versions(tmp_path) == [VERSIONS[0], "20261204_030000"]
