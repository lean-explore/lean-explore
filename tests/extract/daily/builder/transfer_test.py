"""Tests for sending a built version with rsync."""

import pytest

from lean_explore.extract.daily.builder.transfer import (
    TransferError,
    rsync_commands,
    send_version,
    version_destination,
)
from lean_explore.extract.daily.publisher.incoming import received_versions
from lean_explore.extract.daily.versions import Manifest, write_manifest
from tests.extract.daily.conftest import requires_rsync

VERSION = "20261201_030000"


def built(tmp_path, version: str = VERSION):
    """Make a built version with a database and a file the manifest lacks."""
    directory = tmp_path / "builds" / version
    directory.mkdir(parents=True)
    (directory / "lean_explore.db").write_bytes(b"database of " + version.encode())
    write_manifest(directory, Manifest(version, None, "now", [], {}))
    (directory / "notes.txt").write_text("not part of the version")
    return directory


@pytest.mark.parametrize(
    ("destination", "expected"),
    [
        ("index@host:", f"index@host:{VERSION}/"),
        ("index@host:incoming", f"index@host:incoming/{VERSION}/"),
        ("/srv/incoming/", f"/srv/incoming/{VERSION}/"),
    ],
)
def test_version_goes_into_a_directory_of_its_name(destination, expected):
    """The destination names the incoming directory, never a version."""
    assert version_destination(destination, VERSION) == expected


def test_listed_files_go_first_the_manifest_last_and_nothing_is_deleted(tmp_path):
    """Only what the manifest lists is sent, and no call can delete."""
    directory = built(tmp_path)

    data, manifest = rsync_commands(directory, "index@host:", "ssh -p 22")

    target = f"index@host:{VERSION}/"
    assert data[-3:] == ["--", "lean_explore.db", target]
    assert manifest[-3:] == ["--", "manifest.json", target]
    assert "--relative" in data
    assert data[data.index("-e") + 1] == "ssh -p 22"
    assert not [word for word in data + manifest if word.startswith("--delete")]
    assert "--exclude" not in data and "notes.txt" not in " ".join(data)


@requires_rsync
def test_send_adds_a_version_and_leaves_what_was_there(tmp_path):
    """An earlier version and a stray file are still there after a transfer."""
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    send_version(built(tmp_path, "20261130_030000"), f"{incoming}/", "ssh")
    (incoming / "stray.json").write_text("{}")

    send_version(built(tmp_path), str(incoming), "ssh")

    assert sorted(path.name for path in incoming.iterdir()) == [
        "20261130_030000",
        VERSION,
        "stray.json",
    ]
    assert sorted(path.name for path in (incoming / VERSION).iterdir()) == [
        "lean_explore.db",
        "manifest.json",
    ]
    assert [path.name for path in received_versions(incoming)] == [
        "20261130_030000",
        VERSION,
    ]


@requires_rsync
def test_destination_that_is_an_index_root_is_refused_and_untouched(tmp_path):
    """Naming the index root in place of its incoming directory deletes nothing."""
    root = tmp_path / "index"
    (root / "versions" / "20261101_000000").mkdir(parents=True)
    (root / "versions" / "20261101_000000" / "lean_explore.db").write_text("live")
    (root / "current").symlink_to("versions/20261101_000000")
    (root / "incoming").mkdir()
    before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))

    with pytest.raises(TransferError, match="must be the incoming directory"):
        send_version(built(tmp_path), f"{root}/", "ssh")

    assert sorted(str(path.relative_to(root)) for path in root.rglob("*")) == before
    send_version(built(tmp_path, "20261202_030000"), f"{root}/incoming", "ssh")
    assert (root / "current" / "lean_explore.db").read_text() == "live"


@requires_rsync
def test_wrong_directory_only_gains_a_directory(tmp_path):
    """A destination that cannot be recognised still loses nothing."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "precious").write_text("data")

    send_version(built(tmp_path), f"{elsewhere}/", "ssh")

    assert (elsewhere / "precious").read_text() == "data"
    assert sorted(path.name for path in elsewhere.iterdir()) == [VERSION, "precious"]


def test_incomplete_and_misnamed_directories_are_not_received(tmp_path):
    """A version counts once its manifest, which is sent last, is there."""
    incoming = tmp_path / "incoming"
    (incoming / VERSION).mkdir(parents=True)
    (incoming / VERSION / "lean_explore.db").write_text("x")
    (incoming / "notes").mkdir()
    (incoming / "notes" / "manifest.json").write_text("{}")

    assert received_versions(incoming) == []
    assert received_versions(tmp_path / "absent") == []
