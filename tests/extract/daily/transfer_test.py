"""Tests for sending a built version with rsync."""

from lean_explore.extract.daily.manifest import Manifest, write_manifest
from lean_explore.extract.daily.transfer import rsync_commands, send_version
from tests.extract.daily.conftest import requires_rsync


def test_data_goes_first_and_the_manifest_last(tmp_path):
    """The data goes first, after the old manifest is dropped; the manifest last."""
    data, manifest = rsync_commands(tmp_path / "v", "index@host:", "ssh -p 22")
    assert data[-2:] == [f"{tmp_path / 'v'}/", "index@host:"]
    assert {"--checksum", "--delete", "--delete-before", "--delete-excluded"} <= set(
        data
    )
    assert data[data.index("--exclude") + 1] == "manifest.json"
    assert manifest[-2:] == [str(tmp_path / "v" / "manifest.json"), "index@host:"]
    assert data[data.index("-e") + 1] == "ssh -p 22"


def test_dry_run_sends_nothing(tmp_path):
    """A dry run only logs the commands."""
    version = tmp_path / "20261201_030000"
    version.mkdir()
    send_version(version, f"{tmp_path / 'absent'}/", "ssh", dry_run=True)
    assert not (tmp_path / "absent").exists()


@requires_rsync
def test_send_replaces_the_previous_version(tmp_path):
    """The incoming directory ends up holding exactly the new version."""
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "old.json").write_text("{}")
    (incoming / "manifest.json").write_text('{"version": "old"}')
    version = tmp_path / "20261201_030000"
    version.mkdir()
    (version / "lean_explore.db").write_bytes(b"database")
    write_manifest(version, Manifest(version.name, None, "now", [], {}))

    send_version(version, f"{incoming}/", "ssh")

    assert sorted(path.name for path in incoming.iterdir()) == [
        "lean_explore.db",
        "manifest.json",
    ]
    assert version.name in (incoming / "manifest.json").read_text()
