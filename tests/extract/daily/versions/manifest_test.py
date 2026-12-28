"""Tests for writing and verifying version manifests."""

import json

import pytest

from lean_explore.extract.daily.versions import (
    Manifest,
    read_manifest,
    verify_files,
    write_manifest,
)


@pytest.fixture
def version(tmp_path):
    """A version directory with a database and an index directory."""
    directory = tmp_path / "20261201_030000"
    (directory / "bm25_name_raw").mkdir(parents=True)
    (directory / "lean_explore.db").write_bytes(b"database")
    (directory / "bm25_name_raw" / "params.index.json").write_text("{}")
    manifest = Manifest(
        version=directory.name,
        previous_version=None,
        created_at="2026-12-01T03:00:00+00:00",
        packages=[
            {"name": "demo", "repo": "https://host.example/a/b", "commit": "0" * 40}
        ],
        counts={"declarations": 1},
    )
    write_manifest(directory, manifest)
    return directory


def test_manifest_lists_every_file_but_itself(version):
    """Files in subdirectories are listed by their relative path."""
    manifest = read_manifest(version)
    assert sorted(manifest.files) == [
        "bm25_name_raw/params.index.json",
        "lean_explore.db",
    ]
    assert manifest.files["lean_explore.db"].size == len(b"database")
    assert verify_files(version, manifest) == []


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda path: path.write_bytes(b"databasf"), "does not match its checksum"),
        (lambda path: path.write_bytes(b"data"), "has 4 bytes, not 8"),
        (lambda path: path.unlink(), "is missing"),
    ],
)
def test_damage_is_reported(version, damage, message):
    """A changed, truncated or missing file is reported."""
    damage(version / "lean_explore.db")
    problems = verify_files(version, read_manifest(version))
    assert len(problems) == 1 and message in problems[0]


def test_unknown_format_is_refused(version):
    """A manifest of another format version is not read."""
    path = version / "manifest.json"
    document = json.loads(path.read_text())
    path.write_text(json.dumps({**document, "format": 2}))
    with pytest.raises(ValueError, match="format"):
        read_manifest(version)


def test_everything_a_manifest_says_survives_being_read(version):
    """Reading and writing it again changes nothing in the file."""
    path = version / "manifest.json"
    document = json.loads(path.read_text())
    document["packages"][0] |= {"ref": "HEAD", "licence": "MIT"}
    document["counts"] |= {"added": 1, "sent": 1, "vectors": 1}
    document["details"] = {
        "prompt_version": "3",
        "description_failure": None,
        "not_fetched": {},
        "left_out": {"demo": "it is broken"},
        "limited": {},
        "embedding": {
            "model": "a",
            "max_seq_length": 512,
            "dimension": None,
            "text_version": 2,
        },
        "adopted": True,
    }
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    path.write_text(text)

    write_manifest(version, read_manifest(version))

    assert path.read_text() == text


@pytest.mark.parametrize(
    "change",
    [
        {"version": "../../etc"},
        {"version": "20261201_030000/x"},
        {"version": None},
        {"files": {"../outside.db": {"size": 1, "sha256": "0"}}},
        {"files": {"/etc/passwd": {"size": 1, "sha256": "0"}}},
        {"files": ["lean_explore.db"]},
        {"files": {"lean_explore.db": {"size": "1", "sha256": "0"}}},
        {"files": {"lean_explore.db": {"size": 1}}},
        {"packages": [{"name": 1}]},
        {"packages": [{"name": "demo"}]},
        {"counts": {"declarations": "1"}},
        {"counts": {"declarations": True}},
        {"details": {"embedding": {"model": "a"}}},
        {"details": {"left_out": ["demo"]}},
        {"created_at": None},
        {"unknown": 1},
    ],
)
def test_manifest_with_a_field_that_does_not_fit_is_refused(version, change):
    """A received manifest cannot point outside its version, nor hold nonsense."""
    path = version / "manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError):
        read_manifest(version)
