"""Tests for copying a database into a version and comparing two versions."""

import sqlite3
from contextlib import closing

from lean_explore.extract.daily.versions import (
    database_counts,
    describe_database,
    snapshot_database,
)
from tests.extract.builders import make_declaration, write_database


def changes(database, previous) -> dict[str, int]:
    """Return the counts that compare a database with the previous one."""
    counts = describe_database(database, previous)
    assert counts.items() >= database_counts(database).items()
    keys = ("added", "changed", "removed", "newly_described")
    return {key: counts[key] for key in keys}


def test_snapshot_is_a_whole_copy_without_embeddings(tmp_path):
    """Descriptions are copied; embeddings are left for the serving server."""
    rows = [
        make_declaration("A", informalization="About A.", embedding=[1.0, 2.0]),
        make_declaration("B"),
    ]
    database = write_database(tmp_path / "work" / "lean_explore.db", rows)
    with closing(sqlite3.connect(database)) as writer:
        # A change that is not committed is not part of the copy.
        writer.execute("DELETE FROM declarations WHERE name = 'B'")

        snapshot_database(database, tmp_path / "copy.db")

    with closing(sqlite3.connect(tmp_path / "copy.db")) as copy:
        copied = copy.execute(
            "SELECT name, informalization, informalization_embedding "
            "FROM declarations ORDER BY name"
        ).fetchall()
    assert copied == [("A", "About A.", None), ("B", None, None)]
    assert database_counts(database) == {
        "declarations": 2,
        "described": 1,
        "undescribed": 1,
    }
    assert database_counts(tmp_path / "copy.db") == {
        "declarations": 2,
        "described": 1,
        "undescribed": 1,
    }


def test_first_version_is_all_new(tmp_path):
    """Without a previous version every declaration is added."""
    rows = [make_declaration("A", informalization="About A."), make_declaration("B")]
    database = write_database(tmp_path / "new.db", rows)

    assert changes(database, None) == {
        "added": 2,
        "changed": 0,
        "removed": 0,
        "newly_described": 1,
    }


def test_versions_are_compared_by_name(tmp_path):
    """A moved link is no change; another source, docstring or description is."""
    previous = write_database(
        tmp_path / "old.db",
        [
            make_declaration("Same", informalization="About Same."),
            make_declaration("Source", informalization="About Source."),
            make_declaration("Doc"),
            make_declaration("Gone"),
            make_declaration("Redescribed", informalization="Old words."),
        ],
    )
    same = make_declaration("Same", informalization="About Same.")
    same.source_link = "https://example.com/another-commit/Same"
    database = write_database(
        tmp_path / "new.db",
        [
            same,
            make_declaration("Source", source_text="def Source := 1"),
            make_declaration("Doc", docstring="Documented."),
            make_declaration("New", informalization="About New."),
            make_declaration("Redescribed", informalization="New words."),
        ],
    )

    assert changes(database, previous) == {
        "added": 1,
        "changed": 2,
        "removed": 1,
        "newly_described": 2,
    }
    assert changes(database, database) == {
        "added": 0,
        "changed": 0,
        "removed": 0,
        "newly_described": 0,
    }
