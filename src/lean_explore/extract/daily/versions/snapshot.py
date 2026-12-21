"""Copy the working database into a version, and say how two versions differ.

The build run keeps one database that it updates in place. A version is a
copy of it taken with SQLite's ``VACUUM INTO``, which reads one consistent
state of the database and writes a compact file. The copy holds no
embeddings: the serving server makes them, from the descriptions.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

from lean_explore.extract.daily.versions.records import (
    Counts,
)

_ADDED = """
SELECT count(*) FROM declarations AS new
WHERE NOT EXISTS (SELECT 1 FROM previous.declarations AS old WHERE old.name = new.name)
"""

_REMOVED = """
SELECT count(*) FROM previous.declarations AS old
WHERE NOT EXISTS (SELECT 1 FROM declarations AS new WHERE new.name = old.name)
"""

_CHANGED = """
SELECT count(*) FROM declarations AS new
JOIN previous.declarations AS old ON old.name = new.name
WHERE new.module IS NOT old.module OR new.docstring IS NOT old.docstring
   OR new.source_text IS NOT old.source_text
   OR new.dependencies IS NOT old.dependencies
"""
"""A source link is left out: it changes with every commit of its package."""

_NEWLY_DESCRIBED = """
SELECT count(*) FROM declarations AS new
LEFT JOIN previous.declarations AS old ON old.name = new.name
WHERE nullif(new.informalization, '') IS NOT NULL
  AND new.informalization IS NOT old.informalization
"""


def read_only_uri(database: Path) -> str:
    """Return the URI that opens a database file without changing it."""
    return f"{database.resolve().as_uri()}?mode=ro"


def _counts(connection: sqlite3.Connection) -> Counts:
    total, described = connection.execute(
        "SELECT count(*), count(nullif(informalization, '')) FROM declarations"
    ).fetchone()
    return {
        "declarations": total,
        "described": described,
        "undescribed": total - described,
    }


def database_counts(database: Path) -> Counts:
    """Count the declarations of a database and those with a description.

    Args:
        database: The database file.

    Returns:
        ``declarations``, ``described`` and ``undescribed``. An empty
        description counts as none.
    """
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        return _counts(connection)


def describe_database(database: Path, previous: Path | None) -> Counts:
    """Count a database and how it differs from the previous version's.

    Every number is read in one transaction, so together they describe one
    state of the database.

    Args:
        database: The database to describe.
        previous: The previous version's database, or None before the first.

    Returns:
        What ``database_counts`` and ``compare_databases`` return, in one.
    """
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        connection.isolation_level = None
        if previous is not None:
            connection.execute(
                "ATTACH DATABASE ? AS previous", (read_only_uri(previous),)
            )
        connection.execute("BEGIN")
        counts = _counts(connection)
        return {**counts, **_changes(connection, previous is not None, counts)}


def _changes(
    connection: sqlite3.Connection, has_previous: bool, counts: Counts
) -> Counts:
    """Count the changes against the attached previous database, if any."""
    if not has_previous:
        return {
            "added": counts["declarations"],
            "changed": 0,
            "removed": 0,
            "newly_described": counts["described"],
        }
    added, changed, removed, newly_described = (
        int(connection.execute(query).fetchone()[0])
        for query in (_ADDED, _CHANGED, _REMOVED, _NEWLY_DESCRIBED)
    )
    return {
        "added": added,
        "changed": changed,
        "removed": removed,
        "newly_described": newly_described,
    }


def compare_databases(database: Path, previous: Path | None) -> Counts:
    """Count how a database differs from that of the previous version.

    Args:
        database: The database to describe.
        previous: The previous version's database, or None before the first
            version, when every declaration is new.

    Returns:
        ``added`` and ``removed`` declarations, by name; ``changed`` ones,
        whose module, docstring, source or dependencies differ; and
        ``newly_described`` ones, which have a description the previous
        version did not have.
    """
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        if previous is not None:
            connection.execute(
                "ATTACH DATABASE ? AS previous", (read_only_uri(previous),)
            )
        return _changes(connection, previous is not None, _counts(connection))


def snapshot_database(database: Path, destination: Path) -> None:
    """Write a consistent, compact copy of a database without its embeddings.

    Args:
        database: The working database.
        destination: The file to create; it must not exist.
    """
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        connection.execute("VACUUM INTO ?", (str(destination),))
    with closing(sqlite3.connect(destination)) as copy:
        # The build server's records of its requests are not part of a version.
        copy.execute("DROP TABLE IF EXISTS description_attempts")
        copy.execute("DROP TABLE IF EXISTS description_requests")
        copy.commit()
        embedded = copy.execute(
            "SELECT count(*) FROM declarations "
            "WHERE informalization_embedding IS NOT NULL"
        ).fetchone()[0]
        if embedded:
            # A working database started from a published one has them.
            copy.execute("UPDATE declarations SET informalization_embedding = NULL")
            copy.commit()
            copy.execute("VACUUM")
