"""SQLite cache shared by the discovery stages.

Each stage keeps one row per repository, keyed by the lowercase
``owner/name``, with the input it was computed from (push date, commit or
prompt fingerprint) so that a rerun can tell which rows are current. Only
results are stored there: an attempt that failed is counted in the
``failures`` table and never stands in for a result. Search pages are cached
per run so that an interrupted listing resumes where it stopped, and deleted
when the listing completes.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories (
    name TEXT PRIMARY KEY, record TEXT NOT NULL, last_seen_run TEXT NOT NULL,
    node_id TEXT, missed_full_listings INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS probes (
    name TEXT PRIMARY KEY, pushed_at TEXT, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources (
    name TEXT PRIMARY KEY, revision TEXT, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS classifications (
    name TEXT PRIMARY KEY, fingerprint TEXT, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS failures (
    stage TEXT NOT NULL, name TEXT NOT NULL, input TEXT,
    attempts INTEGER NOT NULL, retry_at TEXT NOT NULL, reason TEXT NOT NULL,
    detail TEXT NOT NULL, PRIMARY KEY (stage, name));
CREATE TABLE IF NOT EXISTS search_pages (
    run TEXT, query TEXT, page INTEGER, payload TEXT NOT NULL,
    PRIMARY KEY (run, query, page));
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
_ADDED_COLUMNS = {
    "node_id": "TEXT",
    "missed_full_listings": "INTEGER NOT NULL DEFAULT 0",
}
"""Columns of ``repositories`` that caches written by older versions lack."""

_STAGE_TABLES = {
    "probes": "pushed_at",
    "sources": "revision",
    "classifications": "fingerprint",
}
MISSED_LISTINGS_BEFORE_FORGETTING = 2
"""Complete full listings in a row that must miss a repository to drop it."""


@dataclass(frozen=True)
class Failure:
    """The failed attempts of one stage on one repository.

    Attributes:
        input: Input of the last failed attempt (push date, commit or
            fingerprint).
        attempts: Failed attempts in a row.
        retry_at: ISO timestamp before which the stage does not try again.
        reason: Short identifier of the last failure.
        detail: Message of the last failure.
    """

    input: str | None
    attempts: int
    retry_at: str
    reason: str
    detail: str


class DiscoveryStore:
    """Read and write the discovery cache."""

    def __init__(self, path: Path):
        """Open or create the cache at ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=60)
        self.connection.executescript(_SCHEMA)
        self._add_missing_columns()
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS repositories_node_id ON repositories (node_id)"
        )

    def _add_missing_columns(self) -> None:
        """Bring a cache written by an older version up to the schema."""
        cursor = self.connection.execute("PRAGMA table_info(repositories)")
        present = {row[1] for row in cursor}
        with self.connection:
            for column, definition in _ADDED_COLUMNS.items():
                if column not in present:
                    self.connection.execute(
                        f"ALTER TABLE repositories ADD COLUMN {column} {definition}"
                    )
            if "node_id" not in present:
                self.connection.execute(
                    "UPDATE repositories "
                    "SET node_id = json_extract(record, '$.node_id')"
                )

    def close(self) -> None:
        """Close the database."""
        self.connection.close()

    def save_repositories(self, records: Iterable[dict[str, Any]], run: str) -> int:
        """Insert or replace listed repositories and mark them seen in ``run``.

        A repository is identified by its GitHub node identifier: when it is
        listed under a new name, the row of the old name and its stage results
        are deleted.
        """
        rows = [
            (record["key"], json.dumps(record), run, record.get("node_id"))
            for record in records
        ]
        renamed = [(node_id, name) for name, _, _, node_id in rows if node_id]
        with self.connection:
            cursor = self.connection.executemany(
                "DELETE FROM repositories WHERE node_id = ? AND name != ?", renamed
            )
            deleted = cursor.rowcount
            self.connection.executemany(
                "INSERT OR REPLACE INTO repositories "
                "(name, record, last_seen_run, node_id, missed_full_listings) "
                "VALUES (?, ?, ?, ?, 0)",
                rows,
            )
        if deleted > 0:
            self._delete_orphans()
        return len(rows)

    def forget_unseen(self, run: str) -> int:
        """Drop repositories that complete full listings keep missing.

        Call this after a complete full listing. A repository the listing did
        not see is dropped, with its stage results, once
        ``MISSED_LISTINGS_BEFORE_FORGETTING`` such listings in a row missed it;
        being listed by any run in between starts the count again.

        Returns:
            The number of repositories dropped.
        """
        with self.connection:
            self.connection.execute(
                "UPDATE repositories SET missed_full_listings = "
                "missed_full_listings + 1 WHERE last_seen_run != ?",
                (run,),
            )
            cursor = self.connection.execute(
                "DELETE FROM repositories WHERE missed_full_listings >= ?",
                (MISSED_LISTINGS_BEFORE_FORGETTING,),
            )
        if cursor.rowcount > 0:
            self._delete_orphans()
        return cursor.rowcount

    def _delete_orphans(self) -> None:
        """Delete stage results and failures of repositories no longer listed."""
        with self.connection:
            for table in (*_STAGE_TABLES, "failures"):
                self.connection.execute(
                    f"DELETE FROM {table} "
                    "WHERE name NOT IN (SELECT name FROM repositories)"
                )

    def repositories(self) -> Iterator[dict[str, Any]]:
        """Yield every listed repository record."""
        cursor = self.connection.execute("SELECT record FROM repositories")
        for (record,) in cursor:
            yield json.loads(record)

    def repository_count(self) -> int:
        """Return the number of listed repositories."""
        cursor = self.connection.execute("SELECT COUNT(*) FROM repositories")
        return int(cursor.fetchone()[0])

    def save_stage(self, table: str, name: str, key: str | None, record: dict) -> None:
        """Store one stage result with the input it was computed from.

        A result ends the count of failed attempts of that stage.
        """
        column = _STAGE_TABLES[table]
        with self.connection:
            self.connection.execute(
                f"INSERT OR REPLACE INTO {table} (name, {column}, record) "
                "VALUES (?, ?, ?)",
                (name, key, json.dumps(record)),
            )
            self.connection.execute(
                "DELETE FROM failures WHERE stage = ? AND name = ?", (table, name)
            )

    def stage(self, table: str) -> dict[str, tuple[str | None, dict[str, Any]]]:
        """Return every row of a stage table as name -> (input key, record)."""
        column = _STAGE_TABLES[table]
        cursor = self.connection.execute(f"SELECT name, {column}, record FROM {table}")
        return {name: (key, json.loads(record)) for name, key, record in cursor}

    def save_failure(self, stage: str, name: str, failure: Failure) -> None:
        """Store the failed attempts of a stage on one repository."""
        if stage not in _STAGE_TABLES:
            raise ValueError(f"Unknown stage: {stage}")
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO failures VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    stage,
                    name,
                    failure.input,
                    failure.attempts,
                    failure.retry_at,
                    failure.reason,
                    failure.detail,
                ),
            )

    def failures(self, stage: str) -> dict[str, Failure]:
        """Return the failed attempts of a stage, by repository."""
        cursor = self.connection.execute(
            "SELECT name, input, attempts, retry_at, reason, detail "
            "FROM failures WHERE stage = ?",
            (stage,),
        )
        return {name: Failure(*row) for name, *row in cursor}

    def search_page(self, run: str, query: str, page: int) -> dict | None:
        """Return a cached search page of this run, or None."""
        cursor = self.connection.execute(
            "SELECT payload FROM search_pages WHERE run = ? AND query = ? AND page = ?",
            (run, query, page),
        )
        row = cursor.fetchone()
        return json.loads(row[0]) if row else None

    def save_search_page(self, run: str, query: str, page: int, payload: dict) -> None:
        """Cache one search page of this run."""
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO search_pages VALUES (?, ?, ?, ?)",
                (run, query, page, json.dumps(payload)),
            )

    def drop_search_pages(self, keep_run: str | None = None) -> None:
        """Delete cached search pages and reclaim the space.

        Args:
            keep_run: Run whose pages stay, so that it can resume; None deletes
                every page.
        """
        with self.connection:
            cursor = self.connection.execute(
                "DELETE FROM search_pages WHERE run IS NOT ?", (keep_run,)
            )
        if cursor.rowcount > 0:
            self.connection.execute("VACUUM")

    def get_state(self, key: str) -> str | None:
        """Return a stored state value, or None."""
        cursor = self.connection.execute(
            "SELECT value FROM state WHERE key = ?", (key,)
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def set_state(self, key: str, value: str) -> None:
        """Store a state value."""
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO state VALUES (?, ?)", (key, value)
            )
