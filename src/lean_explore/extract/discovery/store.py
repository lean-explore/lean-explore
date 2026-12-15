"""SQLite cache shared by the discovery stages.

Each stage keeps one row per repository, keyed by the lowercase
``owner/name``, with the input it was computed from (push date, commit or
prompt fingerprint) so that a rerun can tell which rows are current. Search
pages are cached per run so that an interrupted listing resumes where it
stopped, and deleted when the listing completes.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories (
    name TEXT PRIMARY KEY, record TEXT NOT NULL, last_seen_run TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS probes (
    name TEXT PRIMARY KEY, pushed_at TEXT, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources (
    name TEXT PRIMARY KEY, revision TEXT, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS classifications (
    name TEXT PRIMARY KEY, fingerprint TEXT, record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS search_pages (
    run TEXT, query TEXT, page INTEGER, payload TEXT NOT NULL,
    PRIMARY KEY (run, query, page));
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
_STAGE_TABLES = {
    "probes": "pushed_at",
    "sources": "revision",
    "classifications": "fingerprint",
}


class DiscoveryStore:
    """Read and write the discovery cache."""

    def __init__(self, path: Path):
        """Open or create the cache at ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=60)
        self.connection.executescript(_SCHEMA)

    def close(self) -> None:
        """Close the database."""
        self.connection.close()

    def save_repositories(self, records: Iterable[dict[str, Any]], run: str) -> int:
        """Insert or replace listed repositories and mark them seen in ``run``."""
        rows = [(record["key"], json.dumps(record), run) for record in records]
        with self.connection:
            self.connection.executemany(
                "INSERT OR REPLACE INTO repositories VALUES (?, ?, ?)", rows
            )
        return len(rows)

    def forget_unseen(self, run: str) -> int:
        """Delete listed repositories that ``run`` did not see; return how many."""
        with self.connection:
            cursor = self.connection.execute(
                "DELETE FROM repositories WHERE last_seen_run != ?", (run,)
            )
        return cursor.rowcount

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
        """Store one stage result with the input it was computed from."""
        column = _STAGE_TABLES[table]
        with self.connection:
            self.connection.execute(
                f"INSERT OR REPLACE INTO {table} (name, {column}, record) "
                "VALUES (?, ?, ?)",
                (name, key, json.dumps(record)),
            )

    def stage(self, table: str) -> dict[str, tuple[str | None, dict[str, Any]]]:
        """Return every row of a stage table as name -> (input key, record)."""
        column = _STAGE_TABLES[table]
        cursor = self.connection.execute(f"SELECT name, {column}, record FROM {table}")
        return {name: (key, json.loads(record)) for name, key, record in cursor}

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

    def drop_search_pages(self) -> None:
        """Delete every cached search page and reclaim the space."""
        with self.connection:
            self.connection.execute("DELETE FROM search_pages")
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
