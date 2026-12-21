"""SQLite cache shared by the discovery stages.

Each stage keeps one row per repository, keyed by the lowercase
``owner/name``, with the input it was computed from (push date, commit or
prompt fingerprint) so that a rerun can tell which rows are current. Only
results are stored there: an attempt that failed is counted in the
``failures`` table and never stands in for a result. Search pages are cached
per run so that an interrupted listing resumes where it stopped, and deleted
when the listing completes.

Records are stored as JSON and checked against their type when they are read.
A row that does not match, because another version wrote it or it is damaged,
counts as no result, so its stage works on that repository again.
"""

import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import TypeAdapter, ValidationError

from lean_explore.extract.discovery.records import ListedRepository

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS repositories (
    name TEXT PRIMARY KEY, record TEXT NOT NULL, last_seen_run TEXT NOT NULL,
    node_id TEXT, missed_full_listings INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS repositories_node_id ON repositories (node_id);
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
StageName = Literal["probes", "sources", "classifications"]
"""Stages with cached results, by the name of their table."""

_INPUT_COLUMNS: dict[StageName, str] = {
    "probes": "pushed_at",
    "sources": "revision",
    "classifications": "fingerprint",
}
_REPOSITORY = TypeAdapter(ListedRepository)
MISSED_LISTINGS_BEFORE_FORGETTING = 2
"""Complete full listings in a row that must miss a repository to drop it."""


Record = TypeVar("Record")


@dataclass(frozen=True)
class Stage(Generic[Record]):
    """A stage with cached results.

    Attributes:
        name: Name of the stage.
        adapter: Reads and writes the type of its records as JSON.
    """

    name: StageName
    adapter: TypeAdapter[Record]


@dataclass(frozen=True)
class StageResult(Generic[Record]):
    """What a stage found out about a repository, and from which input.

    Attributes:
        input_key: Push date, commit or fingerprint it was computed from.
        record: The result.
    """

    input_key: str | None
    record: Record


def current_record(
    result: StageResult[Record] | None, input_key: str | None
) -> Record | None:
    """Return the record of a result if it was computed from this input."""
    if result is None or result.input_key != input_key:
        return None
    return result.record


def _decode(adapter: TypeAdapter[Record], name: str, text: str) -> Record | None:
    """Read a stored record, or None when it does not match its type."""
    try:
        return adapter.validate_json(text, strict=True)
    except ValidationError as error:
        logger.info(
            "Ignoring a stored record of %s with %d errors", name, error.error_count()
        )
        return None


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

    def close(self) -> None:
        """Close the database."""
        self.connection.close()

    def save_repositories(
        self, repositories: Iterable[ListedRepository], run: str
    ) -> int:
        """Insert or replace listed repositories and mark them seen in ``run``.

        A repository is identified by its GitHub node identifier: when it is
        listed under a new name, the row of the old name and its stage results
        are deleted.
        """
        rows = [
            (
                repository.key,
                _REPOSITORY.dump_json(repository).decode(),
                run,
                repository.node_id,
            )
            for repository in repositories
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
            for table in (*_INPUT_COLUMNS, "failures"):
                self.connection.execute(
                    f"DELETE FROM {table} "
                    "WHERE name NOT IN (SELECT name FROM repositories)"
                )

    def repositories(self) -> dict[str, ListedRepository | None]:
        """Return every listed repository by its lowercase ``owner/name``.

        One whose stored record cannot be read is None: it is listed, but
        nothing is known about it until the next listing.
        """
        cursor = self.connection.execute("SELECT name, record FROM repositories")
        return {name: _decode(_REPOSITORY, name, text) for name, text in cursor}

    def repository_count(self) -> int:
        """Return the number of listed repositories."""
        cursor = self.connection.execute("SELECT COUNT(*) FROM repositories")
        return int(cursor.fetchone()[0])

    def save_result(
        self, stage: Stage[Record], name: str, input_key: str | None, record: Record
    ) -> None:
        """Store one stage result with the input it was computed from.

        A result ends the count of failed attempts of that stage.
        """
        with self.connection:
            self.connection.execute(
                f"INSERT OR REPLACE INTO {stage.name} "
                f"(name, {_INPUT_COLUMNS[stage.name]}, record) VALUES (?, ?, ?)",
                (name, input_key, stage.adapter.dump_json(record).decode()),
            )
            self.connection.execute(
                "DELETE FROM failures WHERE stage = ? AND name = ?", (stage.name, name)
            )

    def results(self, stage: Stage[Record]) -> dict[str, StageResult[Record]]:
        """Return the results of a stage, by lowercase ``owner/name``."""
        cursor = self.connection.execute(
            f"SELECT name, {_INPUT_COLUMNS[stage.name]}, record FROM {stage.name}"
        )
        return {
            name: StageResult(input_key, record)
            for name, input_key, text in cursor
            if (record := _decode(stage.adapter, name, text)) is not None
        }

    def save_failure(self, stage: StageName, name: str, failure: Failure) -> None:
        """Store the failed attempts of a stage on one repository."""
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO failures VALUES (?, ?, ?, ?, ?, ?, ?)",
                (stage, name, *astuple(failure)),
            )

    def failures(self, stage: StageName) -> dict[str, Failure]:
        """Return the failed attempts of a stage, by repository."""
        cursor = self.connection.execute(
            "SELECT name, input, attempts, retry_at, reason, detail "
            "FROM failures WHERE stage = ?",
            (stage,),
        )
        return {name: Failure(*row) for name, *row in cursor}

    def search_page(self, run: str, query: str, page: int) -> str | None:
        """Return the JSON of a cached search page of this run, or None."""
        cursor = self.connection.execute(
            "SELECT payload FROM search_pages WHERE run = ? AND query = ? AND page = ?",
            (run, query, page),
        )
        row = cursor.fetchone()
        return str(row[0]) if row else None

    def save_search_page(self, run: str, query: str, page: int, payload: str) -> None:
        """Cache the JSON of one search page of this run."""
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO search_pages VALUES (?, ?, ?, ?)",
                (run, query, page, payload),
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
        return str(row[0]) if row else None

    def clear_state(self, key: str) -> None:
        """Delete a state value."""
        with self.connection:
            self.connection.execute("DELETE FROM state WHERE key = ?", (key,))

    def set_state(self, key: str, value: str) -> None:
        """Store a state value."""
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO state VALUES (?, ?)", (key, value)
            )
