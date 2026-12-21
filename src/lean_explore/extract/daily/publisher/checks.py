"""Check a version before it is made live: what was received and what was built.

A received database is compared with its manifest and with the live
version, so a file that is not the one that was built, or that lost a large
part of the index, is not published. The built indices are then loaded the
way the backend loads them: FAISS, both BM25 indices, the text index, whose
fingerprint must be the database's, and the additional embedding view when
there is one. The backend loads most of them only at the first query, so a
version that passes here does not fail there.
"""

import json
import math
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

from lean_explore.extract.daily.versions import (
    DATABASE_NAME,
    Counts,
    Manifest,
    database_counts,
    read_only_uri,
)
from lean_explore.search.embedding_view import EMBEDDING_VIEW_DIRNAME, EmbeddingView
from lean_explore.search.indexes import SearchIndexes
from lean_explore.search.text_base import TEXT_INDEX_DIRNAME, declarations_fingerprint
from lean_explore.search.text_index import TextIndex

_EMBEDDED = "informalization_embedding IS NOT NULL"

_FINGERPRINT_ROWS = (
    "SELECT id, coalesce(name, ''), module, docstring, source_text, "
    "informalization, dependencies FROM declarations ORDER BY id"
)


class PublishError(RuntimeError):
    """A received version could not be published.

    Attributes:
        final: Whether trying again without a person's help is pointless or
            harmful, as after the backend was restarted on a version it
            could not serve.
        condition: Name of the lasting condition that is to blame rather
            than the version, such as a backend that is down, if one is.
            Every run fails on it until it is put right.
    """

    def __init__(
        self, message: str, final: bool = False, condition: str | None = None
    ) -> None:
        """Record the message, whether it is final, and what is to blame."""
        super().__init__(message)
        self.final = final
        self.condition = condition


def _connect(database: Path) -> sqlite3.Connection:
    return sqlite3.connect(read_only_uri(database), uri=True)


def _scalar(database: Path, query: str) -> object:
    """Return the first value of the first row of a query, or None."""
    with closing(_connect(database)) as connection:
        row = connection.execute(query).fetchone()
    return None if row is None else row[0]


def check_received(
    staging: Path,
    manifest: Manifest,
    live_database: Path | None,
    max_shrink_fraction: float,
    force: bool = False,
) -> None:
    """Check a received database against its manifest and the live version.

    Args:
        staging: The staged version directory.
        manifest: The received manifest.
        live_database: The live version's database, if there is one.
        max_shrink_fraction: Largest share of the live version's
            declarations, and of its descriptions, that the received database
            may lack.
        force: Accept a database that lacks more.

    Raises:
        PublishError: If the manifest does not list the database, the
            database holds another number of declarations than the manifest
            says, or it lacks too many of the live version's, which is final.
    """
    if DATABASE_NAME not in manifest.files:
        raise PublishError(f"The manifest does not list {DATABASE_NAME}")
    try:
        counts = database_counts(staging / DATABASE_NAME)
    except sqlite3.Error as error:
        raise PublishError(f"The received database cannot be read: {error}") from error
    received = counts["declarations"]
    claimed = manifest.counts.get("declarations")
    if claimed != received:
        raise PublishError(
            f"The database holds {received} declarations; its manifest says {claimed}"
        )
    if received == 0:
        raise PublishError("The received database holds no declarations")
    if live_database is None or force:
        return
    live = database_counts(live_database)
    for name, now, before in (
        ("declarations", received, live["declarations"]),
        ("descriptions", counts["described"], live["described"]),
    ):
        if now < before * (1 - max_shrink_fraction):
            raise PublishError(
                f"The database holds {now} {name} and the live version "
                f"{before}, a drop of more than {max_shrink_fraction:.0%}; "
                "publish --force accepts it",
                final=True,
            )


def _check_vector_search(indexes: SearchIndexes, database: Path) -> None:
    """Look one stored embedding up in the FAISS index, which must find it.

    Raises:
        PublishError: If the best match is not as close as the vector is to
            itself.
    """
    stored = _scalar(
        database,
        "SELECT informalization_embedding FROM declarations "
        f"WHERE {_EMBEDDED} ORDER BY id LIMIT 1",
    )
    if not isinstance(stored, bytes):
        return
    sample = list(struct.unpack(f"{len(stored) // 4}f", stored))
    # Probing every list, the stored vector scores its own norm against
    # itself, so the best score can only be lower if the index lost it.
    found = indexes.semantic_candidates(sample, 1)
    norm = math.sqrt(sum(value * value for value in sample))
    if not found or max(found.values()) < 0.999 * norm:
        raise PublishError("FAISS does not find a stored vector")


def _check_text_index(directory: Path, database: Path, declarations: int) -> None:
    """Load the text index and compare it with the database it must fit.

    Raises:
        PublishError: If it cannot be loaded, covers another number of
            declarations, or was built from other text.
    """
    try:
        text_index = TextIndex(directory / TEXT_INDEX_DIRNAME)
    except Exception as error:
        raise PublishError(f"The text index cannot be loaded: {error}") from error
    if len(text_index) != declarations:
        raise PublishError(
            f"The text index covers {len(text_index)} declarations, not {declarations}"
        )
    with closing(_connect(database)) as connection:
        fingerprint = declarations_fingerprint(connection.execute(_FINGERPRINT_ROWS))
    if text_index.fingerprint != fingerprint:
        raise PublishError("The text index was built for another database")


def _check_embedding_view(directory: Path, required: bool) -> int | None:
    """Load the additional embedding view, if the version has one.

    Returns:
        How many vectors it holds, or None without a view.

    Raises:
        PublishError: If it cannot be loaded, or is required and missing.
    """
    path = directory / EMBEDDING_VIEW_DIRNAME
    if not path.exists():
        if required:
            raise PublishError(
                "No additional embedding view was built; the publish run needs "
                "LEAN_EXPLORE_EMBEDDING_VIEW_MODEL in its environment"
            )
        return None
    try:
        view = EmbeddingView(path)
    except Exception as error:
        raise PublishError(f"The embedding view cannot be loaded: {error}") from error
    return len(view.vectors)


def check_indices(directory: Path, require_view: bool = False) -> Counts:
    """Check that a version's indices load, cover its database and answer.

    Args:
        directory: The version directory, with the database and the indices.
        require_view: Whether a version without an additional embedding view
            is refused.

    Returns:
        The number of vectors and of names indexed, and of the view's
        vectors when there is a view.

    Raises:
        PublishError: If an index is missing, cannot be loaded, is short, was
            built for another database, or does not find a stored vector.
    """
    database = directory / DATABASE_NAME
    declarations = database_counts(database)["declarations"]
    try:
        indexes = SearchIndexes(directory, faiss_nprobe=0)
        vectors = indexes.faiss_index.ntotal
        indexes._load_bm25()
        names = len(json.loads(indexes.bm25_ids_map_path.read_text()))
    except PublishError:
        raise
    except Exception as error:
        raise PublishError(f"An index cannot be loaded: {error}") from error
    expected = _scalar(database, f"SELECT count(*) FROM declarations WHERE {_EMBEDDED}")
    if vectors != expected or len(indexes.faiss_id_map) != expected:
        raise PublishError(f"FAISS holds {vectors} vectors, not {expected}")
    if names != declarations:
        raise PublishError(f"BM25 indexes {names} names, not every declaration")
    _check_vector_search(indexes, database)
    _check_text_index(directory, database, declarations)
    counts: Counts = {"vectors": vectors, "names": names}
    view = _check_embedding_view(directory, require_view)
    if view is not None:
        counts["view_vectors"] = view
    return counts
