"""Publish a received version on the serving server: embed, index, switch.

One run looks at the incoming directory. If it holds a complete version that
is not yet published, the run copies it into ``staging``, checks every file
against the manifest, reuses the embedding of every description the live
version already embedded, embeds the rest, builds the search indices, checks
them, and makes the version live by moving it into ``versions`` and
switching the ``current`` link. It then runs the switch command, which makes
the backend load ``current``, and waits for the health URL. If either fails,
``current`` goes back to the version that was live and the switch command
runs again.
"""

import json
import logging
import math
import shutil
import sqlite3
import struct
import subprocess
import time
import urllib.request
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import create_async_engine

from lean_explore.extract.daily.manifest import (
    Manifest,
    read_manifest,
    verify_files,
    write_manifest,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.snapshot import database_counts, read_only_uri
from lean_explore.extract.daily.versions import (
    STAGING_DIRECTORY,
    Switch,
    current_version,
    previous_version,
    prune,
    publish,
    undo_publish,
    version_directory,
)
from lean_explore.extract.embeddings import generate_embeddings
from lean_explore.extract.index import (
    build_bm25_indices,
    build_embedding_view,
    build_faiss_indices,
    build_text_index,
)
from lean_explore.extract.lock import run_lock
from lean_explore.extract.resolve import database_url_for
from lean_explore.extract.update import TEXT_INDEX
from lean_explore.search.indexes import SearchIndexes

logger = logging.getLogger(__name__)

DATABASE_NAME = "lean_explore.db"
"""File name of a version's database."""

FAILED_DIRECTORY = "failed"
"""Directory of the index root that marks versions whose publication failed."""

SWITCH_TIMEOUT_SECONDS = 300
"""Longest the switch command may run."""

_EMBEDDED = "informalization_embedding IS NOT NULL"


class PublishError(RuntimeError):
    """A received version could not be published."""


@dataclass(frozen=True)
class PublishOptions:
    """How one publish run behaves.

    Attributes:
        retry: Publish a version whose publication failed before.
        health_check: Called with the health URL and timeout after a switch;
            defaults to polling the URL.
    """

    retry: bool = False
    health_check: Callable[[str, int], None] | None = None


@dataclass
class PublishResult:
    """What a publish run did.

    Attributes:
        status: ``nothing`` or ``published``.
        version: The version received, if any.
        switch: The switch made, if any.
        counts: Counts recorded in the published manifest.
    """

    status: str
    version: str | None = None
    switch: Switch | None = None
    counts: dict[str, int] | None = None


def stage_received(incoming: Path, root: Path, manifest: Manifest) -> Path:
    """Copy the files a received version lists into a fresh staging directory.

    The incoming copy stays, as the basis of the next transfer. A file in
    the incoming directory that the manifest does not list is not part of
    the version and is left there.

    Args:
        incoming: The directory the version was received in.
        root: The index root.
        manifest: The received manifest.

    Returns:
        The staging directory, named after the version.
    """
    staging = root / STAGING_DIRECTORY / manifest.version
    shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
    staging.mkdir(parents=True)
    for relative in manifest.files:
        source = incoming / relative
        if source.is_file():
            (staging / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, staging / relative)
    return staging


def _scalar(database: Path, query: str) -> object:
    """Return the first value of the first row of a query, or None."""
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        row = connection.execute(query).fetchone()
    return None if row is None else row[0]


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


def check_indices(directory: Path) -> dict[str, int]:
    """Check that a version's indices cover its database and answer a query.

    Args:
        directory: The version directory, with the database and the indices.

    Returns:
        The number of vectors and of names indexed.

    Raises:
        PublishError: If an index is missing, short or does not find a
            stored vector.
    """
    database = directory / DATABASE_NAME
    try:
        indexes = SearchIndexes(directory, faiss_nprobe=0)
    except FileNotFoundError as error:
        raise PublishError(f"An index was not built: {error}") from error
    if not (directory / TEXT_INDEX).is_dir():
        raise PublishError("The text index was not built")
    expected = _scalar(database, f"SELECT count(*) FROM declarations WHERE {_EMBEDDED}")
    if indexes.faiss_index.ntotal != expected or len(indexes.faiss_id_map) != expected:
        raise PublishError(
            f"FAISS holds {indexes.faiss_index.ntotal} vectors, not {expected}"
        )
    names = len(json.loads(indexes.bm25_ids_map_path.read_text()))
    if names != database_counts(database)["declarations"]:
        raise PublishError(f"BM25 indexes {names} names, not every declaration")
    _check_vector_search(indexes, database)
    return {"vectors": indexes.faiss_index.ntotal, "names": names}


async def embed_and_index(
    staging: Path, settings: PublishSettings, live_database: Path | None
) -> None:
    """Add embeddings to a staged database and build its search indices.

    The indices are those the extraction pipeline's index step builds: FAISS
    over the embeddings, BM25 over the names, the text index, and the
    additional embedding view when its environment variable asks for one.

    Args:
        staging: The staged version directory.
        settings: Publish settings.
        live_database: The live version's database, whose embeddings are
            reused, or None to embed every description.
    """
    engine = create_async_engine(database_url_for(staging))
    try:
        await generate_embeddings(
            engine,
            model_name=settings.resolved_embedding_model,
            batch_size=settings.embedding_batch_size,
            max_seq_length=settings.embedding_max_seq_length,
            devices=settings.embedding_devices,
            cache_databases=[live_database] if live_database else [],
        )
        await build_faiss_indices(engine, output_directory=staging)
        await build_bm25_indices(engine, output_directory=staging)
        await build_text_index(engine, output_directory=staging)
        await build_embedding_view(engine, output_directory=staging)
    finally:
        await engine.dispose()


def wait_until_healthy(url: str, timeout_seconds: int) -> None:
    """Poll a URL until it answers 200.

    Args:
        url: The health URL.
        timeout_seconds: How long to keep trying.

    Raises:
        PublishError: If it does not answer 200 within the timeout.
    """
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                if response.status == 200:
                    return
        except Exception as error:  # Any failure means not ready yet.
            last_error = error
        time.sleep(5)
    raise PublishError(f"{url} did not answer within {timeout_seconds} s: {last_error}")


def run_switch_command(command: list[str] | None) -> None:
    """Make the backend load the ``current`` version.

    Args:
        command: The command, as an argument list, or None.

    Raises:
        PublishError: If the command fails.
    """
    if not command:
        logger.warning(
            "No switch command is set; the backend loads the new version "
            "when it next restarts"
        )
        return
    try:
        subprocess.run(command, check=True, timeout=SWITCH_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError) as error:
        raise PublishError(f"Switch command failed: {error}") from error


def switch_or_roll_back(
    settings: PublishSettings, staging: Path, options: PublishOptions
) -> Switch:
    """Make a staged version live, and go back if the backend does not serve it.

    Args:
        settings: Publish settings.
        staging: The completed version directory.
        options: Run options.

    Returns:
        The switch that was made.

    Raises:
        PublishError: After going back, if the backend failed on the new
            version.
    """
    root = settings.index_root
    previous = previous_version(root)
    switch = publish(root, staging)
    try:
        run_switch_command(settings.switch_command)
        if settings.health_url:
            check = options.health_check or wait_until_healthy
            check(settings.health_url, settings.health_timeout_seconds)
    except PublishError as error:
        undo_publish(root, switch, previous)
        if switch.before is not None:
            run_switch_command(settings.switch_command)
        raise PublishError(f"Rolled back to {switch.before}: {error}") from error
    return switch


def failure_marker(root: Path, version: str) -> Path:
    """Return the file that marks a version whose publication failed."""
    return root / FAILED_DIRECTORY / version


def _received_version(settings: PublishSettings, retry: bool) -> Manifest | None:
    """Return the manifest of a received version that still needs publishing."""
    root = settings.index_root
    try:
        manifest = read_manifest(settings.incoming)
    except FileNotFoundError:
        return None
    if version_directory(root, manifest.version).exists():
        return None
    marker = failure_marker(root, manifest.version)
    if marker.exists() and not retry:
        logger.info(
            "Version %s failed before; publish --retry to try again", manifest.version
        )
        return None
    return manifest


async def _publish_received(
    settings: PublishSettings, options: PublishOptions, manifest: Manifest
) -> PublishResult:
    """Stage, verify, embed, index and switch to one received version."""
    root = settings.index_root
    live = current_version(root)
    live_database = None
    if live is not None and settings.reuse_embeddings:
        live_database = version_directory(root, live) / DATABASE_NAME
    # The staged copy is what gets verified, so a transfer that starts while
    # it is being copied makes the checksums fail instead of mixing versions.
    staging = stage_received(settings.incoming, root, manifest)
    problems = verify_files(staging, manifest)
    if problems:
        raise PublishError(
            f"Version {manifest.version} is damaged: {'; '.join(problems)}"
        )
    await embed_and_index(staging, settings, live_database)
    manifest.counts.update(check_indices(staging))
    manifest.stage = "published"
    write_manifest(staging, manifest)
    switch = switch_or_roll_back(settings, staging, options)
    prune(root, settings.keep_versions)
    return PublishResult("published", manifest.version, switch, manifest.counts)


async def run_publish(
    settings: PublishSettings, options: PublishOptions
) -> PublishResult:
    """Run the publish stage once.

    A version whose publication failed is marked and left alone by later
    runs until one is started with ``retry``, so a timer does not repeat the
    same failure.

    Args:
        settings: Publish settings.
        options: Run options.

    Returns:
        What the run did.

    Raises:
        ExtractionBusyError: If another publish run is in progress.
        ValueError: If the received manifest is malformed.
        PublishError: If the received files do not match their manifest, the
            indices fail their check, or the backend fails on the new version.
    """
    root = settings.index_root
    with run_lock(root, "index publish"):
        manifest = _received_version(settings, options.retry)
        if manifest is None:
            return PublishResult("nothing")
        try:
            return await _publish_received(settings, options, manifest)
        except Exception as error:
            marker = failure_marker(root, manifest.version)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(f"{error}\n", encoding="utf-8")
            raise
