"""Complete a received version in the staging directory.

The files a received manifest lists are copied into ``staging``, the files
the backend needs and the build does not make are carried over from the live
version, the descriptions are embedded, and the search indices are built.
Embeddings of the live version are reused only when its manifest says they
were made with the same model, so two models' vectors never share an index.
"""

import logging
import shutil
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from sqlalchemy.ext.asyncio import create_async_engine

from lean_explore.extract.daily.publisher.checks import PublishError
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    DATABASE_NAME,
    STAGING_DIRECTORY,
    EmbeddingRecord,
    Manifest,
    file_digest,
    read_manifest,
    read_only_uri,
)
from lean_explore.extract.embeddings import generate_embeddings
from lean_explore.extract.index import (
    build_bm25_indices,
    build_embedding_view,
    build_faiss_indices,
    build_text_index,
)
from lean_explore.extract.resolve import database_url_for
from lean_explore.util.descriptions import EMBEDDED_TEXT_VERSION

logger = logging.getLogger(__name__)


def stage_received(received: Path, root: Path, manifest: Manifest) -> Path:
    """Copy the files a received version lists into a fresh staging directory.

    A file in the received directory that the manifest does not list is not
    part of the version and is left there, and so is anything that is a
    link or is reached through one.

    Args:
        received: The directory the version was received in.
        root: The index root.
        manifest: The received manifest.

    Returns:
        The staging directory, named after the version.
    """
    staging = root / STAGING_DIRECTORY / manifest.version
    shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
    staging.mkdir(parents=True)
    inside = received.resolve()
    for relative in manifest.files:
        source = received / relative
        if source.is_symlink() or not source.is_file():
            continue
        if not source.resolve().is_relative_to(inside):
            continue
        (staging / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, staging / relative)
    return staging


def carry_forward(staging: Path, live: Path | None, names: Sequence[str]) -> None:
    """Copy the files a version inherits from the live version into it.

    Args:
        staging: The staged version directory.
        live: The live version's directory, if there is one.
        names: Paths, inside a version, of the files to carry forward. A
            file that the received version brought itself is kept.

    Raises:
        PublishError: If the live version lacks a file, or its copy differs.
    """
    for name in names:
        target = staging / name
        if target.is_file():
            continue
        source = None if live is None else live / name
        if source is None or not source.is_file():
            raise PublishError(
                f"carry_forward names {name}, which the live version does not have"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_digest(target) != file_digest(source):
            raise PublishError(f"{name} changed while it was carried forward")


def embedding_record(
    database: Path, settings: PublishSettings, text_version: int = 1
) -> EmbeddingRecord:
    """Describe the embeddings of a database, which must share one dimension.

    Args:
        database: The database.
        settings: Publish settings, which name the model.
        text_version: The ``EMBEDDED_TEXT_VERSION`` of the embedded texts. The
            first is safe where it is not known, as for an adopted version.

    Raises:
        PublishError: If the stored vectors have more than one length.
    """
    with closing(sqlite3.connect(read_only_uri(database), uri=True)) as connection:
        lengths = connection.execute(
            "SELECT DISTINCT length(informalization_embedding) FROM declarations "
            "WHERE informalization_embedding IS NOT NULL"
        ).fetchall()
    if len(lengths) > 1:
        raise PublishError("The stored embeddings have more than one dimension")
    return EmbeddingRecord(
        model=settings.resolved_embedding_model,
        max_seq_length=settings.embedding_max_seq_length,
        dimension=lengths[0][0] // 4 if lengths else None,
        text_version=text_version,
    )


def _recorded_embedding(live: Path) -> EmbeddingRecord | None:
    """Return what the live version records of its embeddings, if it does."""
    try:
        return read_manifest(live).details.get("embedding")
    except (OSError, ValueError):
        return None


def reusable_database(settings: PublishSettings, live: Path | None) -> Path | None:
    """Return the live database if its embeddings may be reused.

    They may when the settings allow reuse and the live version's manifest
    records the model and the longest text that this run embeds with.

    Args:
        settings: Publish settings.
        live: The live version's directory, if there is one.
    """
    if live is None or not settings.reuse_embeddings:
        return None
    recorded = _recorded_embedding(live)
    made_with = (recorded.model, recorded.max_seq_length) if recorded else None
    wanted = (settings.resolved_embedding_model, settings.embedding_max_seq_length)
    if made_with != wanted:
        logger.warning(
            "Embedding every description: the live version records the "
            "embedding model %r, not %r",
            recorded and recorded.model,
            wanted[0],
        )
        return None
    return live / DATABASE_NAME


async def embed_and_index(
    staging: Path, settings: PublishSettings, live: Path | None
) -> EmbeddingRecord:
    """Add embeddings to a staged database and build its search indices.

    The indices are those the extraction pipeline's index step builds: FAISS
    over the embeddings, BM25 over the names, the text index, and the
    additional embedding view when its environment variable asks for one. The
    view's vectors are reused for declarations whose text did not change.

    Args:
        staging: The staged version directory.
        settings: Publish settings.
        live: The live version's directory, whose embeddings are reused
            when they were made with the same model.

    Returns:
        The embedding model, longest text and dimension, for the manifest.

    Raises:
        PublishError: If the embeddings do not share one dimension.
    """
    reused = reusable_database(settings, live)
    recorded = _recorded_embedding(live) if live else None
    engine = create_async_engine(database_url_for(staging))
    try:
        await generate_embeddings(
            engine,
            model_name=settings.resolved_embedding_model,
            batch_size=settings.embedding_batch_size,
            max_seq_length=settings.embedding_max_seq_length,
            devices=settings.embedding_devices,
            cache_databases=[reused] if reused else [],
            cache_text_version=recorded.text_version if recorded else 1,
        )
        record = embedding_record(
            staging / DATABASE_NAME, settings, EMBEDDED_TEXT_VERSION
        )
        await build_faiss_indices(engine, output_directory=staging)
        await build_bm25_indices(engine, output_directory=staging)
        await build_text_index(engine, output_directory=staging)
        await build_embedding_view(
            engine, output_directory=staging, earlier=live if reused else None
        )
    finally:
        await engine.dispose()
    return record
