"""Generate embeddings for Lean declarations.

Reads declarations from the database and generates informalization embeddings
for semantic search. Embeddings from previous extraction databases are reused
first (keyed by the embedded text); only the misses are generated.

Only each declaration's id and informalization are read, and embeddings are
written in bulk as the float32 bytes the model produced. While one batch is
written, the next is being embedded, on every device given at once.

All embeddings in a database must have one size for the index to be built.
When they would not, the model's size decides, and embeddings of another size,
cached or stored by an earlier run, are generated again.
"""

import asyncio
import logging
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from sqlalchemy import LargeBinary, Table, bindparam, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from lean_explore.extract._cache import (
    chunked,
    discover_database_files,
    split_cache_hits,
)
from lean_explore.extract._embedding_cache import (
    EmbeddingCaches,
    load_embedding_caches,
)
from lean_explore.extract._stored_embeddings import (
    PendingRow,
    clear_unembeddable,
    rows_of_another_size,
    stored_sizes,
)
from lean_explore.extract._tasks import cancel_and_wait, finish_if_cancelled, supervise
from lean_explore.extract.progress import RateColumn, create_progress
from lean_explore.models import Declaration
from lean_explore.util import EmbeddingClient
from lean_explore.util.descriptions import embedded_text
from lean_explore.util.device import cuda_devices

__all__ = ["EmbeddingCaches", "RateColumn", "generate_embeddings"]

logger = logging.getLogger(__name__)

CACHE_WRITE_ROWS = 10_000
"""Cached embeddings written per transaction."""

_DECLARATIONS = cast(Table, Declaration.__table__)

_WRITE_EMBEDDING = (
    update(_DECLARATIONS)
    .where(_DECLARATIONS.c.id == bindparam("row_id"))
    .values(
        # Raw float32 bytes, the same as BinaryEmbedding stores, so that they
        # need not be turned into lists of floats and back.
        informalization_embedding=bindparam("embedding", type_=LargeBinary)
    )
)


class _Encoder(Protocol):
    """An embedding client that returns float32 arrays."""

    model_name: str

    async def embed_array(self, texts: list[str]) -> np.ndarray:
        """Embed texts as documents, one row per text."""
        ...

    async def embedding_dimension(self) -> int:
        """Return the number of values in each embedding."""
        ...

    def close(self) -> None:
        """Give back what the client holds, such as a model in GPU memory."""
        ...


# --- Reading and Writing ---


async def _rows_needing_embeddings(
    session: AsyncSession, limit: int | None
) -> list[PendingRow]:
    """Read the declarations that have an informalization but no embedding.

    Declarations whose informalization is empty are left out: they are never
    embedded.

    Args:
        session: Async database session
        limit: Maximum number of declarations to read (None for all)

    Returns:
        The id and text to embed of each declaration needing an embedding.
    """
    statement = select(_DECLARATIONS.c.id, _DECLARATIONS.c.informalization).where(
        _DECLARATIONS.c.informalization.isnot(None),
        _DECLARATIONS.c.informalization_embedding.is_(None),
    )
    if limit:
        statement = statement.limit(limit)
    result = await session.execute(statement)
    return [(row_id, embedded_text(text)) for row_id, text in result if text]


async def _write_embeddings(
    session: AsyncSession, embeddings: Iterable[tuple[int, bytes]]
) -> None:
    """Store embeddings, given as raw float32 bytes, in one transaction.

    Args:
        session: Async database session
        embeddings: Pairs of declaration id and embedding bytes.
    """
    parameters = [{"row_id": row_id, "embedding": data} for row_id, data in embeddings]
    if parameters:
        await session.execute(_WRITE_EMBEDDING, parameters)
    await session.commit()


def _as_bytes(vectors: np.ndarray) -> list[bytes]:
    """Encode each row of an array as float32 bytes in native byte order.

    This is the encoding BinaryEmbedding uses (``struct.pack("...f")``).
    """
    contiguous = np.ascontiguousarray(vectors, dtype=np.float32)
    return [row.tobytes() for row in contiguous]


CacheHit = tuple[PendingRow, bytes]
"""A declaration and the embedding found for its text in an earlier database."""


async def _write_cache_hits(session: AsyncSession, hits: list[CacheHit]) -> None:
    """Store the embeddings found in earlier databases, unchanged."""
    for batch in chunked(hits, CACHE_WRITE_ROWS):
        await _write_embeddings(session, ((row[0], data) for row, data in batch))


# --- Generation ---


def _resolve_devices(devices: Sequence[str]) -> list[str | None]:
    """Turn the requested devices into one entry per model to load.

    Args:
        devices: Device names, ``("all",)`` for every visible CUDA device, or
            nothing for one automatically selected device.

    Returns:
        Device names, where None lets the client choose (CUDA, MPS or CPU).
    """
    if not devices:
        return [None]
    if list(devices) == ["all"]:
        return list(cuda_devices()) or [None]
    return list(devices)


def _create_encoders(
    model_name: str,
    max_seq_length: int,
    embedding_server_url: str | None,
    devices: Sequence[str],
) -> list[_Encoder]:
    """Create a remote client, or one local client per device.

    Args:
        model_name: Name of the sentence transformer model for local generation.
        max_seq_length: Maximum sequence length for local tokenization.
        embedding_server_url: URL of a backend server to delegate to, if any.
        devices: Devices to load the model on (see ``_resolve_devices``).

    Returns:
        The clients to share the work between.
    """
    if embedding_server_url:
        from lean_explore.util.remote_embedding_client import RemoteEmbeddingClient

        return [RemoteEmbeddingClient(server_url=embedding_server_url)]
    return [
        EmbeddingClient(model_name=model_name, max_length=max_seq_length, device=device)
        for device in _resolve_devices(devices)
    ]


def _check_vectors(vectors: np.ndarray, count: int, dimension: int) -> None:
    """Raise unless there is one embedding of the model's size per text.

    A short or ragged reply, as from a faulty server, would otherwise leave
    declarations without embeddings, put embeddings on the wrong ones, or
    store embeddings of mixed sizes.
    """
    if vectors.shape != (count, dimension):
        raise ValueError(
            f"Expected {count} embeddings of {dimension} values, "
            f"got shape {vectors.shape}"
        )


async def _embed_and_write(
    session: AsyncSession,
    rows: list[PendingRow],
    encoders: list[_Encoder],
    batch_size: int,
    dimension: int,
    on_written: Callable[[int], None],
) -> None:
    """Embed rows on every encoder at once, writing each batch as it is done.

    Each encoder takes the next batch when it finishes one, so faster devices
    do more. Batches are written as they arrive and each is committed, so an
    interrupted run keeps what it wrote. The first failure stops everything,
    after the model calls already running have ended.
    """
    results: asyncio.Queue[tuple[list[int], np.ndarray] | None] = asyncio.Queue(
        maxsize=2 * len(encoders)
    )
    batches = chunked(rows, batch_size)

    async def produce(encoder: _Encoder) -> None:
        for batch in batches:
            call = encoder.embed_array([text for _, text in batch])
            vectors = await finish_if_cancelled(call)
            _check_vectors(vectors, len(batch), dimension)
            await results.put(([row_id for row_id, _ in batch], vectors))

    producers = [asyncio.ensure_future(produce(encoder)) for encoder in encoders]

    async def finish() -> None:
        await asyncio.gather(*producers)
        await results.put(None)

    async def consume() -> None:
        while (item := await results.get()) is not None:
            ids, vectors = item
            await _write_embeddings(session, zip(ids, _as_bytes(vectors)))
            on_written(len(ids))

    tasks = [*producers, asyncio.ensure_future(finish())]
    tasks.append(asyncio.ensure_future(consume()))
    try:
        await supervise(tasks)
    finally:
        await cancel_and_wait(tasks)


async def _generate(
    session: AsyncSession,
    rows: list[PendingRow],
    encoders: list[_Encoder],
    batch_size: int,
    dimension: int,
) -> None:
    """Generate and store embeddings with a progress bar.

    Args:
        session: Async database session
        rows: Declarations still needing embeddings
        encoders: Clients to share the work between
        batch_size: Number of declarations per embedding request
        dimension: Number of values in each of the model's embeddings
    """
    rate_column = RateColumn(window_seconds=60)
    with create_progress(rate_column) as progress:
        task = progress.add_task("Generating embeddings", total=len(rows))

        def on_written(count: int) -> None:
            rate_column.add_count(count)
            progress.update(task, advance=count)

        await _embed_and_write(
            session, rows, encoders, batch_size, dimension, on_written
        )


def _check_settings(
    embedding_server_url: str | None, devices: Sequence[str], batch_size: int
) -> None:
    """Raise ValueError for settings that cannot be used together or at all."""
    if embedding_server_url and devices:
        raise ValueError(
            "Embedding devices cannot be chosen when a server does the embedding."
        )
    if batch_size < 1:
        raise ValueError(f"The batch size must be at least 1, not {batch_size}")


async def _store_usable_cache_hits(
    session: AsyncSession,
    hits: list[CacheHit],
    remaining: list[PendingRow],
    encoder: _Encoder,
    limit: int | None,
) -> tuple[list[PendingRow], int]:
    """Store the cache hits of the model's size; return what must be generated.

    Args:
        session: Async database session
        hits: Embeddings found in the cache.
        remaining: Declarations without an embedding in the cache.
        encoder: A client for the model, asked for its embedding size.
        limit: Maximum number of declarations to embed (None for all).

    Returns:
        The declarations to embed, which include those whose cached or stored
        embedding is of another size, and the model's embedding size.

    Raises:
        ValueError: If the model reports no size, or the embeddings to
            generate again would exceed the limit.
    """
    dimension = await finish_if_cancelled(encoder.embedding_dimension())
    if dimension < 1:
        raise ValueError(f"The model reports embeddings of {dimension} values")
    size = 4 * dimension  # float32 values
    usable = [hit for hit in hits if len(hit[1]) == size]
    resized = [row for row, data in hits if len(data) != size]
    resized += await rows_of_another_size(session, size)
    if limit and len(remaining) + len(resized) > limit:
        raise ValueError(
            f"{len(resized)} embeddings are not of the model's size and must be "
            f"generated again, which exceeds the limit of {limit}; run without one"
        )
    if resized:
        logger.warning(
            "%d embeddings are not of the model's size (%d values) "
            "and will be generated again",
            len(resized),
            dimension,
        )
    await clear_unembeddable(session, size)
    await _write_cache_hits(session, usable)
    logger.info("Applied %d embeddings from the cache", len(usable))
    return [*remaining, *resized], dimension


async def _find_rows(
    session: AsyncSession, limit: int | None, caches: EmbeddingCaches
) -> tuple[list[CacheHit], list[PendingRow]]:
    """Read the declarations to embed and look each up in the cache.

    Args:
        session: Async database session
        limit: Maximum number of declarations to read (None for all)
        caches: The embeddings found in earlier databases.

    Returns:
        The embeddings found in the cache, and the declarations without one.
    """
    rows = await _rows_needing_embeddings(session, limit)
    hits, remaining = split_cache_hits(rows, caches.by_text, key=lambda row: row[1])
    logger.info(
        "Found %d declarations needing embeddings, %d of them in the cache",
        len(rows),
        len(hits),
    )
    return hits, remaining


async def _sizes_agree(session: AsyncSession, hits: list[CacheHit]) -> bool:
    """Whether cached and stored embeddings are float32 values of one size."""
    sizes = {len(data) for _, data in hits} | await stored_sizes(session)
    return len(sizes) <= 1 and all(size > 0 and size % 4 == 0 for size in sizes)


async def _embed_rows(
    session: AsyncSession,
    hits: list[CacheHit],
    remaining: list[PendingRow],
    encoders: list[_Encoder],
    batch_size: int,
    limit: int | None,
) -> None:
    """Store the usable cache hits, then generate the other embeddings.

    Args:
        session: Async database session
        hits: Embeddings found in the cache.
        remaining: Declarations without an embedding in the cache.
        encoders: Clients to share the work between.
        batch_size: Number of declarations per embedding request
        limit: Maximum number of declarations to embed (None for all).

    Raises:
        ValueError: If the model reports no size or returns the wrong number
            or size of embeddings, or the embeddings to generate again would
            exceed the limit.
    """
    remaining, dimension = await _store_usable_cache_hits(
        session, hits, remaining, encoders[0], limit
    )
    logger.info(
        "Generating %d embeddings with %s on %d device(s)",
        len(remaining),
        encoders[0].model_name,
        len(encoders),
    )
    if remaining:
        await _generate(session, remaining, encoders, batch_size, dimension)
    logger.info("Generated %d new embeddings", len(remaining))


async def generate_embeddings(
    engine: AsyncEngine,
    model_name: str,
    batch_size: int = 128,
    limit: int | None = None,
    max_seq_length: int = 512,
    embedding_server_url: str | None = None,
    devices: Sequence[str] = (),
    cache_databases: Sequence[Path] | None = None,
    cache_text_version: int = 1,
) -> None:
    """Generate embeddings for all declarations.

    Args:
        engine: Async database engine
        model_name: Name of the sentence transformer model to use
        batch_size: Number of declarations to process in each batch (default 250)
        limit: Maximum number of declarations to process (None for all)
        max_seq_length: Maximum sequence length for tokenization (default 512).
            Lower values reduce memory usage but may truncate long texts.
        embedding_server_url: URL of a running backend server to delegate
            embedding generation to. When set, uses RemoteEmbeddingClient
            instead of loading the model locally, avoiding GPU memory
            conflicts with a co-located backend process.
        devices: Devices to load the model on, each taking batches in turn:
            names such as ``"cuda:0"``, or ``("all",)`` for every visible CUDA
            device. By default one device is selected automatically.
        cache_databases: The databases to copy embeddings of the same text
            from, in place of every database found under the data and cache
            directories. Empty copies none.
        cache_text_version: The ``EMBEDDED_TEXT_VERSION`` that their embeddings
            were made with. With an earlier one, or where it is not known,
            descriptions with lists are embedded again.

    Raises:
        ValueError: If the settings are invalid, the model reports no size or
            returns the wrong number or size of embeddings, or embeddings of
            another size would have to be generated beyond ``limit``.
    """
    _check_settings(embedding_server_url, devices, batch_size)
    logger.info("Discovering existing databases for embedding cache...")
    if cache_databases is None:
        cache_databases = discover_database_files()
    caches = load_embedding_caches(list(cache_databases), cache_text_version)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        hits, remaining = await _find_rows(session, limit, caches)
        sizes_agree = await _sizes_agree(session, hits)
        if not remaining and sizes_agree:
            # Nothing to generate, and the sizes agree: no model is needed.
            await _write_cache_hits(session, hits)
            logger.info("No embeddings to generate")
            return

        encoders = _create_encoders(
            model_name, max_seq_length, embedding_server_url, devices
        )
        try:
            await _embed_rows(session, hits, remaining, encoders, batch_size, limit)
        finally:
            for encoder in encoders:  # What runs next may need the memory.
                encoder.close()
