"""What a search engine holds: its settings, state and lazily created clients.

The first of the modules SearchEngine is assembled from (engine_state,
engine_lifecycle, engine_tree, engine_styles, engine); each class adds a
group of methods to the one before.
"""

import asyncio
import logging
import os
import threading
import traceback
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from sqlalchemy import (
    ColumnElement,
    Engine,
    Select,
    create_engine,
    make_url,
    select,
)
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.orm import Session

from lean_explore.models import Declaration, SearchResult
from lean_explore.search.deciders import Decider
from lean_explore.search.embedding_view import (
    EMBEDDING_VIEW_DIRNAME,
    EmbeddingView,
)
from lean_explore.search.indexes import SearchIndexes
from lean_explore.search.ranking import FusionSettings
from lean_explore.search.styles import (
    default_style_name,
    get_style,
)
from lean_explore.search.text_index import (
    TEXT_INDEX_DIRNAME,
    TextIndex,
)
from lean_explore.search.tree_ranker import TREE_MODEL_FILENAME, TreeModel

if TYPE_CHECKING:
    import faiss

    from lean_explore.util import EmbeddingClient, RerankerClient

logger = logging.getLogger("lean_explore.search.engine")

EMBEDDING_MAX_LENGTH = 512
RERANKER_MAX_LENGTH = 256
SEARCH_WORKERS = 4
"""Worker threads for a tree search's CPU work (LEAN_EXPLORE_SEARCH_WORKERS).

Few on purpose: this work holds Python's interpreter lock for much of its time,
and more threads only make each other wait."""

MAX_LEXICAL_WORKERS = 32
"""Most threads the tree styles' BM25 searches get without being asked for."""

T = TypeVar("T")


def _to_search_result(declaration: Declaration) -> SearchResult:
    """Convert a Declaration ORM object to a SearchResult."""
    return SearchResult(
        id=declaration.id,
        name=declaration.name,
        module=declaration.module,
        docstring=declaration.docstring,
        source_text=declaration.source_text,
        source_link=declaration.source_link,
        dependencies=declaration.dependencies,
        informalization=declaration.informalization,
    )


def _env_path(name: str) -> Path | None:
    """A path from an environment variable, or None when it is unset."""
    value = os.getenv(name)
    return Path(value).expanduser() if value and value.strip() else None


def _env_int(name: str) -> int | None:
    """A positive integer from an environment variable, or None when unset."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    if not value.strip().isdigit() or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _env_count(name: str) -> int | None:
    """A non-negative integer from an environment variable, or None when unset."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    if not value.strip().isdigit():
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _env_flag(name: str, default: bool) -> bool:
    """A switch from an environment variable; ``default`` when unset."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _query_dimension(client) -> int:
    """Embed one query with a client and return its width (blocking).

    Runs on a loop of its own in a short-lived thread, so it can be called
    from any thread, with or without a running loop.

    Raises:
        ValueError: If the client cannot embed a query.
    """
    outcome: dict = {}

    def embed() -> None:
        try:
            response = asyncio.run(client.embed(["size"], is_query=True))
            outcome["dimension"] = len(response.embeddings[0])
        except Exception as error:
            outcome["error"] = error

    thread = threading.Thread(target=embed, name="lean-explore-view-check")
    thread.start()
    thread.join()
    if "error" in outcome:
        error = outcome["error"]
        raise ValueError(
            f"the embedding view's model cannot embed a query: {type(error).__name__}"
        )
    return int(outcome["dimension"])


@dataclass
class PendingSearch:
    """A search stopped before its decision model (see SearchEngine.retrieve).

    It carries everything ``SearchEngine.decide`` needs to finish this one
    search: the style and the decision model were settled when it was made and
    are not looked up again.
    """

    query: str
    limit: int
    ranking: str
    """Name of the style that ran."""
    candidates: list[tuple[Declaration, float]] = field(default_factory=list)
    """Declarations and scores, best first: at least ``limit`` when there are
    that many, and the decision model's whole head."""
    decider: Decider | None = None
    """The decision model that finishes the search, if the style has one."""
    score_kind: str | None = None


GPU_FULL_MESSAGE = "The GPU is full: searching the embeddings on the CPU instead"


def _is_out_of_memory(error: RuntimeError) -> bool:
    """Whether a GPU had no memory left (torch's error, which it may wrap)."""
    return "out of memory" in str(error)


class EngineState:
    """The engine's settings and state, and its lazily created clients."""

    _embedding_client: "EmbeddingClient | None"
    _embedding_model_name: str
    _reranker_client: "RerankerClient | None"
    _reranker_model_name: str
    fusion: FusionSettings
    db_url: str
    engine: AsyncEngine
    data_directory: Path
    indexes: SearchIndexes

    def decider(self, name: str) -> Decider:
        """The decision model with this name (see SearchEngine.decider)."""
        raise NotImplementedError

    def _init_tree_paths(
        self,
        text_index_path: Path | None,
        tree_model_path: Path | None,
        embedding_view_path: Path | None,
        package_aliases: bool | None,
    ) -> None:
        """Settle where the tree styles' files are, and the search settings."""
        self.text_index_path = (
            text_index_path
            or _env_path("LEAN_EXPLORE_TEXT_INDEX")
            or self.data_directory / TEXT_INDEX_DIRNAME
        )
        self.tree_model_path = (
            tree_model_path
            or _env_path("LEAN_EXPLORE_TREE_MODEL")
            or self.data_directory / TREE_MODEL_FILENAME
        )
        self.embedding_view_path = (
            embedding_view_path
            or _env_path("LEAN_EXPLORE_EMBEDDING_VIEW")
            or self.data_directory / EMBEDDING_VIEW_DIRNAME
        )
        """An additional embedding view, read only by a tree model that uses
        its features."""
        self._embedding_view: EmbeddingView | None = None
        self._view_embedding_client: EmbeddingClient | None = None
        self._view_depth = _env_count("LEAN_EXPLORE_VIEW_DEPTH")
        """Overrides how many of the view's nearest declarations join the
        candidates; None uses what the tree model was trained with."""
        if package_aliases is None:
            package_aliases = _env_flag("LEAN_EXPLORE_PACKAGE_ALIASES", True)
        self.package_aliases = package_aliases
        """Whether package filters also match renamed packages' new names."""
        self._text_index_fingerprint: str | None = None
        self.tree_dense_depth = _env_int("LEAN_EXPLORE_TREE_DENSE_DEPTH")
        """Dense candidates for tree styles; None uses the search's faiss_k."""

    def _init_state(
        self, default_ranking: str | None, deciders: "dict[str, Decider] | None"
    ) -> None:
        """Start with nothing loaded, no worker and nothing closed."""
        self.default_ranking = (
            get_style(default_ranking).name if default_ranking else default_style_name()
        )
        self._text_index: TextIndex | None = None
        self._tree_model: TreeModel | None = None
        self._deciders: dict[str, Decider] = dict(deciders or {})
        self._fallback_warned: set[str] = set()
        self._text_index_problem: str | None = None
        self._text_index_checked = False
        self._tree_lock = threading.RLock()
        """Guards the text index check and the tree's loads; these block, so
        it is only taken off the event loop."""
        self._tree_loaded = False
        self._tree_load_problem: str | None = None
        self._worker_count = _env_int("LEAN_EXPLORE_SEARCH_WORKERS") or SEARCH_WORKERS
        self._lexical_worker_count = _env_int("LEAN_EXPLORE_LEXICAL_WORKERS") or min(
            MAX_LEXICAL_WORKERS, max(2, (os.cpu_count() or 1) // 4)
        )
        """Threads for BM25 searches, which work outside the interpreter lock."""
        self._pools: dict[str, ThreadPoolExecutor] = {}
        self._process: int | None = None
        """The process that has started them, once one has."""
        self._lifecycle_lock = threading.Lock()
        """Guards the closed flag and what close() owns: the worker pools
        and the deciders. Held for an instant, never while working."""
        self._closed = False
        self._closing: Future | None = None
        """Done when the one shutdown, started by the first close(), is."""
        self._worker_local = threading.local()
        self._client_lock = threading.Lock()
        """Held while a model client is created, so that it is created once."""
        self._owns_reranker = False
        self._own_embedding_clients: list[EmbeddingClient] = []
        """Those the engine created, and closes; a client it was given it leaves."""
        self._reading_engine = self._make_reading_engine()
        """Used by the single thread that reads declarations."""

    def _make_reading_engine(self) -> Engine | None:
        """A synchronous engine for a SQLite file; None for other databases.

        Made with the search engine, so that both understand a relative path
        in the same way, and connected only when it is used.
        """
        url = make_url(self.db_url)
        # Only its own engine sees a database in memory, which a URI may name.
        in_memory = (
            not url.database
            or ":memory:" in url.database
            or url.query.get("mode") == "memory"
            or url.query.get("vfs") == "memdb"
        )
        if url.get_backend_name() != "sqlite" or in_memory:
            return None
        return create_engine(url.set(drivername="sqlite"))

    def _refuse_in_a_fork(self) -> None:
        """Raise in a forked process, whose parent has kept the engine's threads.

        Takes no lock, as the parent may have held it when it was forked. An
        engine that has done nothing yet belongs to the process that uses it.
        """
        if self._process is None:
            self._process = os.getpid()
        elif self._process != os.getpid():
            raise RuntimeError(
                "The search engine was used before this process was forked, "
                "and its threads stayed behind; create it afterwards"
            )

    async def _loaded(self, name: str) -> Any:
        """The model client of this name, loaded in a worker if it is not yet.

        Loading takes seconds, for which the event loop must not stand still.
        """
        client = getattr(self, f"_{name}")
        if client is None:
            client = await self._in_pool(
                "lean-explore-search", self._worker_count, getattr, self, name
            )
        return client

    def _load_model(self, load: Callable[[], T]) -> T:
        """Load a model; when the GPU is full, without the vectors held there."""
        self._refuse_in_a_fork()
        if self._closed:
            raise RuntimeError("The search engine is closed")
        try:
            return load()
        except RuntimeError as error:
            if not _is_out_of_memory(error) or not self.indexes.release_gpu():
                raise
        logger.warning(GPU_FULL_MESSAGE)
        return load()

    async def _run_model(self, run: Callable[[], Awaitable[T]]) -> T:
        """Run a model; when the GPU is full, again without the vectors held there."""
        try:
            return await run()
        except RuntimeError as error:
            if not _is_out_of_memory(error):
                raise
            traceback.clear_frames(error.__traceback__)  # They hold memory too.
            problem = error
        if not await self._in_pool(
            "lean-explore-search", self._worker_count, self.indexes.release_gpu
        ):
            raise problem
        logger.warning(GPU_FULL_MESSAGE)
        return await run()

    def _load_embedding_client(self, **options: Any) -> "EmbeddingClient":
        """Load an embedding model that the engine closes when it is closed."""
        from lean_explore.util import EmbeddingClient

        client = self._load_model(lambda: EmbeddingClient(**options))
        with self._lifecycle_lock:
            if not self._closed:
                self._own_embedding_clients.append(client)
                return client
        client.close()  # The engine was closed while the model was loading.
        raise RuntimeError("The search engine is closed")

    @property
    def embedding_client(self) -> "EmbeddingClient":
        """Lazily create the embedding client to avoid loading torch at import time."""
        if self._embedding_client is None:
            self._refuse_in_a_fork()
            with self._client_lock:
                if self._embedding_client is None:
                    self._embedding_client = self._load_embedding_client(
                        model_name=self._embedding_model_name,
                        max_length=EMBEDDING_MAX_LENGTH,
                    )
        return self._embedding_client

    @property
    def reranker_client(self) -> "RerankerClient":
        """Lazily create the reranker client to avoid loading torch at import time."""
        if self._reranker_client is None:
            self._refuse_in_a_fork()
            with self._client_lock:
                if self._reranker_client is None:
                    from lean_explore.util import RerankerClient

                    self._owns_reranker = True  # And drops it when it is closed.
                    self._reranker_client = self._load_model(
                        lambda: RerankerClient(
                            model_name=self._reranker_model_name,
                            max_length=RERANKER_MAX_LENGTH,
                        )
                    )
        return self._reranker_client

    @property
    def faiss_informal_index(self) -> "faiss.Index":
        """Get the informalization FAISS index."""
        return self.indexes.faiss_index

    @property
    def faiss_informal_id_map(self) -> list[int]:
        """Get the informalization FAISS ID mapping."""
        return self.indexes.faiss_id_map

    async def _in_pool(
        self, name: str, size: int, function: Callable[..., T], *arguments
    ) -> T:
        """Run blocking work in the named thread pool (see engine_lifecycle)."""
        raise NotImplementedError

    async def _load_declarations(self, ids: list[int]) -> dict[int, Declaration]:
        """Load declarations by id, keyed by id; missing ids are omitted."""
        found = await self._find_declarations(Declaration.id.in_(ids))
        return {declaration.id: declaration for declaration in found}

    async def _find_declarations(
        self, condition: ColumnElement[bool]
    ) -> list[Declaration]:
        """Load the declarations that meet a condition."""
        query = select(Declaration).where(condition)
        if self._reading_engine is not None:
            return await self._in_pool(
                "lean-explore-database", 1, self._read_declarations, query
            )
        # A database that only the asynchronous engine can reach.
        async with AsyncSession(self.engine) as session:
            return list((await session.scalars(query)).all())

    def _read_declarations(
        self, query: Select[tuple[Declaration]]
    ) -> list[Declaration]:
        """Read declarations from the SQLite file, in the thread kept for it.

        One thread reads for all searches. Python's SQLite module gives up the
        interpreter lock for every value it reads, so many threads reading at
        once spend their time handing it round: 32 took a hundred times as
        long as one. An ordinary connection is used, as asynchronous ones
        belong to an event loop and each search of a server may bring its own.
        """
        with Session(self._reading_engine) as session:
            return list(session.scalars(query))
