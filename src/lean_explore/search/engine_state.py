"""What a search engine holds: its settings, state and lazily created clients.

The first of the modules SearchEngine is assembled from (engine_state,
engine_lifecycle, engine_tree, engine_styles, engine); each class adds a
group of methods to the one before.
"""

import asyncio
import logging
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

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
"""Worker threads for a tree search's CPU work (LEAN_EXPLORE_SEARCH_WORKERS)."""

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
        if _env_flag("LEAN_EXPLORE_FAST_NAME_SEARCH", False):
            self.indexes.fast_name_search = True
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
        self._workers: ThreadPoolExecutor | None = None
        self._lifecycle_lock = threading.Lock()
        """Guards the closed flag and what close() owns: the worker pool and
        the deciders. Held for an instant, never while working."""
        self._closed = False
        self._closing: Future | None = None
        """Done when the one shutdown, started by the first close(), is."""
        self._worker_local = threading.local()

    @property
    def embedding_client(self) -> "EmbeddingClient":
        """Lazily create the embedding client to avoid loading torch at import time."""
        if self._embedding_client is None:
            from lean_explore.util import EmbeddingClient

            self._embedding_client = EmbeddingClient(
                model_name=self._embedding_model_name,
                max_length=EMBEDDING_MAX_LENGTH,
            )
        return self._embedding_client

    @property
    def reranker_client(self) -> "RerankerClient":
        """Lazily create the reranker client to avoid loading torch at import time."""
        if self._reranker_client is None:
            from lean_explore.util import RerankerClient

            self._reranker_client = RerankerClient(
                model_name=self._reranker_model_name,
                max_length=RERANKER_MAX_LENGTH,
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

    async def _load_declarations(self, ids: list[int]) -> dict[int, Declaration]:
        """Load declarations by id, keyed by id; missing ids are omitted."""
        async with AsyncSession(self.engine) as session:
            result = await session.execute(
                select(Declaration).where(Declaration.id.in_(ids))
            )
            return {d.id: d for d in result.scalars().all()}
