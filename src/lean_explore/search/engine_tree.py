"""The files the tree styles read: loading and checking them."""

import json
import logging
from typing import TYPE_CHECKING

from sqlalchemy import create_engine, select
from sqlalchemy.engine import make_url

from lean_explore.models import Declaration
from lean_explore.search import generations
from lean_explore.search.embedding_view import (
    EmbeddingView,
)
from lean_explore.search.text_index import (
    FORMAT_VERSION,
    TextIndex,
    declarations_fingerprint,
)
from lean_explore.search.tree_ranker import TreeModel

if TYPE_CHECKING:
    from lean_explore.util import EmbeddingClient
from lean_explore.search.engine_lifecycle import Lifecycle
from lean_explore.search.engine_state import (
    _query_dimension,
)

logger = logging.getLogger("lean_explore.search.engine")


class TreeFiles(Lifecycle):
    """The text index, tree model and embedding view of an engine."""

    @property
    def text_index(self) -> TextIndex:
        """The text index, loaded on first use (see SearchEngine.text_index)."""
        raise NotImplementedError

    @property
    def tree_model(self) -> TreeModel:
        """The tree ranker's model, loaded on first use."""
        if self._tree_model is None:
            with self._tree_lock:
                if self._tree_model is None:
                    self._tree_model = TreeModel(self.tree_model_path)
        return self._tree_model

    @property
    def tree_uses_view(self) -> bool:
        """Whether the loaded tree model reads the additional embedding view."""
        return self._tree_model is not None and self._tree_model.uses_view

    @property
    def view_depth(self) -> int:
        """How many of the view's nearest declarations join the candidates.

        The depth the tree model was trained with, unless
        LEAN_EXPLORE_VIEW_DEPTH overrides it; 0 for a model without a view.
        """
        model = self._tree_model
        if model is None or model.view is None:
            return 0
        if self._view_depth is not None:
            return self._view_depth
        return model.view.retrieval_depth

    @property
    def embedding_view(self) -> EmbeddingView:
        """The additional embedding view, loaded on first use."""
        if self._embedding_view is None:
            with self._tree_lock:
                if self._embedding_view is None:
                    self._embedding_view = EmbeddingView(self.embedding_view_path)
        return self._embedding_view

    @property
    def view_embedding_client(self) -> "EmbeddingClient | None":
        """The client embedding queries for the view.

        None when the view was built with the engine's own embedding model,
        whose query vector then serves both. Another model is loaded on first
        use, in half precision on a GPU.
        """
        view = self.embedding_view
        if view.model == self._embedding_model_name:
            return None
        if self._view_embedding_client is None:
            with self._tree_lock:
                if self._view_embedding_client is None:
                    from lean_explore.util import EmbeddingClient

                    self._view_embedding_client = EmbeddingClient(
                        model_name=view.model,
                        max_length=view.max_length,
                        half_precision=True,
                    )
        return self._view_embedding_client

    def _database_fingerprint(self) -> str:
        """The fingerprint of the database's declarations (see text_index).

        Reads every declaration's text, a page at a time: a few seconds for
        400,000 declarations. Blocking, so never called on the event loop.
        """
        url = make_url(self.db_url)
        sync_engine = create_engine(url.set(drivername=url.get_backend_name()))
        try:
            with sync_engine.connect() as connection:
                rows = connection.execution_options(yield_per=2000).execute(
                    select(
                        Declaration.id,
                        Declaration.name,
                        Declaration.module,
                        Declaration.docstring,
                        Declaration.source_text,
                        Declaration.informalization,
                        Declaration.dependencies,
                    ).order_by(Declaration.id)
                )
                return declarations_fingerprint(
                    (row[0], row[1] or "", *row[2:]) for row in rows
                )
        finally:
            sync_engine.dispose()

    def _check_text_index(self) -> str | None:
        """Why the text index does not fit the database, or None if it does.

        The text index records a digest of everything it was built from. It
        is compared with the database's once per engine. The first call
        blocks for seconds, so on the event loop it is only ever made after a
        worker has done it (see _runnable_style); later calls read the
        answer without taking the lock.
        """
        if self._text_index_checked:
            return self._text_index_problem
        with self._tree_lock:
            if not self._text_index_checked:
                try:
                    files = generations.current(self.text_index_path)
                    meta = json.loads((files / "meta.json").read_text())
                    self._text_index_fingerprint = meta.get("declarations_fingerprint")
                    if meta.get("format") != FORMAT_VERSION:
                        self._text_index_problem = (
                            f"the text index at {self.text_index_path} has format "
                            f"{meta.get('format')}; this version reads format "
                            f"{FORMAT_VERSION} (rebuild the index)"
                        )
                    elif (
                        meta.get("declarations_fingerprint")
                        != self._database_fingerprint()
                    ):
                        self._text_index_problem = (
                            f"the text index at {self.text_index_path} was built "
                            "for another database"
                        )
                except Exception as error:
                    self._text_index_problem = (
                        f"the text index at {self.text_index_path} cannot be "
                        f"checked against the database: {type(error).__name__}"
                    )
                self._text_index_checked = True
            return self._text_index_problem

    def _load_tree(self) -> str | None:
        """Load what tree styles read, once; why it cannot be loaded, or None.

        A failure is remembered, so the styles stay unavailable rather than
        failing again on every search.
        """
        with self._tree_lock:
            if not self._tree_loaded and self._tree_load_problem is None:
                try:
                    text_index = self.text_index
                    if (
                        self._text_index_fingerprint is not None
                        and text_index.fingerprint != self._text_index_fingerprint
                    ):  # Republished between the check and the load.
                        raise ValueError(
                            f"the text index at {self.text_index_path} was "
                            "replaced while it was being loaded"
                        )
                    model = self.tree_model
                    self.indexes.semantic_vectors([])
                    if model.uses_view:
                        self._load_embedding_view()
                        self.embedding_view.use_gpu()
                    self.indexes.use_gpu()
                    self._tree_loaded = True
                except Exception as error:
                    self._tree_load_problem = (
                        "the tree ranker's files cannot be loaded: "
                        f"{type(error).__name__}: {error}"
                    )
                    logger.warning("Tree styles disabled: %s", self._tree_load_problem)
            return self._tree_load_problem

    def _load_embedding_view(self) -> None:
        """Load the view a tree model needs and its query model, and check them.

        The view must be the one the model was trained with (same text, same
        embedding model, same width), cover the text index's declarations, and
        match the width of the query embeddings. Checked here, when the tree's
        files load, so a view that does not fit makes the tree styles
        unavailable instead of failing searches.

        Raises:
            ValueError: If the view does not fit the model, the text index or
                the query embeddings.
        """
        expected = self.tree_model.view
        assert expected is not None  # TreeModel refuses a model without one.
        view = self.embedding_view
        where = f"the embedding view at {self.embedding_view_path}"
        if (view.view, view.model) != (expected.view, expected.model):
            raise ValueError(
                f"{where} is the {view.view!r} view of {view.model}; the tree "
                f"model was trained with the {expected.view!r} view of "
                f"{expected.model}"
            )
        if view.dimension != expected.dimension:
            raise ValueError(
                f"{where} has {view.dimension} dimensions; the tree model was "
                f"trained with {expected.dimension}"
            )
        text_index = self.text_index
        if len(view) != len(text_index) or (view.fingerprint != text_index.fingerprint):
            raise ValueError(f"{where} was built for another database")
        client = self.view_embedding_client
        if client is None:  # Queries reuse the engine's embedding.
            query_dimension = int(self.indexes.semantic_vectors([]).shape[1])
        else:
            query_dimension = _query_dimension(client)
        if query_dimension != view.dimension:
            raise ValueError(
                f"{where} has {view.dimension} dimensions, but queries are "
                f"embedded in {query_dimension}"
            )
