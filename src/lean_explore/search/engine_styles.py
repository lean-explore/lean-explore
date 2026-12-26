"""Which style a search runs, and its decision stage."""

import importlib.util
import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from lean_explore.search.deciders import Decider
from lean_explore.search.stages import (
    Ranked,
)
from lean_explore.search.styles import (
    FALLBACK,
    SearchStyle,
    SearchStyleError,
    get_style,
)
from lean_explore.search.trace import current_search_trace

if TYPE_CHECKING:
    pass
from lean_explore.search.engine_tree import TreeFiles

logger = logging.getLogger("lean_explore.search.engine")


class StyleResolution(TreeFiles):
    """Resolving, loading and finishing search styles."""

    def unavailable(self, style: SearchStyle) -> str | None:
        """Why a style cannot run here, or None if it can.

        Files are checked without loading them (a load can take seconds and
        must not happen in a process that forks). A load that has failed is
        reported from then on.
        """
        if style.first_stage == "tree":
            if not self.text_index_path.exists():
                return f"no text index at {self.text_index_path}"
            if not self.tree_model_path.exists():
                return f"no tree model at {self.tree_model_path}"
            if importlib.util.find_spec("lightgbm") is None:
                return "LightGBM is not installed (pip install 'lean-explore[tree]')"
            if problem := self._check_text_index():
                return problem
            if self._tree_load_problem:
                return self._tree_load_problem
        if style.decider:
            return self.decider(style.decider).available()
        return None

    def resolve_style(self, ranking: str | None = None) -> SearchStyle:
        """The style a search runs.

        A style the caller names must be able to run. The default style falls
        back, with a logged warning, to the nearest style that can: tree+jev
        to tree, tree to reranker.

        Args:
            ranking: The requested style, or None for the default.

        Returns:
            The style to run.

        Raises:
            SearchStyleError: If the requested style is unknown or cannot run.
        """
        if ranking is not None and ranking.strip():
            style = get_style(ranking)
            reason = self.unavailable(style)
            if reason:
                raise SearchStyleError(
                    f"Search style {style.name!r} cannot run: {reason}"
                )
            return style
        style = get_style(self.default_ranking)
        while reason := self.unavailable(style):
            fallback = FALLBACK.get(style.name)
            if fallback is None:
                raise SearchStyleError(
                    f"Search style {style.name!r} cannot run: {reason}"
                )
            if style.name not in self._fallback_warned:
                logger.warning(
                    "Default search style %s cannot run (%s); using %s",
                    style.name,
                    reason,
                    fallback,
                )
                self._fallback_warned.add(style.name)
            style = get_style(fallback)
        return style

    def preload(self, ranking: str | None = None) -> SearchStyle:
        """Load what a style needs now rather than on its first search.

        Args:
            ranking: The style, or None for the default.

        Returns:
            The style that will run.

        Raises:
            SearchStyleError: If the requested style is unknown or cannot run.
        """
        self._refuse_in_a_fork()
        style = self._resolve_and_load(ranking)
        _ = self.embedding_client
        _ = self.indexes.faiss_index
        self.indexes.name_candidates("warm up", 1)
        if style.first_stage == "tree" and self.tree_uses_view:
            _ = self.view_embedding_client
            if self.view_depth > 0:  # Copies the vectors into memory once.
                view = self.embedding_view
                view.nearest(np.zeros(view.dimension, dtype=np.float32), 1)
        if style.reranker:
            _ = self.reranker_client
        if style.first_stage == "tree":
            self.indexes.use_gpu()  # Last: the models need the memory more.
        return style

    def _resolve_and_load(self, ranking: str | None) -> SearchStyle:
        """Resolve a style and load the tree's files if it needs them (blocking)."""
        style = self.resolve_style(ranking)
        while style.first_stage == "tree" and self._load_tree():
            style = self.resolve_style(ranking)  # Falls back, or raises.
        return style

    async def _runnable_style(self, ranking: str | None) -> SearchStyle:
        """The style a search runs, with its files loaded.

        Checking the text index against the database and loading the tree's
        files block for seconds and are guarded by a lock. Until they are
        done, a search that may run a tree style resolves its style in a
        worker thread, where waiting for another search's load is harmless;
        the event loop never checks, loads or takes that lock. A failure
        makes the style unavailable: a requested style raises and the
        default falls back, as in resolve_style.
        """
        name = ranking if ranking is not None and ranking.strip() else None
        try:
            wanted = get_style(name or self.default_ranking)
        except SearchStyleError:
            wanted = None  # resolve_style raises the error below.
        if wanted is not None and wanted.first_stage == "tree":
            if not self._tree_loaded:
                return await self._in_worker(self._resolve_and_load, ranking)
        return self.resolve_style(ranking)

    async def _decide(
        self, decider: Decider, query: str, ranked: Ranked
    ) -> tuple[Ranked, dict[int, float]]:
        """Let the decider reorder the first results; keep the order otherwise.

        A decider must not fail a search: whatever it raises or returns, short
        of cancellation, the search keeps the order it had.

        Returns:
            The results in their new order, and the decider's scores by
            declaration id: empty when it gave no usable answer.
        """
        head, tail = ranked[: decider.top_n], ranked[decider.top_n :]
        trace = current_search_trace()
        try:
            decision = await decider.decide(query, [d for d, _ in head])
            status, scores = decision.status, decision.scores
            if trace is not None:
                trace.decision_ms = decision.latency_ms
                trace.decision_cost = decision.cost
            if scores is not None:
                scores = [float(score) for score in scores]
                if len(scores) != len(head) or not all(map(math.isfinite, scores)):
                    status, scores = "error", None
        except Exception as error:
            # The type only: a message could quote the query.
            logger.warning(
                "Decider %s failed (%s); keeping the order",
                getattr(decider, "name", "?"),
                type(error).__name__,
            )
            status, scores = "error", None
        if trace is not None:
            trace.decision_status = status
        if scores is None:
            return ranked, {}
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        relevance = {d.id: score for (d, _), score in zip(head, scores)}
        return [head[i] for i in order] + tail, relevance
