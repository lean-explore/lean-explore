"""The candidates and features of judged queries, from the search engine."""

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lean_explore.search.engine import SearchEngine
from lean_explore.search.stages import TreeStage
from lean_explore.search.tree_ranker import (
    ALL_FEATURES,
    CHANNEL_DEPTH,
    FEATURES,
    ViewSpec,
    candidate_positions,
    featurize,
)
from lean_explore.train.queries import RELEVANT_GRADE, JudgedQuery

logger = logging.getLogger(__name__)

FEATURES_FILE = "features.npz"
META_FILE = "meta.json"


@dataclass(frozen=True)
class QueryInfo:
    """What scoring needs to know about a query; never its text."""

    id: str
    split: str
    query_type: str
    answers: int
    """Judged answers, whether or not they are among the candidates."""


@dataclass
class FeatureSet:
    """The candidates of many queries: one row each, grouped by query."""

    features: np.ndarray
    grades: np.ndarray
    """Each candidate's grade; 0 for one that was not judged."""
    sizes: np.ndarray
    """Candidates per query, in the order of ``queries``."""
    queries: list[QueryInfo]
    packages: list[str]
    """The package of each code of the ``package`` feature."""
    view: ViewSpec | None = None
    """The embedding view that the view features were computed from."""

    @property
    def names(self) -> tuple[str, ...]:
        """The name of each feature column."""
        return FEATURES if self.view is None else ALL_FEATURES

    def rows(self, query: int) -> slice:
        """The rows of a query's candidates."""
        end = int(self.sizes[: query + 1].sum())
        return slice(end - int(self.sizes[query]), end)

    def select(self, chosen: Sequence[int]) -> "FeatureSet":
        """The set holding only these queries, in this order."""
        ends = np.cumsum(self.sizes)
        parts = [np.arange(ends[i] - self.sizes[i], ends[i]) for i in chosen]
        rows = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        return FeatureSet(
            features=self.features[rows],
            grades=self.grades[rows],
            sizes=self.sizes[list(chosen)],
            queries=[self.queries[i] for i in chosen],
            packages=self.packages,
            view=self.view,
        )

    def save(self, directory: Path) -> None:
        """Write the set to a directory, without the text of any query."""
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / FEATURES_FILE,
            features=self.features,
            grades=self.grades,
            sizes=self.sizes,
        )
        meta = {
            "names": self.names,
            "packages": self.packages,
            "view": None if self.view is None else asdict(self.view),
            "queries": [asdict(query) for query in self.queries],
        }
        (directory / META_FILE).write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "FeatureSet":
        """Read a set written by ``save``.

        Raises:
            ValueError: If it holds other features than this version computes.
        """
        meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
        with np.load(directory / FEATURES_FILE) as arrays:
            loaded = cls(
                features=arrays["features"],
                grades=arrays["grades"],
                sizes=arrays["sizes"],
                queries=[QueryInfo(**query) for query in meta["queries"]],
                packages=meta["packages"],
                view=None if meta["view"] is None else ViewSpec(**meta["view"]),
            )
        if tuple(meta["names"]) != loaded.names:
            raise ValueError(
                f"{directory} holds the features of another version; build it again"
            )
        return loaded


class FeatureBuilder:
    """Runs judged queries through the engine's own retrieval and features."""

    def __init__(
        self, engine: SearchEngine, use_view: bool = False, view_depth: int = 0
    ):
        """Check that the engine's indexes fit together.

        Args:
            engine: An engine with a text index. It needs no tree model.
            use_view: Whether to add the features of its embedding view.
            view_depth: Nearest declarations of the view that join the
                candidates.

        Raises:
            ValueError: If the text index or the view was built from another
                database, or a view depth is given without a view.
        """
        if view_depth and not use_view:
            raise ValueError("A view depth needs the embedding view")
        problem = engine._check_text_index()
        if problem is not None:
            raise ValueError(problem)
        self.engine = engine
        self.stage = TreeStage(engine)
        self.view: ViewSpec | None = None
        if use_view:
            view = engine.embedding_view
            if view.fingerprint != engine.text_index.fingerprint:
                raise ValueError("The embedding view was built for another database")
            self.view = ViewSpec(view.view, view.model, view.dimension, view_depth)

    async def _view_vector(self, query: str, query_vector: np.ndarray) -> np.ndarray:
        """The normalized query in the embedding model of the view."""
        client = self.engine.view_embedding_client
        if client is None:  # The view shares the engine's embedding model.
            return query_vector
        response = await client.embed([query], is_query=True)
        vector = np.asarray(response.embeddings[0], dtype=np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    async def candidates(self, query: JudgedQuery) -> tuple[np.ndarray, np.ndarray]:
        """The query's candidates, as text index positions, and their features."""
        text_index = self.engine.text_index
        channels, query_vector = await self.stage.channels(
            query.query, CHANNEL_DEPTH, CHANNEL_DEPTH
        )
        view_vector = None
        if self.view is not None:
            view_vector = await self._view_vector(query.query, query_vector)
            if self.view.retrieval_depth:
                channels.view_positions = self.engine.embedding_view.nearest(
                    view_vector, self.view.retrieval_depth
                )
        positions = candidate_positions(channels, text_index, query.packages)
        ids = text_index.declaration_ids[positions].tolist()
        similarities = self.engine.indexes.semantic_vectors(ids) @ query_vector
        view_similarities = None
        if view_vector is not None:
            view_similarities = self.engine.embedding_view.similarities(
                positions, view_vector
            )
        return positions, featurize(
            query.query,
            channels,
            positions,
            similarities,
            text_index,
            view_similarities,
        )

    async def build(self, queries: Sequence[JudgedQuery]) -> FeatureSet:
        """Retrieve, featurize and grade the candidates of every query."""
        names = self.engine.text_index.names
        features, grades = [], []
        for number, query in enumerate(queries, start=1):
            positions, matrix = await self.candidates(query)
            features.append(matrix)
            grades.append([query.judgments.get(names[p], 0) for p in positions])
            if number % 500 == 0:
                logger.info("Featurized %d of %d queries", number, len(queries))
        width = len(FEATURES if self.view is None else ALL_FEATURES)
        return FeatureSet(
            features=np.concatenate(
                [np.zeros((0, width), dtype=np.float32), *features]
            ),
            grades=np.array([g for group in grades for g in group], dtype=np.int8),
            sizes=np.array([len(group) for group in grades], dtype=np.int64),
            queries=[_info(query) for query in queries],
            packages=list(self.engine.text_index.packages),
            view=self.view,
        )


def _info(query: JudgedQuery) -> QueryInfo:
    """What a feature set records about a query."""
    answers = sum(grade >= RELEVANT_GRADE for grade in query.judgments.values())
    return QueryInfo(query.id, query.split, query.query_type, answers)
