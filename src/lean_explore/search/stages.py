"""The ranking stages a search style combines.

- ``FirstStage``: orders the retrieved candidates. ``FusionStage`` is reciprocal
  rank fusion with a dependency boost; ``TreeStage`` scores every candidate of
  three retrieval channels with the tree model.
- ``Reranker``: rescores the first candidates. ``CrossEncoderReranker`` is the
  cross-encoder combined with lexical and structural signals.
- Deciders reorder the first results; see ``lean_explore.search.deciders``.

Each stage reads indices and models through the engine, so adding a stage does
not touch the others.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable
from typing import TYPE_CHECKING, Protocol, TypeVar

import numpy as np

from lean_explore.models import Declaration
from lean_explore.search.indexes import FAISS_PROBE_ALL
from lean_explore.search.ranking import (
    DEPENDENCY_BOOST_POOL_SIZE,
    apply_dependency_boost,
    combine_rerank_scores,
    fuse_candidates,
    rerank_document,
)
from lean_explore.search.text_index import tokens
from lean_explore.search.trace import current_search_trace
from lean_explore.search.tree_ranker import (
    Channels,
    candidate_positions,
    featurize,
)

if TYPE_CHECKING:
    from lean_explore.search.engine import SearchEngine

logger = logging.getLogger(__name__)

A = TypeVar("A")
B = TypeVar("B")

Ranked = list[tuple[Declaration, float]]
"""Declarations with their stage score, best first."""

TextMatches = tuple[np.ndarray, np.ndarray]
"""Positions and scores of the text channel, best first."""

TREE_LOAD_SLACK = 20
"""Extra declarations loaded beyond the pool, for those hidden from results."""


class FirstStage(Protocol):
    """Orders the candidates of all retrieval channels."""

    name: str

    async def rank(
        self,
        query: str,
        packages: list[str] | None,
        pool_size: int,
        faiss_k: int,
        bm25_k: int,
    ) -> Ranked:
        """The best ``pool_size`` candidates, kept to the packages, best first."""
        ...


class Reranker(Protocol):
    """Rescores the first candidates of a first stage."""

    name: str

    async def scores(self, query: str, candidates: list[Declaration]) -> list[float]:
        """A score per candidate; higher is better."""
        ...


def _filter_by_packages(
    declarations: dict[int, Declaration], packages: list[str]
) -> dict[int, Declaration]:
    """Keep only declarations whose module belongs to one of the packages."""
    allowed = set(packages)
    return {
        cid: declaration
        for cid, declaration in declarations.items()
        if (declaration.module or "").split(".")[0] in allowed
    }


class FusionStage:
    """Rank fusion of name BM25 and embedding search, then a dependency boost."""

    name = "fusion"

    def __init__(self, engine: "SearchEngine"):
        """Use the engine's indices, embedding model and database."""
        self.engine = engine

    async def rank(
        self,
        query: str,
        packages: list[str] | None,
        pool_size: int,
        faiss_k: int,
        bm25_k: int,
    ) -> Ranked:
        """Fuse, boost, filter and truncate, as the engine always has."""
        engine = self.engine
        trace = current_search_trace()
        started = time.perf_counter()
        # Both searches run in the engine's worker threads, off the event loop.
        name_scores = await engine._in_worker(
            engine.indexes.name_candidates, query, bm25_k
        )
        semantic_scores = await engine._semantic_candidates(query, faiss_k)
        fused = fuse_candidates(
            name_scores, semantic_scores, engine.fusion, DEPENDENCY_BOOST_POOL_SIZE
        )
        if trace is not None:
            trace.candidate_count = len(name_scores.keys() | semantic_scores.keys())
            trace.retrieval_ms = (time.perf_counter() - started) * 1000
        if not fused:
            return []
        started = time.perf_counter()
        declarations = await engine._load_declarations(
            [cid for cid, _ in fused[:DEPENDENCY_BOOST_POOL_SIZE]]
        )
        boosted = apply_dependency_boost(fused, declarations)
        if packages:
            declarations = _filter_by_packages(declarations, packages)
            boosted = [(cid, score) for cid, score in boosted if cid in declarations]
        if trace is not None:
            trace.loading_ms = (time.perf_counter() - started) * 1000
        return [
            (declarations[cid], score)
            for cid, score in boosted[:pool_size]
            if cid in declarations
        ]


async def _together(first: Awaitable[A], second: Awaitable[B]) -> tuple[A, B]:
    """Await both; when one fails or the caller gives up, cancel the other.

    Work that is still queued is then never started, so that a search that has
    failed does not hold up others.
    """
    tasks = (asyncio.ensure_future(first), asyncio.ensure_future(second))
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()  # Does nothing to one that is done.
        # A task takes note of it, and withdraws its work, when it runs next.
        await asyncio.gather(*tasks, return_exceptions=True)


class TreeStage:
    """The tree model over dense, name BM25 and text BM25 candidates.

    Everything runs in worker threads, so a search never holds the event loop
    while it computes. The two BM25 channels need no embedding and run while
    the query is embedded, in threads of their own: they spend their time
    outside Python and many can run at once, while features and scoring share
    the few threads of the engine's main pool.
    """

    name = "tree"

    def __init__(self, engine: "SearchEngine"):
        """Use the engine's indices, text index, tree model and database."""
        self.engine = engine

    async def _query_vector(self, query: str) -> np.ndarray:
        """The normalized embedding of the query."""
        client = await self.engine._loaded("embedding_client")
        response = await self.engine._run_model(
            lambda: client.embed([query], is_query=True)
        )
        vector = np.asarray(response.embeddings[0], dtype=np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def _name_channel(self, query: str, bm25_k: int) -> dict[int, float]:
        """Name BM25 scores by position (worker thread)."""
        try:
            name = self.engine.indexes.name_candidates(query, bm25_k)
        except Exception:  # As in training: a query the name indices reject
            logger.warning("Name channel failed; continuing without it", exc_info=True)
            name = {}
        positions, scores = self._at_positions(name)
        kept = scores > 0
        return dict(zip(positions[kept].tolist(), scores[kept].tolist()))

    def _at_positions(self, found: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
        """Text index positions and scores of declarations found by id.

        Declarations the text index does not have are left out.
        """
        ids = np.fromiter(found, dtype=np.int64, count=len(found))
        scores = np.fromiter(found.values(), dtype=np.float64, count=len(found))
        positions = self.engine.text_index.positions.find(ids)
        known = positions >= 0
        return positions[known], scores[known]

    def _text_channel(self, query: str, bm25_k: int) -> TextMatches:
        """Text BM25 positions and scores (worker thread)."""
        words = set(tokens(query)) | {part.lower() for part in query.split()}
        return self.engine.text_index.bm25(words, bm25_k)

    async def _lexical_channels(
        self, query: str, bm25_k: int
    ) -> tuple[dict[int, float], TextMatches]:
        """Run both BM25 channels at the same time."""
        engine = self.engine
        return await _together(
            engine._in_lexical_worker(self._name_channel, query, bm25_k),
            engine._in_lexical_worker(self._text_channel, query, bm25_k),
        )

    async def _query_vectors(self, query: str) -> tuple[np.ndarray, np.ndarray | None]:
        """The query's embedding, and that in the embedding view if one is used."""
        query_vector = await self._query_vector(query)
        return query_vector, await self._view_vector(query, query_vector)

    def _channels(
        self,
        query: str,
        query_vector: np.ndarray,
        faiss_k: int,
        bm25_k: int,
        view_vector: np.ndarray | None = None,
        lexical: tuple[dict[int, float], TextMatches] | None = None,
    ) -> Channels:
        """Run the channels (worker thread).

        The three channels always run. A tree model trained with candidates
        from its embedding view also gets that view's nearest declarations.
        ``lexical`` is what the BM25 channels returned, if they have run.
        """
        engine = self.engine
        engine.indexes.use_gpu()  # The first search's models are loaded by now.
        dense_depth = engine.tree_dense_depth or faiss_k
        dense = engine.indexes.semantic_candidates(
            query_vector, dense_depth, nprobe=FAISS_PROBE_ALL
        )
        dense_positions, dense_scores = self._at_positions(dense)
        if lexical is None:
            name_scores = self._name_channel(query, bm25_k)
            text_positions, text_scores = self._text_channel(query, bm25_k)
        else:
            name_scores, (text_positions, text_scores) = lexical
        view_positions = None
        if view_vector is not None and engine.view_depth > 0:
            view_positions = engine.embedding_view.nearest(
                view_vector, engine.view_depth
            )
        return Channels(
            view_positions=view_positions,
            dense_positions=dense_positions,
            dense_scores=dense_scores.astype(np.float32),
            name_scores=name_scores,
            text_positions=text_positions,
            text_scores=text_scores,
        )

    async def channels(self, query: str, faiss_k: int, bm25_k: int):
        """Run the channels; return them with the normalized query vector."""
        (query_vector, view_vector), lexical = await _together(
            self._query_vectors(query), self._lexical_channels(query, bm25_k)
        )
        channels = await self.engine._in_worker(
            self._channels, query, query_vector, faiss_k, bm25_k, view_vector, lexical
        )
        return channels, query_vector

    async def _view_vector(
        self, query: str, query_vector: np.ndarray
    ) -> np.ndarray | None:
        """The query in the additional embedding view's model, if one is used."""
        engine = self.engine
        if not engine.tree_uses_view:
            return None
        client = engine.view_embedding_client
        if client is None:  # The view shares the engine's embedding model.
            return query_vector
        response = await engine._run_model(lambda: client.embed([query], is_query=True))
        vector = np.asarray(response.embeddings[0], dtype=np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def features(self, query, channels, query_vector, packages, view_vector=None):
        """Candidate positions and their feature matrix."""
        engine = self.engine
        text_index = engine.text_index
        positions = candidate_positions(channels, text_index, packages)
        ids = text_index.declaration_ids[positions]
        similarities = engine.indexes.semantic_vectors(ids) @ query_vector
        view_similarities = None
        if view_vector is not None:
            view_similarities = engine.embedding_view.similarities(
                positions, view_vector
            )
        return positions, featurize(
            query,
            channels,
            positions,
            similarities,
            text_index,
            view_similarities,
            engine.tree_model.package_map(text_index.packages),
        )

    def _score(
        self,
        query: str,
        query_vector: np.ndarray,
        packages: list[str] | None,
        keep: int,
        faiss_k: int,
        bm25_k: int,
        view_vector: np.ndarray | None = None,
        lexical: tuple[dict[int, float], TextMatches] | None = None,
    ) -> tuple[int, list[int], list[float], tuple[float, float, float]]:
        """Retrieve, featurize and score (worker thread).

        Returns:
            The number of candidates, the ids and scores of the best ``keep``,
            and the seconds spent on retrieval, features and the tree.
        """
        engine = self.engine
        started = time.perf_counter()
        channels = self._channels(
            query, query_vector, faiss_k, bm25_k, view_vector, lexical
        )
        retrieved = time.perf_counter()
        positions, x = self.features(
            query, channels, query_vector, packages, view_vector
        )
        featurized = time.perf_counter()
        scores = engine.tree_model.score(x)
        order = np.argsort(-scores, kind="stable")[:keep]
        ids = engine.text_index.declaration_ids[positions[order]].tolist()
        scored = time.perf_counter()
        return (
            len(positions),
            ids,
            [float(scores[j]) for j in order],
            (retrieved - started, featurized - retrieved, scored - featurized),
        )

    async def rank(
        self,
        query: str,
        packages: list[str] | None,
        pool_size: int,
        faiss_k: int,
        bm25_k: int,
    ) -> Ranked:
        """Score every candidate with the tree; load the best from the database."""
        engine = self.engine
        trace = current_search_trace()
        started = time.perf_counter()
        (query_vector, view_vector), lexical = await _together(
            self._query_vectors(query), self._lexical_channels(query, bm25_k)
        )
        embedded = time.perf_counter()
        count, ids, scores, (retrieval, features, tree) = await engine._in_worker(
            self._score,
            query,
            query_vector,
            packages,
            pool_size + TREE_LOAD_SLACK,
            faiss_k,
            bm25_k,
            view_vector,
            lexical,
        )
        scored = time.perf_counter()
        declarations = await engine._load_declarations(ids)
        if packages:
            # The text index chose by its own record of each package; the
            # database has the last word on where a declaration is.
            declarations = _filter_by_packages(declarations, packages)
        if trace is not None:
            trace.candidate_count = count
            trace.retrieval_ms = (embedded - started + retrieval) * 1000
            trace.features_ms = features * 1000
            trace.tree_ms = tree * 1000
            trace.loading_ms = (time.perf_counter() - scored) * 1000
        return [
            (declarations[i], score)
            for i, score in zip(ids, scores)
            if i in declarations
        ]


class CrossEncoderReranker:
    """The cross-encoder, combined with lexical and structural signals."""

    name = "cross-encoder"

    def __init__(self, engine: "SearchEngine"):
        """Use the engine's reranker model."""
        self.engine = engine

    async def scores(self, query: str, candidates: list[Declaration]) -> list[float]:
        """Combined rerank score of each candidate."""
        documents = [rerank_document(d) for d in candidates]
        client = await self.engine._loaded("reranker_client")
        response = await self.engine._run_model(lambda: client.rerank(query, documents))
        return combine_rerank_scores(query, candidates, response.scores)
