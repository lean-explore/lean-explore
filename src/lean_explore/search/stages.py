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

import logging
import time
from typing import TYPE_CHECKING, Protocol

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

Ranked = list[tuple[Declaration, float]]
"""Declarations with their stage score, best first."""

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
        name_scores = engine.indexes.name_candidates(query, bm25_k)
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


class TreeStage:
    """The tree model over dense, name BM25 and text BM25 candidates."""

    name = "tree"

    def __init__(self, engine: "SearchEngine"):
        """Use the engine's indices, text index, tree model and database."""
        self.engine = engine

    async def channels(self, query: str, faiss_k: int, bm25_k: int):
        """Run the three channels; return them with the normalized query vector."""
        engine = self.engine
        text_index = engine.text_index
        response = await engine.embedding_client.embed([query], is_query=True)
        query_vector = np.asarray(response.embeddings[0], dtype=np.float32)
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        dense_depth = engine.tree_dense_depth or faiss_k
        dense = engine.indexes.semantic_candidates(
            query_vector, dense_depth, nprobe=FAISS_PROBE_ALL
        )
        position_of_id = text_index.position_of_id
        dense_pairs = [
            (position_of_id[i], s) for i, s in dense.items() if i in position_of_id
        ]
        try:
            name = engine.indexes.name_candidates(query, bm25_k)
        except Exception:  # As in training: a query the name indices reject
            logger.warning("Name channel failed; continuing without it", exc_info=True)
            name = {}
        name_scores = {
            position_of_id[i]: s
            for i, s in name.items()
            if s > 0 and i in position_of_id
        }
        words = set(tokens(query)) | {part.lower() for part in query.split()}
        text_positions, text_scores = text_index.bm25(words, bm25_k)
        channels = Channels(
            dense_positions=np.array([p for p, _ in dense_pairs], dtype=np.int64),
            dense_scores=np.array([s for _, s in dense_pairs], dtype=np.float32),
            name_scores=name_scores,
            text_positions=text_positions,
            text_scores=text_scores,
        )
        return channels, query_vector

    def features(self, query, channels, query_vector, packages):
        """Candidate positions and their feature matrix."""
        engine = self.engine
        text_index = engine.text_index
        positions = candidate_positions(channels, text_index, packages)
        ids = text_index.declaration_ids[positions].tolist()
        similarities = engine.indexes.semantic_vectors(ids) @ query_vector
        return positions, featurize(
            query, channels, positions, similarities, text_index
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
        channels, query_vector = await self.channels(query, faiss_k, bm25_k)
        retrieved = time.perf_counter()
        positions, x = self.features(query, channels, query_vector, packages)
        featurized = time.perf_counter()
        scores = engine.tree_model.score(x)
        order = np.argsort(-scores, kind="stable")[: pool_size + TREE_LOAD_SLACK]
        scored = time.perf_counter()
        ids = engine.text_index.declaration_ids[positions[order]].tolist()
        declarations = await engine._load_declarations(ids)
        if trace is not None:
            trace.candidate_count = len(positions)
            trace.retrieval_ms = (retrieved - started) * 1000
            trace.features_ms = (featurized - retrieved) * 1000
            trace.tree_ms = (scored - featurized) * 1000
            trace.loading_ms = (time.perf_counter() - scored) * 1000
        return [
            (declarations[i], float(scores[j]))
            for i, j in zip(ids, order)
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
        response = await self.engine.reranker_client.rerank(
            query, [rerank_document(d) for d in candidates]
        )
        return combine_rerank_scores(query, candidates, response.scores)
