"""How well a ranking places the judged answers."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lean_explore.train.features import FeatureSet
from lean_explore.train.queries import RELEVANT_GRADE

CUTOFFS = (1, 10, 50)
MRR_DEPTH = 10


@dataclass(frozen=True)
class Scores:
    """Average scores over queries that have an answer."""

    queries: int
    success: dict[int, float]
    """Share of queries with an answer among the first k results, by k."""
    reciprocal_rank: float
    """Mean of 1/rank of the first answer, 0 beyond the first ten."""


def answer_ranks(features: FeatureSet, scores: np.ndarray) -> list[int | None]:
    """The rank of each query's first answer from 1, or None if not retrieved.

    Hidden candidates take no rank, since a search does not show them.
    """
    ranks: list[int | None] = []
    for i in range(len(features.queries)):
        rows = features.rows(i)
        shown = ~features.hidden[rows]
        order = np.argsort(-scores[rows][shown], kind="stable")
        grades = features.grades[rows][shown][order]
        places = np.flatnonzero(grades >= RELEVANT_GRADE)
        ranks.append(int(places[0]) + 1 if len(places) else None)
    return ranks


def _average(ranks: Sequence[int | None]) -> Scores:
    found = [rank for rank in ranks if rank is not None]
    return Scores(
        queries=len(ranks),
        success={k: sum(r <= k for r in found) / len(ranks) for k in CUTOFFS},
        reciprocal_rank=sum(1 / r for r in found if r <= MRR_DEPTH) / len(ranks),
    )


def evaluate(features: FeatureSet, scores: np.ndarray) -> dict[str, Scores]:
    """Score a ranking over all queries and for each query type.

    A query whose answers were not retrieved counts as a miss. One without any
    judged answer is left out.

    Args:
        features: The queries and their graded candidates.
        scores: A score per candidate; higher ranks first.

    Returns:
        Scores by query type, and over every query under "all".
    """
    groups: defaultdict[str, list[int | None]] = defaultdict(list)
    for query, rank in zip(features.queries, answer_ranks(features, scores)):
        if query.answers:
            groups["all"].append(rank)
            groups[query.query_type].append(rank)
    return {name: _average(ranks) for name, ranks in groups.items()}
