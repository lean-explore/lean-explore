"""Fixtures of the training tests: the search fixture and judged queries."""

import numpy as np
import pytest

from lean_explore.search.tree_ranker import FEATURES
from lean_explore.train.features import FeatureSet, QueryInfo
from tests.search.conftest import search_data, tree_files  # noqa: F401  (fixtures)

CANDIDATES = 12


def make_features(queries: int, seed: int = 0, split: str = "train") -> FeatureSet:
    """Queries whose answer is the candidate with the highest dense similarity."""
    generator = np.random.default_rng(seed)
    features = generator.random((queries * CANDIDATES, len(FEATURES)), dtype=np.float32)
    similarity = features[:, FEATURES.index("dense_sim")].reshape(queries, -1)
    grades = np.zeros((queries, CANDIDATES), dtype=np.int8)
    grades[np.arange(queries), similarity.argmax(axis=1)] = 3
    return FeatureSet(
        features=features,
        grades=grades.ravel(),
        hidden=np.zeros(queries * CANDIDATES, dtype=bool),
        sizes=np.full(queries, CANDIDATES),
        queries=[
            QueryInfo(f"{split}-{seed}-{i}", split, "prose", 1) for i in range(queries)
        ],
        packages=["Mathlib"],
    )


@pytest.fixture(scope="session")
def learnable() -> FeatureSet:
    """Enough queries for a small model to learn from."""
    return make_features(160)
