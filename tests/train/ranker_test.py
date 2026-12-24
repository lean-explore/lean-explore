"""Fitting, cross-validating and scoring tree rankers."""

import numpy as np
import pytest

from lean_explore.search.tree_ranker import ALL_FEATURES, FEATURES, TreeModel, ViewSpec
from lean_explore.train.features import FeatureSet, QueryInfo
from lean_explore.train.metrics import answer_ranks, evaluate
from lean_explore.train.ranker import (
    combine,
    cross_validate,
    fit,
    predict,
    save,
    trainable,
)
from tests.train.conftest import CANDIDATES, make_features

pytest.importorskip("lightgbm")


def test_a_fitted_model_ranks_queries_it_never_saw(learnable, tmp_path):
    """It learns the signal, and the engine loads it with the same scores."""
    model = fit(learnable, make_features(20, seed=5), threads=1)
    unseen = make_features(40, seed=9)
    scores = predict(model, unseen)
    assert evaluate(unseen, scores)["all"].success[1] > 0.5  # Chance is 1 in 12.

    path = tmp_path / "model" / "tree_ranker.txt"
    save(model, unseen, path)
    loaded = TreeModel(path)
    assert loaded.packages == ["Mathlib"] and not loaded.uses_package
    np.testing.assert_allclose(loaded.score(unseen.features), scores)


def test_cross_validation_scores_every_query(learnable):
    """Each query is scored by a model trained on the others."""
    scores = cross_validate(learnable, folds=3, threads=1)
    result = evaluate(learnable, scores)["all"]
    assert result.queries == len(learnable.queries)
    assert result.success[1] > 0.5  # Chance is 1 in 12.


def test_training_needs_graded_candidates():
    """Queries without a graded candidate are left out; two must remain."""
    features = make_features(3)
    features.grades[: 2 * CANDIDATES] = 0
    features.queries[2] = QueryInfo("t", "test", "prose", 1)
    assert trainable(features) == []
    assert trainable(features, split=None) == [2]
    with pytest.raises(ValueError, match="two queries"):
        fit(features)


def test_sets_from_different_indexes_do_not_combine():
    """The packages and the view must be the same."""
    one, other = make_features(2), make_features(2, seed=1)
    joined = combine([one, other])
    assert len(joined.queries) == 4 and len(joined.features) == 4 * CANDIDATES
    other.packages = ["Lean"]
    with pytest.raises(ValueError, match="different indexes"):
        combine([one, other])
    with pytest.raises(ValueError, match="no feature sets"):
        combine([])


def test_a_model_needs_its_features(learnable):
    """A set without the view cannot be scored by a model that reads it."""
    view = ViewSpec("combined", "m", 4)
    extra = np.zeros(
        (len(learnable.features), len(ALL_FEATURES) - len(FEATURES)), dtype=np.float32
    )
    extra[:, 0] = learnable.features[:, 0]
    with_view = FeatureSet(
        features=np.hstack([learnable.features, extra]),
        grades=learnable.grades,
        sizes=learnable.sizes,
        queries=learnable.queries,
        packages=learnable.packages,
        view=view,
    )
    model = fit(with_view, threads=1)
    with pytest.raises(ValueError, match="view_sim"):
        predict(model, learnable)


def test_metrics_count_misses_and_skip_unanswerable_queries():
    """An answer that was not retrieved is a miss; no answer means no score."""
    features = FeatureSet(
        features=np.zeros((5, len(FEATURES)), dtype=np.float32),
        grades=np.array([0, 3, 1, 0, 1], dtype=np.int8),
        sizes=np.array([3, 2, 0]),
        queries=[
            QueryInfo("found", "test", "a", 1),
            QueryInfo("missed", "test", "b", 1),
            QueryInfo("unanswerable", "test", "b", 0),
        ],
        packages=[],
    )
    scores = np.array([0.9, 0.5, 0.1, 0.2, 0.3])
    assert answer_ranks(features, scores) == [2, None, None]
    result = evaluate(features, scores)
    assert {name: s.queries for name, s in result.items()} == {"all": 2, "a": 1, "b": 1}
    assert result["all"].success == {1: 0.0, 10: 0.5, 50: 0.5}
    assert result["a"].reciprocal_rank == 0.5 and result["b"].reciprocal_rank == 0
