"""Fitting the tree ranker with LightGBM."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lean_explore.search.tree_ranker import write_model_meta
from lean_explore.train.features import FeatureSet

if TYPE_CHECKING:
    import lightgbm

logger = logging.getLogger(__name__)

PARAMETERS: dict[str, Any] = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "lambdarank_truncation_level": 20,
    "label_gain": [0, 1, 3, 7],
    "verbose": -1,
}
MAX_TREES = 1500
PATIENCE = 60
"""Trees added without a better validation score before training stops."""

VALIDATION_SHARE = 8
"""One in this many judged queries decides when training stops."""

DROPPED = ("package",)
"""Features left out, so that a model also suits packages it never saw."""


def _check_distinct(sets: Sequence[FeatureSet]) -> None:
    """Refuse a query that appears twice, on both sides of a split.

    Raises:
        ValueError: If two queries have the same id.
    """
    ids = [query.id for part in sets for query in part.queries]
    if len(set(ids)) != len(ids):
        raise ValueError("The feature sets repeat a query id")


def combine(sets: Sequence[FeatureSet]) -> FeatureSet:
    """Join feature sets that were built in the same way.

    Raises:
        ValueError: If there are none, their views or packages differ, or a
            query id repeats.
    """
    if not sets:
        raise ValueError("There are no feature sets")
    _check_distinct(sets)
    first = sets[0]
    for other in sets[1:]:
        if (other.view, other.packages) != (first.view, first.packages):
            raise ValueError("The feature sets were built from different indexes")
    return FeatureSet(
        features=np.concatenate([part.features for part in sets]),
        grades=np.concatenate([part.grades for part in sets]),
        hidden=np.concatenate([part.hidden for part in sets]),
        sizes=np.concatenate([part.sizes for part in sets]),
        queries=[query for part in sets for query in part.queries],
        packages=first.packages,
        view=first.view,
    )


def trainable(features: FeatureSet, split: str | None = "train") -> list[int]:
    """Queries of a split with a graded candidate.

    The others teach a ranker nothing: all their candidates are equal.
    """
    return [
        i
        for i, query in enumerate(features.queries)
        if split in (None, query.split)
        and (features.grades[features.rows(i)] > 0).any()
    ]


def _columns(features: FeatureSet) -> list[int]:
    return [i for i, name in enumerate(features.names) if name not in DROPPED]


def _dataset(
    features: FeatureSet, reference: "lightgbm.Dataset | None" = None
) -> "lightgbm.Dataset":
    """The LightGBM dataset of a feature set."""
    import lightgbm

    columns = _columns(features)
    return lightgbm.Dataset(
        features.features[:, columns],
        label=np.clip(features.grades, 0, None),
        group=features.sizes,
        feature_name=[features.names[i] for i in columns],
        reference=reference,
    )


def fit(
    judged: FeatureSet,
    extra: FeatureSet | None = None,
    *,
    seed: int = 0,
    threads: int = 0,
    parameters: dict[str, Any] | None = None,
) -> "lightgbm.Booster":
    """Train a tree ranker.

    Args:
        judged: Queries to train on. One in eight is held out to decide when
            training stops.
        extra: Further training queries that are never held out, such as
            synthetic ones, so that they do not steer when it stops.
        seed: Seed of the held-out choice and of LightGBM.
        threads: LightGBM threads; 0 uses every core.
        parameters: LightGBM parameters that replace those in PARAMETERS.

    Raises:
        ValueError: If fewer than two judged queries can be trained on, or a
            query is in both sets.
    """
    import lightgbm

    if extra is not None:
        _check_distinct([judged, extra])
    usable = trainable(judged, split=None)
    if len(usable) < 2:
        raise ValueError("Training needs two queries with a graded candidate")
    order = np.random.default_rng(seed).permutation(usable).tolist()
    held_out = max(len(order) // VALIDATION_SHARE, 1)
    training = judged.select(order[held_out:])
    if extra is not None:
        training = combine([training, extra.select(trainable(extra, split=None))])
    dataset = _dataset(training)
    settings = {**PARAMETERS, "seed": seed, "num_threads": threads}
    model = lightgbm.train(
        settings | (parameters or {}),
        dataset,
        num_boost_round=MAX_TREES,
        valid_sets=[_dataset(judged.select(order[:held_out]), dataset)],
        callbacks=[lightgbm.early_stopping(PATIENCE, verbose=False)],
    )
    logger.info(
        "Trained %d trees on %d queries", model.best_iteration, len(training.queries)
    )
    return model


def predict(model: "lightgbm.Booster", features: FeatureSet) -> np.ndarray:
    """Score every candidate, reading the features that the model names.

    Raises:
        ValueError: If the set lacks a feature of the model.
    """
    missing = set(model.feature_name()) - set(features.names)
    if missing:
        raise ValueError(f"The feature set lacks {', '.join(sorted(missing))}")
    if len(features.features) == 0:
        return np.zeros(0)
    columns = [features.names.index(name) for name in model.feature_name()]
    return np.asarray(model.predict(features.features[:, columns]))


def cross_validate(
    judged: FeatureSet,
    extra: FeatureSet | None = None,
    *,
    folds: int = 5,
    seed: int = 0,
    threads: int = 0,
) -> np.ndarray:
    """Score each query's candidates with a model that never saw the query.

    Args:
        judged: The queries to divide into folds.
        extra: Queries added to the training part of every fold.
        folds: Number of folds.
        seed: Seed of the folds and of each fit.
        threads: LightGBM threads; 0 uses every core.

    Returns:
        A score per row of ``judged``.

    Raises:
        ValueError: If a query is in both sets.
    """
    _check_distinct([judged] if extra is None else [judged, extra])
    order = np.random.default_rng(seed).permutation(len(judged.queries))
    scores = np.zeros(len(judged.features))
    for fold in range(folds):
        inside = order[fold::folds].tolist()
        rest = np.setdiff1d(order, inside).tolist()
        model = fit(judged.select(rest), extra, seed=seed, threads=threads)
        predicted = predict(model, judged.select(inside))
        rows = [np.arange(s.start, s.stop) for s in map(judged.rows, inside)]
        scores[np.concatenate(rows)] = predicted
    return scores


def save(model: "lightgbm.Booster", features: FeatureSet, path: Path) -> None:
    """Write the model and the metadata that the engine checks it by."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path), num_iteration=model.best_iteration)
    write_model_meta(path, packages=features.packages, embedding_view=features.view)
