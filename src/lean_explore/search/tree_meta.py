"""The metadata file kept beside a tree model: what it was trained with.

Part of lean_explore.search.tree_ranker, which re-exports these names.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MODEL_META_SUFFIX = ".meta.json"
"""A model's metadata is in the file named like the model with this suffix."""

MODEL_META_FORMAT = 1

UNSEEN_PACKAGE = -1
"""The ``package`` feature of a package the model was not trained with."""


@dataclass(frozen=True)
class ViewSpec:
    """The additional embedding view a tree model was trained with."""

    view: str
    """Name of the view ("combined", "formal")."""
    model: str
    """The embedding model of the view and of its queries."""
    dimension: int
    retrieval_depth: int = 0
    """Nearest declarations of the view added to the candidates; 0 when the
    model was trained on the other channels' candidates only."""


def model_meta_path(model: Path) -> Path:
    """Where the metadata of a model file is kept."""
    return model.with_name(model.name + MODEL_META_SUFFIX)


def write_model_meta(
    model: Path,
    *,
    packages: Sequence[str] | None = None,
    embedding_view: ViewSpec | None = None,
) -> Path:
    """Record what a model was trained with, beside the model file.

    Args:
        model: The LightGBM model file.
        packages: The package of each ``package`` code in training, in code
            order (the training text index's ``packages``). Needed by a model
            that uses the ``package`` feature.
        embedding_view: The view whose features the model reads. Needed by a
            model that uses them.

    Returns:
        The metadata file.
    """
    meta: dict = {"format": MODEL_META_FORMAT}
    if packages is not None:
        meta["packages"] = list(packages)
    if embedding_view is not None:
        meta["embedding_view"] = {
            "view": embedding_view.view,
            "model": embedding_view.model,
            "dimension": embedding_view.dimension,
            "retrieval_depth": embedding_view.retrieval_depth,
        }
    path = model_meta_path(model)
    path.write_text(json.dumps(meta, indent=1))
    return path
