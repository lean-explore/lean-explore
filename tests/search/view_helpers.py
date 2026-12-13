"""Helpers shared by the embedding view and search split tests."""


# ruff: noqa: F811  (tree_files is a fixture imported from styles_test)

import json
from pathlib import Path

import numpy as np
import pytest

from lean_explore.search import generations
from lean_explore.search.embedding_view import (
    build_embedding_view,
    view_text,
)
from lean_explore.search.text_index import (
    TextIndex,
)
from lean_explore.search.tree_ranker import (
    ALL_FEATURES,
    ViewSpec,
    write_model_meta,
)
from tests.search.conftest import (
    EMBEDDING_DIMENSION,
    SearchData,
    fake_embed,
)
from tests.search.styles_test import (
    _rows,
    tree_files,  # noqa: F401  (a fixture, used by name)
)

ENGINE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
PARAMETERS = {
    "objective": "regression",
    "verbose": -1,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "seed": 0,
    "deterministic": True,
    "num_threads": 1,
}


def _train(directory: Path, names: list[str], target: str, file: str) -> Path:
    """A small tree model over these features that prefers a high ``target``."""
    lightgbm = pytest.importorskip("lightgbm")
    generator = np.random.default_rng(1)
    x = generator.random((4000, len(names)))
    y = 5 * x[:, names.index(target)] + x[:, names.index("dense_sim")]
    booster = lightgbm.train(
        PARAMETERS, lightgbm.Dataset(x, y, feature_name=names), num_boost_round=60
    )
    path = directory / file
    booster.save_model(str(path))
    return path


def _view_model(directory: Path, model: str = ENGINE_MODEL, **spec) -> Path:
    """A tree model that reads the view, with the metadata saying which view."""
    names = [f for f in ALL_FEATURES if f != "package"]
    path = _train(directory, names, "view_sim", "tree_ranker_view.txt")
    spec = {
        "view": "combined",
        "model": model,
        "dimension": EMBEDDING_DIMENSION,
        **spec,
    }
    write_model_meta(path, embedding_view=ViewSpec(**spec))
    return path


def _build_view(
    search_data: SearchData,
    tree_files: Path,
    output: Path,
    model: str,
    view: str = "combined",
    reverse: bool = False,
):
    """A view of the fixture, embedded with the fake model."""
    rows = _rows(search_data)
    texts = [view_text(view, r.name, r.source_text, r.informalization) for r in rows]
    embedded = texts[::-1] if reverse else texts
    by_text = dict(zip(texts, embedded))
    build_embedding_view(
        texts,
        lambda batch: np.stack([fake_embed(by_text[text]) for text in batch]),
        output,
        model=model,
        view=view,
        max_length=512,
        fingerprint=TextIndex(tree_files / "text_index").fingerprint,
        batch=7,
    )
    return rows, texts


def _edit_meta(directory: Path, **changes) -> None:
    """Change fields of a published index's metadata."""
    path = generations.current(directory) / "meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
