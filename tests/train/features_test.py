"""Features of judged queries, and the command line from end to end."""

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lean_explore.search.embedding_view import EmbeddingView
from lean_explore.search.engine import SearchEngine
from lean_explore.search.tree_ranker import (
    ALL_FEATURES,
    FEATURES,
    ViewSpec,
    write_model_meta,
)
from lean_explore.train import __main__ as command_line
from lean_explore.train.features import FeatureBuilder, FeatureSet
from lean_explore.train.queries import JudgedQuery, write_queries
from lean_explore.train.ranker import combine
from tests.search.conftest import FakeEmbeddingClient, fake_embed
from tests.search.style_helpers import _engine
from tests.search.view_helpers import ENGINE_MODEL, _build_view, _edit_meta, _view_model
from tests.train.conftest import make_features

pytest.importorskip("lightgbm")


@pytest.fixture
def judged(search_data, tree_files):  # noqa: F811
    """Two queries for declarations of the fixture."""
    engine = _engine(search_data, tree_files)
    names = engine.text_index.names
    return [
        JudgedQuery(id="one", query=names[0], judgments={names[0]: 3, "Gone": 2}),
        JudgedQuery(id="two", query=names[1], judgments={}, packages=["Nowhere"]),
    ]


async def test_features_are_what_the_engine_scores(
    search_data,  # noqa: F811
    tree_files,  # noqa: F811
    judged,
    tmp_path,
    monkeypatch,
):
    """The same candidates and columns reach the tree when the engine serves."""
    async with _engine(search_data, tree_files) as engine:
        features = await FeatureBuilder(engine).build(judged)
        served = []
        score = engine.tree_model.score
        monkeypatch.setattr(
            engine.tree_model, "score", lambda x: served.append(x) or score(x)
        )
        await engine.search(judged[0].query, ranking="tree")
    rows = features.rows(0)
    np.testing.assert_allclose(features.features[rows], served[0], rtol=1e-6)
    assert features.names == FEATURES
    assert sorted(features.grades[rows])[-2:] == [0, 3]
    assert features.queries[0].answers == 2
    assert features.sizes[1] == 0

    features.save(tmp_path / "set")
    loaded = FeatureSet.load(tmp_path / "set")
    np.testing.assert_array_equal(loaded.features, features.features)
    assert (loaded.queries, loaded.packages) == (features.queries, features.packages)
    assert judged[0].query not in (tmp_path / "set" / "meta.json").read_text()


async def test_view_features(search_data, tree_files, judged, tmp_path):  # noqa: F811
    """A view adds its features, and its nearest declarations as candidates."""
    _build_view(search_data, tree_files, tmp_path / "view", ENGINE_MODEL)
    options = {"embedding_view_path": tmp_path / "view"}
    async with _engine(search_data, tree_files, **options) as engine:
        features = await FeatureBuilder(engine, True, view_depth=3).build(judged)
        assert features.names == ALL_FEATURES
        assert features.view is not None and features.view.retrieval_depth == 3
        nearest = EmbeddingView(tmp_path / "view").nearest(
            await FeatureBuilder(engine).stage._query_vector(judged[0].query), 1
        )
        positions, matrix = await FeatureBuilder(engine, True, 3).candidates(judged[0])
        best = matrix[:, ALL_FEATURES.index("view_rank")].argmin()
        assert positions[best] == nearest[0]
        with pytest.raises(ValueError, match="view depth"):
            FeatureBuilder(engine, view_depth=3)

    _edit_meta(tmp_path / "view", declarations_fingerprint="other")
    async with _engine(search_data, tree_files, **options) as engine:
        with pytest.raises(ValueError, match="another database"):
            FeatureBuilder(engine, True)


async def test_a_loaded_model_does_not_change_the_candidates(
    search_data,  # noqa: F811
    tree_files,  # noqa: F811
    judged,
    tmp_path,
):
    """Without a view asked for, the served model's view adds no candidates."""
    _build_view(search_data, tree_files, tmp_path / "view", ENGINE_MODEL)
    model = _view_model(tmp_path, retrieval_depth=100)
    options = {"embedding_view_path": tmp_path / "view", "tree_model_path": model}
    async with _engine(search_data, tree_files, **options) as engine:
        engine.indexes.semantic_candidates = lambda *a, **k: {}
        before, _ = await FeatureBuilder(engine).candidates(judged[0])
        assert engine.tree_model.uses_view and engine.view_depth == 100
        after, _ = await FeatureBuilder(engine).candidates(judged[0])
        assert len(before) < len(engine.text_index)
        # Nor is that view opened: it may be missing.
        engine._embedding_view = None
        engine.embedding_view_path = tmp_path / "missing"
        await FeatureBuilder(engine).candidates(judged[0])
    np.testing.assert_array_equal(before, after)


async def test_package_filters_are_resolved_as_in_a_search(
    search_data,  # noqa: F811
    tree_files,  # noqa: F811
    judged,
    monkeypatch,
):
    """An old package name stands for its current ones, if the engine says so."""
    monkeypatch.setattr(
        "lean_explore.train.features.resolve_packages",
        lambda packages: packages and ["Mathlib"],
    )
    for aliases, found in ((True, True), (False, False)):
        async with _engine(search_data, tree_files, package_aliases=aliases) as engine:
            positions, _ = await FeatureBuilder(engine).candidates(judged[1])
        assert (len(positions) > 0) == found


async def test_an_overridden_dense_depth_is_refused(
    search_data,  # noqa: F811
    tree_files,  # noqa: F811
    monkeypatch,
):
    """A model could not record the depth, so serving would not match it."""
    monkeypatch.setenv("LEAN_EXPLORE_TREE_DENSE_DEPTH", "7")
    async with _engine(search_data, tree_files) as engine:
        with pytest.raises(ValueError, match="TREE_DENSE_DEPTH"):
            FeatureBuilder(engine)


def test_features_of_another_version_are_refused(tmp_path):
    """A set with other columns is not read as if it had these."""
    make_features(2).save(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    (tmp_path / "meta.json").write_text(json.dumps({**meta, "names": ["old"]}))
    with pytest.raises(ValueError, match="another version"):
        FeatureSet.load(tmp_path)


def test_command_line(
    search_data,  # noqa: F811
    tree_files,  # noqa: F811
    judged,
    tmp_path,
    monkeypatch,
    caplog,
):
    """Queries become features, a model and scores."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        SearchEngine, "embedding_client", property(lambda self: FakeEmbeddingClient())
    )
    write_queries(judged, tmp_path / "judged.jsonl")
    data, text_index = str(search_data.directory), str(tree_files / "text_index")
    run = command_line.main
    run(["synthesize", data, str(tmp_path / "s.jsonl")])
    run(
        ["features", data, str(tmp_path / "judged.jsonl"), str(tmp_path / "f")]
        + ["--text-index", text_index]
    )
    assert len(FeatureSet.load(tmp_path / "f").queries) == 2

    make_features(60).save(tmp_path / "train")
    make_features(9, seed=7).save(tmp_path / "extra")
    make_features(20, seed=3, split="development").save(tmp_path / "development")
    model = str(tmp_path / "tree.txt")
    options = ["--folds", "2", "--threads", "1", "--extra", str(tmp_path / "extra")]
    run(["fit", str(tmp_path / "train"), "--output", model, *options])
    run(["evaluate", model, str(tmp_path / "development")])
    assert "cross-validation" in caplog.text and "fusion" in caplog.text
    with pytest.raises(ValueError, match="split 'train'"):
        run(["fit", str(tmp_path / "development"), "--output", model])
    mixed = make_features(5, seed=8)
    combine([mixed, make_features(5, seed=9, split="development")]).save(
        tmp_path / "mixed"
    )
    copy = make_features(5, seed=9, split="development")
    copy.queries = [replace(query, split="train") for query in copy.queries]
    copy.save(tmp_path / "copy")
    with pytest.raises(ValueError, match="repeat a query id"):
        extra = ["--extra", str(tmp_path / "copy")]
        run(["fit", str(tmp_path / "mixed"), "--output", model, *extra])
    write_model_meta(Path(model), embedding_view=ViewSpec("combined", "m", 4))
    with pytest.raises(ValueError, match="another embedding view"):
        run(["evaluate", model, str(tmp_path / "development")])
    with pytest.raises(ValueError, match="split 'test'"):
        run(["evaluate", model, str(tmp_path / "train"), "--split", "test"])


async def test_the_views_model_takes_the_memory_of_the_vectors(
    search_data,
    tree_files,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """Building features gives the GPU's vectors up as a search does."""
    _build_view(search_data, tree_files, tmp_path / "view", ENGINE_MODEL)
    engine = _engine(search_data, tree_files, embedding_view_path=tmp_path / "view")
    builder = FeatureBuilder(engine, True)
    released = []

    class Hungry(FakeEmbeddingClient):
        async def embed(self, texts, is_query=False):
            if not released:
                raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
            return await super().embed(texts, is_query=is_query)

    monkeypatch.setattr(type(engine), "view_embedding_client", Hungry())
    monkeypatch.setattr(
        engine.indexes, "release_gpu", lambda: released.append(1) or True
    )

    vector = await builder._view_vector("prime", None)

    assert released == [1] and vector.shape == fake_embed("prime").shape
    await engine.close()
