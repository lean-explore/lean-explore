"""Features of judged queries, and the command line from end to end."""

import json
import logging

import numpy as np
import pytest

from lean_explore.search.embedding_view import EmbeddingView
from lean_explore.search.engine import SearchEngine
from lean_explore.search.tree_ranker import ALL_FEATURES, FEATURES
from lean_explore.train import __main__ as command_line
from lean_explore.train.features import FeatureBuilder, FeatureSet
from lean_explore.train.queries import JudgedQuery, write_queries
from tests.search.conftest import FakeEmbeddingClient
from tests.search.style_helpers import _engine
from tests.search.view_helpers import ENGINE_MODEL, _build_view, _edit_meta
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
    make_features(20, seed=3, split="development").save(tmp_path / "development")
    model = str(tmp_path / "tree.txt")
    options = ["--folds", "2", "--threads", "1", "--extra", str(tmp_path / "train")]
    run(["fit", str(tmp_path / "train"), "--output", model, *options])
    run(["evaluate", model, str(tmp_path / "development")])
    assert "cross-validation" in caplog.text and "fusion" in caplog.text
    with pytest.raises(ValueError, match="split 'test'"):
        run(["evaluate", model, str(tmp_path / "train"), "--split", "test"])
