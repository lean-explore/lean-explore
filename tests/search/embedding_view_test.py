"""The optional additional embedding view and the search/decide split."""

# ruff: noqa: F811  (tree_files is a fixture imported from styles_test)

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from lean_explore.search.embedding_view import (
    EmbeddingView,
    build_embedding_view,
    view_text,
)
from lean_explore.search.engine import SearchEngine
from lean_explore.search.styles import SearchStyleError
from lean_explore.search.text_index import TextIndex
from lean_explore.search.tree_ranker import (
    ALL_FEATURES,
    FEATURES,
    VIEW_FEATURES,
    TreeModel,
)
from tests.search.conftest import FakeEmbeddingClient, SearchData, fake_embed
from tests.search.styles_test import (
    FakeDecider,
    _engine,
    _names,
    _rows,
    tree_files,  # noqa: F401  (a fixture, used by name)
)

ENGINE_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def _view_model(directory: Path, weight: float = 5.0) -> Path:
    """A small tree model that reads the view: it prefers a high view_sim."""
    lightgbm = pytest.importorskip("lightgbm")
    names = [f for f in ALL_FEATURES if f != "package"]
    generator = np.random.default_rng(1)
    x = generator.random((4000, len(names)))
    y = weight * x[:, names.index("view_sim")] + x[:, names.index("dense_sim")]
    booster = lightgbm.train(
        {
            "objective": "regression",
            "verbose": -1,
            "num_leaves": 15,
            "min_data_in_leaf": 20,
            "seed": 0,
            "deterministic": True,
            "num_threads": 1,
        },
        lightgbm.Dataset(x, y, feature_name=names),
        num_boost_round=60,
    )
    path = directory / "tree_ranker_view.txt"
    booster.save_model(str(path))
    return path


def _build_view(search_data: SearchData, tree_files: Path, output: Path, model: str):
    """A combined view of the fixture, embedded with the fake model."""
    rows = _rows(search_data)
    texts = [
        view_text("combined", r.name, r.source_text, r.informalization) for r in rows
    ]
    build_embedding_view(
        texts,
        lambda batch: np.stack([fake_embed(text) for text in batch]),
        output,
        model=model,
        view="combined",
        max_length=512,
        fingerprint=TextIndex(tree_files / "text_index").fingerprint,
        batch=7,
    )
    return rows, texts


class TestViewFiles:
    """Building and loading a view."""

    def test_view_text(self):
        """A view text holds the name, the statement up to its body, the description."""
        text = view_text(
            "combined", "Foo.bar", "theorem Foo.bar : 1 = 1 := rfl", "One."
        )
        assert text == "Foo.bar\ntheorem Foo.bar : 1 = 1\nOne."
        assert view_text("formal", "Foo.bar", None, "One.") == "Foo.bar\n"
        with pytest.raises(ValueError, match="Unknown embedding view"):
            view_text("other", "a", "b", "c")

    def test_round_trip(self, search_data, tree_files, tmp_path):
        """Vectors come back normalized, in declaration order, whatever the batches."""
        rows, texts = _build_view(search_data, tree_files, tmp_path / "v", "m")
        view = EmbeddingView(tmp_path / "v")
        assert (view.model, view.view, len(view)) == ("m", "combined", len(rows))
        query = fake_embed(texts[3])
        query = query / np.linalg.norm(query)
        positions = np.array([5, 3, 0])
        expected = []
        for position in positions:
            vector = fake_embed(texts[position])
            expected.append(float(vector @ query / np.linalg.norm(vector)))
        np.testing.assert_allclose(
            view.similarities(positions, query), expected, atol=2e-3
        )
        assert view.similarities(np.array([], dtype=np.int64), query).shape == (0,)

    def test_unknown_format_and_incomplete_are_refused(
        self, search_data, tree_files, tmp_path
    ):
        """A view of another format, or cut short, does not load."""
        _build_view(search_data, tree_files, tmp_path / "v", "m")
        meta = json.loads((tmp_path / "v/meta.json").read_text())
        (tmp_path / "v/meta.json").write_text(json.dumps({**meta, "format": 99}))
        with pytest.raises(ValueError, match="format 99"):
            EmbeddingView(tmp_path / "v")
        (tmp_path / "v/meta.json").write_text(json.dumps({**meta, "count": 1}))
        with pytest.raises(ValueError, match="incomplete"):
            EmbeddingView(tmp_path / "v")


class TestViewInTheTree:
    """A tree model that uses the view's features."""

    def test_model_without_view_features_ignores_the_view(self, tree_files):
        """The plain model does not ask for a view."""
        assert TreeModel(tree_files / "tree_ranker.txt").uses_view is False

    async def test_plain_model_never_loads_a_view(self, search_data, tree_files):
        """An engine whose model does not use a view never opens one."""
        engine = _engine(search_data, tree_files, embedding_view_path=Path("/nowhere"))
        try:
            assert await _names(engine, "Nat.add", ranking="tree", limit=5)
            assert engine._embedding_view is None
        finally:
            await engine.close()

    async def test_view_features_change_the_ranking(
        self, search_data, tree_files, tmp_path
    ):
        """With the view, the declaration nearest in the view comes first."""
        rows, texts = _build_view(search_data, tree_files, tmp_path / "v", ENGINE_MODEL)
        model = _view_model(tmp_path)
        assert TreeModel(model).uses_view
        engine = _engine(
            search_data,
            tree_files,
            tree_model_path=model,
            embedding_view_path=tmp_path / "v",
        )
        try:
            names = await _names(engine, texts[4], ranking="tree", limit=5)
            # The view shares the engine's model: no second client is made.
            assert engine.view_embedding_client is None
        finally:
            await engine.close()
        assert names[0] == rows[4].name

    async def test_view_of_another_model_embeds_the_query_with_it(
        self, search_data, tree_files, tmp_path
    ):
        """A view built with another model gets its own query embedding."""
        rows, texts = _build_view(search_data, tree_files, tmp_path / "v", "other")
        other = FakeEmbeddingClient()
        engine = _engine(
            search_data,
            tree_files,
            tree_model_path=_view_model(tmp_path),
            embedding_view_path=tmp_path / "v",
        )
        engine._view_embedding_client = other
        try:
            names = await _names(engine, texts[2], ranking="tree", limit=5)
        finally:
            await engine.close()
        assert other.calls == [[texts[2]]]
        assert names[0] == rows[2].name

    @pytest.mark.parametrize("problem", ["missing", "other database"])
    async def test_unusable_view_makes_tree_styles_unavailable(
        self, search_data, tree_files, tmp_path, problem
    ):
        """A model that needs a view cannot run without a fitting one."""
        if problem == "other database":
            _build_view(search_data, tree_files, tmp_path / "v", ENGINE_MODEL)
            meta = json.loads((tmp_path / "v/meta.json").read_text())
            meta["declarations_fingerprint"] = "0" * 32
            (tmp_path / "v/meta.json").write_text(json.dumps(meta))
        engine = _engine(
            search_data,
            tree_files,
            tree_model_path=_view_model(tmp_path),
            embedding_view_path=tmp_path / "v",
            default_ranking="tree",
        )
        try:
            with pytest.raises(SearchStyleError):
                await _names(engine, "Nat.add", ranking="tree")
            # As a default, the style falls back instead.
            assert await _names(engine, "Nat.add", limit=3)
        finally:
            await engine.close()

    def test_feature_columns(self):
        """The view's features follow the others."""
        assert ALL_FEATURES == FEATURES + VIEW_FEATURES


class TestDecideSplit:
    """search(decide=False) followed by decide() equals one search."""

    async def test_split_equals_one_search(self, search_data, tree_files):
        """The two halves give the results of a whole search."""
        whole_decider, split_decider = FakeDecider(top_n=4), FakeDecider(top_n=4)
        whole = _engine(search_data, tree_files, whole_decider)
        split = _engine(search_data, tree_files, split_decider)
        try:
            expected = await whole.search("Nat", bm25_k=20, ranking="tree+jev", limit=3)
            first = await split.search(
                "Nat", bm25_k=20, ranking="tree+jev", limit=3, decide=False
            )
            assert split_decider.calls == []
            # The decider's whole head is kept for it, beyond the limit.
            assert len(first) == 4
            final = await split.decide("Nat", first, limit=3, ranking="tree+jev")
        finally:
            await whole.close()
            await split.close()
        assert [r.name for r in final] == [r.name for r in expected]
        assert split_decider.calls == whole_decider.calls

    async def test_decide_without_a_decider_only_cuts(self, search_data, tree_files):
        """Styles without a decision model return their results unchanged."""
        decider = FakeDecider()
        engine = _engine(search_data, tree_files, decider)
        try:
            first = await engine.search(
                "Nat", bm25_k=20, ranking="tree", limit=5, decide=False
            )
            final = await engine.decide("Nat", first, limit=2, ranking="tree")
        finally:
            await engine.close()
        assert final == first[:2] and decider.calls == []

    async def test_failed_decision_keeps_the_order(self, search_data, tree_files):
        """A failing decision model leaves the first half's order."""
        engine = _engine(search_data, tree_files, FakeDecider(status="timeout"))
        try:
            first = await engine.search(
                "Nat", bm25_k=20, ranking="tree+jev", limit=5, decide=False
            )
            final = await engine.decide("Nat", first, limit=5, ranking="tree+jev")
        finally:
            await engine.close()
        assert final == first[:5]


def test_update_removes_the_view_with_the_text_index(tmp_path):
    """A view is outdated whenever the text index is."""
    from lean_explore.extract.update import remove_text_index

    for name in ("text_index", "embedding_view", "bm25_name_raw"):
        (tmp_path / name).mkdir()
    remove_text_index(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bm25_name_raw"]
    shutil.rmtree(tmp_path / "bm25_name_raw")


def test_engine_default_view_path(search_data):
    """Without configuration the view is looked for beside the FAISS index."""
    engine = SearchEngine(
        db_url=search_data.db_url,
        embedding_client=FakeEmbeddingClient(),
        data_directory=search_data.directory,
    )
    assert engine.embedding_view_path == search_data.directory / "embedding_view"
