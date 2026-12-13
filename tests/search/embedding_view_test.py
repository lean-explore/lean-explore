"""The additional embedding view and index generations."""


# ruff: noqa: F811  (tree_files is a fixture imported from styles_test)

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lean_explore.search import generations
from lean_explore.search.embedding_view import (
    EmbeddingView,
    view_text,
)
from lean_explore.search.styles import SearchStyleError
from lean_explore.search.text_index import (
    TEXT_INDEX_FILES,
    TextIndex,
    build_text_index,
)
from lean_explore.search.tree_ranker import (
    ALL_FEATURES,
    FEATURES,
    VIEW_FEATURES,
    TreeModel,
    ViewSpec,
    candidate_positions,
    model_meta_path,
)
from tests.search.conftest import (
    EMBEDDING_DIMENSION,
    FakeEmbeddingClient,
    fake_embed,
)
from tests.search.styles_test import (
    _engine,
    _names,
    _rows,
    tree_files,  # noqa: F401  (a fixture, used by name)
)
from tests.search.view_helpers import ENGINE_MODEL, _build_view, _edit_meta, _view_model


class TestViewFiles:
    """Building and loading a view."""

    def test_view_text(self):
        """A view text holds the name, the statement up to its body, the description."""
        source = "theorem Foo.bar : 1 = 1 := rfl"
        text = view_text("combined", "Foo.bar", source, "One.")
        assert text == "Foo.bar\ntheorem Foo.bar : 1 = 1\nOne."
        assert view_text("formal", "Foo.bar", None, "One.") == "Foo.bar\n"
        with pytest.raises(ValueError, match="Unknown embedding view"):
            view_text("other", "a", "b", "c")

    @pytest.mark.parametrize(
        ("source", "statement"),
        [
            ("def demo (x : Nat := 0) : Nat := x", "def demo (x : Nat := 0) : Nat"),
            ("def f {a : A} [h : B := c] ⟨x := 1⟩ : T := y", None),
            ("structure S where\n  a : Nat", "structure S where\n  a : Nat"),
            ("def broken (x : Nat := 0 : Nat", "def broken (x : Nat"),
        ],
    )
    def test_statement_ends_at_the_body(self, source, statement):
        """A ``:=`` inside a binder is part of the statement, not its end."""
        if statement is None:
            statement = source.rsplit(" := ", 1)[0]
        assert view_text("formal", "n", source, None) == f"n\n{statement}"

    def test_round_trip(self, search_data, tree_files, tmp_path):
        """Vectors come back normalized, in declaration order, whatever the batches."""
        rows, texts = _build_view(search_data, tree_files, tmp_path / "v", "m")
        view = EmbeddingView(tmp_path / "v")
        assert (view.model, view.view, len(view)) == ("m", "combined", len(rows))
        assert view.dimension == EMBEDDING_DIMENSION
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

    def test_nearest_is_an_exact_search(self, search_data, tree_files, tmp_path):
        """The nearest declarations are the best of all, best first."""
        rows, texts = _build_view(search_data, tree_files, tmp_path / "v", "m")
        view = EmbeddingView(tmp_path / "v")
        query = fake_embed(texts[3])
        everything = view.similarities(np.arange(len(view)), query)
        nearest = view.nearest(query, 5)
        assert nearest[0] == 3 and len(nearest) == 5
        np.testing.assert_allclose(
            everything[nearest], np.sort(everything)[::-1][:5], atol=1e-6
        )
        assert len(view.nearest(query, 10_000)) == len(view)
        assert len(view.nearest(query, 0)) == 0

    def test_unknown_format_and_wrong_shapes_are_refused(
        self, search_data, tree_files, tmp_path
    ):
        """A view of another format, cut short, or of another width does not load."""
        _build_view(search_data, tree_files, tmp_path / "v", "m")
        count = len(EmbeddingView(tmp_path / "v"))
        _edit_meta(tmp_path / "v", format=99)
        with pytest.raises(ValueError, match="format 99"):
            EmbeddingView(tmp_path / "v")
        _edit_meta(tmp_path / "v", format=1, count=1)
        with pytest.raises(ValueError, match="incomplete"):
            EmbeddingView(tmp_path / "v")
        _edit_meta(tmp_path / "v", count=count, dimension=EMBEDDING_DIMENSION + 1)
        with pytest.raises(ValueError, match="dimensions"):
            EmbeddingView(tmp_path / "v")


class TestGenerations:
    """An index is replaced by publishing a new generation, never in place."""

    def test_rebuild_leaves_a_loaded_view_intact(
        self, search_data, tree_files, tmp_path
    ):
        """A reader keeps its vectors while a new view is published beside it."""
        directory = tmp_path / "v"
        _build_view(search_data, tree_files, directory, "m")
        old = EmbeddingView(directory)
        old_files = generations.current(directory)
        before = np.array(old.vectors[:5])

        _build_view(search_data, tree_files, directory, "m2", reverse=True)

        np.testing.assert_array_equal(np.array(old.vectors[:5]), before)
        assert old.model == "m"
        new = EmbeddingView(directory)
        assert new.model == "m2"
        assert not np.array_equal(np.array(new.vectors[:5]), before)
        # One generation is left, and it is not the old one.
        assert generations.current(directory) != old_files
        assert sorted(p.name for p in directory.iterdir()) == sorted(
            [generations.CURRENT, generations.current(directory).name]
        )

    def test_directory_without_generations_is_read_and_replaced(
        self, search_data, tree_files, tmp_path
    ):
        """Files kept directly in the directory load; a build replaces them."""
        _build_view(search_data, tree_files, tmp_path / "built", "m")
        flat = tmp_path / "flat"
        shutil.copytree(generations.current(tmp_path / "built"), flat)
        assert generations.current(flat) == flat
        assert EmbeddingView(flat).model == "m"

        _build_view(search_data, tree_files, flat, "m2")

        assert EmbeddingView(flat).model == "m2"
        assert not (flat / "vectors.npy").exists()
        assert not (flat / "meta.json").exists()

    def test_text_index_is_published_whole(self, search_data, tree_files, tmp_path):
        """A rebuilt text index replaces the old one in one step."""
        directory = tmp_path / "text_index"
        rows = _rows(search_data)
        build_text_index(rows, directory)
        first = generations.current(directory)
        assert sorted(p.name for p in first.iterdir()) == sorted(TEXT_INDEX_FILES)
        loaded = TextIndex(directory)

        build_text_index(rows[:-1], directory)

        assert not first.exists()
        assert len(loaded) == len(rows)  # Already in memory.
        assert len(TextIndex(directory)) == len(rows) - 1
        assert len(list(directory.iterdir())) == 2

    def test_load_follows_a_replacement(self, tmp_path):
        """A reader whose generation disappears reads the new one."""
        directory = tmp_path / "index"
        first = generations.new_generation(directory)
        (first / "value").write_text("1")
        generations.publish(directory, first)
        seen = []

        def loader(files: Path) -> str:
            seen.append(files)
            if len(seen) == 1:  # Replaced while this reader was reading.
                second = generations.new_generation(directory)
                (second / "value").write_text("2")
                generations.publish(directory, second)
            return (files / "value").read_text()

        assert generations.load(directory, loader) == "2"
        assert len(seen) == 2

        def missing(files: Path) -> str:
            return (files / "absent").read_text()

        with pytest.raises(FileNotFoundError):
            generations.load(directory, missing)

    def test_pointer_must_name_a_generation(self, tmp_path):
        """A pointer to anything else is refused."""
        (tmp_path / generations.CURRENT).write_text("../elsewhere\n")
        with pytest.raises(ValueError, match="does not name a generation"):
            generations.current(tmp_path)


class TestViewInTheTree:
    """A tree model that uses the view's features."""

    def test_model_without_view_features_ignores_the_view(self, tree_files):
        """The plain model does not ask for a view."""
        model = TreeModel(tree_files / "tree_ranker.txt")
        assert model.uses_view is False and model.view is None

    def test_view_model_must_record_its_view(self, tmp_path):
        """A model that reads a view without saying which is refused."""
        path = _view_model(tmp_path)
        assert TreeModel(path).view == ViewSpec(
            "combined", ENGINE_MODEL, EMBEDDING_DIMENSION, 0
        )
        model_meta_path(path).unlink()
        with pytest.raises(ValueError, match="does not record which"):
            TreeModel(path)
        model_meta_path(path).write_text('{"format": 1, "embedding_view": {"view": 1}}')
        with pytest.raises(ValueError, match="cannot be read"):
            TreeModel(path)

    async def test_plain_model_never_loads_a_view(self, search_data, tree_files):
        """An engine whose model does not use a view never opens one."""
        engine = _engine(search_data, tree_files, embedding_view_path=Path("/nowhere"))
        try:
            assert await _names(engine, "Nat.add", ranking="tree", limit=5)
            assert engine._embedding_view is None and engine.view_depth == 0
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
            assert engine.view_depth == 0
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
            tree_model_path=_view_model(tmp_path, model="other"),
            embedding_view_path=tmp_path / "v",
        )
        engine._view_embedding_client = other
        try:
            names = await _names(engine, texts[2], ranking="tree", limit=5)
        finally:
            await engine.close()
        # One query to check the model's width when the view loads, then ours.
        assert other.calls == [["size"], [texts[2]]]
        assert names[0] == rows[2].name

    @pytest.mark.parametrize("depth_from", ["model", "environment"])
    async def test_view_retrieval_adds_candidates(
        self, search_data, tree_files, tmp_path, monkeypatch, depth_from
    ):
        """The view's nearest declarations join the other channels' candidates."""
        rows, texts = _build_view(search_data, tree_files, tmp_path / "v", ENGINE_MODEL)
        if depth_from == "environment":
            monkeypatch.setenv("LEAN_EXPLORE_VIEW_DEPTH", "6")
            model = _view_model(tmp_path)
        else:
            model = _view_model(tmp_path, retrieval_depth=6)
        options = {"tree_model_path": model, "embedding_view_path": tmp_path / "v"}
        with_view = _engine(search_data, tree_files, **options)
        monkeypatch.setenv("LEAN_EXPLORE_VIEW_DEPTH", "0")
        without = _engine(search_data, tree_files, **options)
        query = texts[4]
        try:
            for engine in (with_view, without):
                assert engine.preload("tree").name == "tree"
            assert (with_view.view_depth, without.view_depth) == (6, 0)
            stage = with_view._first_stages["tree"]
            channels, _ = await stage.channels(query, 1, 1)
            plain, _ = await without._first_stages["tree"].channels(query, 1, 1)
            view = with_view.embedding_view
            expected = view.nearest(fake_embed(query), 6)
        finally:
            await with_view.close()
            await without.close()
        assert plain.view_positions is None
        np.testing.assert_array_equal(channels.view_positions, expected)
        text_index = TextIndex(tree_files / "text_index")
        candidates = set(candidate_positions(channels, text_index, None).tolist())
        fewer = set(candidate_positions(plain, text_index, None).tolist())
        assert fewer | set(expected.tolist()) == candidates
        assert candidates > fewer

    @pytest.mark.parametrize(
        "problem",
        [
            "missing",
            "other database",
            "other view",
            "other model",
            "other width",
            "query width",
        ],
    )
    async def test_unusable_view_makes_tree_styles_unavailable(
        self, search_data, tree_files, tmp_path, problem
    ):
        """A model that needs a view cannot run without the one it was trained with."""
        directory = tmp_path / "v"
        model = _view_model(tmp_path)
        client = None
        if problem == "other database":
            _build_view(search_data, tree_files, directory, ENGINE_MODEL)
            _edit_meta(directory, declarations_fingerprint="0" * 32)
        elif problem == "other view":
            _build_view(search_data, tree_files, directory, ENGINE_MODEL, view="formal")
        elif problem == "other model":
            _build_view(search_data, tree_files, directory, "another-model")
        elif problem == "other width":
            _build_view(search_data, tree_files, directory, ENGINE_MODEL)
            model = _view_model(tmp_path, dimension=EMBEDDING_DIMENSION + 1)
        elif problem == "query width":
            _build_view(search_data, tree_files, directory, "other")
            model = _view_model(tmp_path, model="other")

            class Narrow:
                async def embed(self, texts, is_query=False):
                    return SimpleNamespace(embeddings=[[0.5] * 3 for _ in texts])

            client = Narrow()
        engine = _engine(
            search_data,
            tree_files,
            tree_model_path=model,
            embedding_view_path=directory,
            default_ranking="tree",
        )
        engine._view_embedding_client = client
        try:
            with pytest.raises(SearchStyleError):
                await _names(engine, "Nat.add", ranking="tree")
            # As a default, the style falls back instead of failing searches.
            assert await _names(engine, "Nat.add", limit=3)
        finally:
            await engine.close()

    async def test_view_model_that_cannot_embed_queries_is_refused(
        self, search_data, tree_files, tmp_path
    ):
        """A query model that fails is found when the view loads, not in a search."""
        _build_view(search_data, tree_files, tmp_path / "v", "other")

        class Failing:
            async def embed(self, texts, is_query=False):
                raise ValueError("Prompt name 'query' not found")

        engine = _engine(
            search_data,
            tree_files,
            tree_model_path=_view_model(tmp_path, model="other"),
            embedding_view_path=tmp_path / "v",
        )
        engine._view_embedding_client = Failing()
        try:
            with pytest.raises(SearchStyleError, match="cannot embed a query"):
                await _names(engine, "Nat.add", ranking="tree")
        finally:
            await engine.close()

    def test_feature_columns(self):
        """The view's features follow the others."""
        assert ALL_FEATURES == FEATURES + VIEW_FEATURES
