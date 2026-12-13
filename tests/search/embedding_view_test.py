"""The additional embedding view, index generations and the retrieve/decide split."""

# ruff: noqa: F811  (tree_files is a fixture imported from styles_test)

import asyncio
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lean_explore.models import Declaration
from lean_explore.search import generations
from lean_explore.search.deciders import DeciderSettings, OpenRouterDecider
from lean_explore.search.embedding_view import (
    EmbeddingView,
    build_embedding_view,
    view_text,
)
from lean_explore.search.engine import PendingSearch, SearchEngine
from lean_explore.search.styles import SearchStyleError
from lean_explore.search.text_index import (
    TEXT_INDEX_FILES,
    TextIndex,
    build_text_index,
)
from lean_explore.search.tree_ranker import (
    ALL_FEATURES,
    FEATURES,
    UNSEEN_PACKAGE,
    VIEW_FEATURES,
    TreeModel,
    ViewSpec,
    candidate_positions,
    model_meta_path,
    write_model_meta,
)
from tests.search.conftest import (
    EMBEDDING_DIMENSION,
    FakeEmbeddingClient,
    SearchData,
    fake_embed,
)
from tests.search.styles_test import (
    CountingTransport,
    FakeDecider,
    _declaration,
    _engine,
    _names,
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


class TestPackageFeature:
    """The package feature uses the codes the model was trained with."""

    def test_model_must_record_its_packages(self, tmp_path):
        """A model that reads the feature without its vocabulary is refused."""
        path = _train(tmp_path, list(FEATURES), "package", "with_package.txt")
        with pytest.raises(ValueError, match="does not record the packages"):
            TreeModel(path)
        write_model_meta(path, packages=["Mathlib", "Std"])
        model = TreeModel(path)
        assert model.uses_package
        # A new package sorts in between and shifts the text index's codes.
        np.testing.assert_array_equal(
            model.package_map(["Init", "Mathlib", "Physlib", "Std"]),
            [UNSEEN_PACKAGE, 0, UNSEEN_PACKAGE, 1],
        )

    def test_model_without_the_feature_needs_no_map(self, tree_files):
        """Other models leave the text index's codes alone."""
        model = TreeModel(tree_files / "tree_ranker.txt")
        assert model.uses_package is False and model.package_map(["A"]) is None

    async def test_features_carry_training_codes(
        self, search_data, tree_files, tmp_path
    ):
        """The package column holds training codes, and -1 for unseen packages."""
        text_index = TextIndex(tree_files / "text_index")
        trained = list(reversed(text_index.packages))[1:]
        path = _train(tmp_path, list(FEATURES), "package", "with_package.txt")
        write_model_meta(path, packages=trained)
        engine = _engine(search_data, tree_files, tree_model_path=path)
        try:
            engine.preload("tree")
            stage = engine._first_stages["tree"]
            channels, vector = await stage.channels("Nat", 20, 20)
            positions, x = stage.features("Nat", channels, vector, None)
        finally:
            await engine.close()
        column = x[:, FEATURES.index("package")]
        names = [text_index.packages[c] for c in text_index.package_codes[positions]]
        expected = [trained.index(n) if n in trained else UNSEEN_PACKAGE for n in names]
        np.testing.assert_array_equal(column, expected)
        assert UNSEEN_PACKAGE in expected and max(expected) > 0


class TypeRecordingDecider(FakeDecider):
    """A decider that reads what only a Declaration has."""

    async def decide(self, query, candidates):
        """Fail, as a custom decider would, on anything but a Declaration."""
        for candidate in candidates:
            assert isinstance(candidate, Declaration)
            assert candidate.__table__.name == Declaration.__tablename__
        return await super().decide(query, candidates)


class TestRetrieveAndDecide:
    """retrieve() followed by decide() is one search."""

    async def test_split_equals_one_search(self, search_data, tree_files):
        """The two halves give a whole search's results; deciders get Declarations."""
        whole_decider = TypeRecordingDecider(top_n=4)
        split_decider = TypeRecordingDecider(top_n=4)
        whole = _engine(search_data, tree_files, whole_decider)
        split = _engine(search_data, tree_files, split_decider)
        try:
            expected = await whole.search("Nat", bm25_k=20, ranking="tree+jev", limit=3)
            tree = await whole.search("Nat", bm25_k=20, ranking="tree", limit=4)
            pending = await split.retrieve(
                "Nat", bm25_k=20, ranking="tree+jev", limit=3
            )
            assert split_decider.calls == []
            assert isinstance(pending, PendingSearch)
            # The decider's whole head is kept for it, beyond the limit.
            assert [d.name for d, _ in pending.candidates] == [r.name for r in tree]
            assert all(isinstance(d, Declaration) for d, _ in pending.candidates)
            final = await split.decide(pending)
        finally:
            await whole.close()
            await split.close()
        assert [r.name for r in final] == [r.name for r in expected]
        assert [r.name for r in final] != [r.name for r in tree[:3]]
        assert split_decider.calls == whole_decider.calls != []

    async def test_decide_uses_the_decider_the_search_started_with(
        self, search_data, tree_files
    ):
        """A decider that becomes unavailable meanwhile neither fails nor is skipped."""
        first = FakeDecider(top_n=4)
        engine = _engine(search_data, tree_files, first)
        try:
            pending = await engine.retrieve(
                "Nat", bm25_k=20, ranking="tree+jev", limit=3
            )
            # The API key is removed between the two halves.
            first.reason = "no API key"
            engine._deciders["jev"] = FakeDecider(reason="no API key")
            final = await engine.decide(pending)
        finally:
            await engine.close()
        assert pending.ranking == "tree+jev" and pending.decider is first
        assert len(first.calls) == 1 and len(final) == 3

    async def test_a_search_that_fell_back_stays_fallen_back(
        self, search_data, tree_files
    ):
        """A decider that becomes available meanwhile is not called for it."""
        decider = FakeDecider(reason="no API key")
        engine = _engine(search_data, tree_files, decider, default_ranking="tree+jev")
        try:
            pending = await engine.retrieve("Nat", bm25_k=20, limit=3)
            tree = await _names(engine, "Nat", ranking="tree", limit=3)
            decider.reason = None  # The key arrives between the two halves.
            final = await engine.decide(pending)
        finally:
            await engine.close()
        assert pending.ranking == "tree" and pending.decider is None
        assert decider.calls == [] and [r.name for r in final] == tree

    async def test_decide_without_a_decider_only_cuts(self, search_data, tree_files):
        """Styles without a decision model return their results unchanged."""
        decider = FakeDecider()
        engine = _engine(search_data, tree_files, decider)
        try:
            whole = await _names(engine, "Nat", ranking="tree", limit=2)
            pending = await engine.retrieve("Nat", bm25_k=20, ranking="tree", limit=2)
            final = await engine.decide(pending)
            empty = await engine.decide(await engine.retrieve("  ", ranking="tree"))
        finally:
            await engine.close()
        assert [r.name for r in final] == whole and decider.calls == []
        assert len(pending.candidates) == 2 and empty == []

    async def test_failed_decision_keeps_the_order(self, search_data, tree_files):
        """A failing decision model leaves the first half's order."""
        engine = _engine(search_data, tree_files, FakeDecider(status="timeout"))
        try:
            pending = await engine.retrieve(
                "Nat", bm25_k=20, ranking="tree+jev", limit=5
            )
            final = await engine.decide(pending)
        finally:
            await engine.close()
        assert [r.name for r in final] == [d.name for d, _ in pending.candidates[:5]]


class TestPackageAliases:
    """Old package names match their new ones in every style, unless switched off."""

    @pytest.mark.parametrize("ranking", ["fusion", "reranker", "tree", "tree+jev"])
    async def test_same_filter_in_every_style(
        self, search_data, tree_files, ranking, monkeypatch
    ):
        """An old name finds the renamed package; literal filtering finds nothing."""
        aliased = _engine(search_data, tree_files, FakeDecider())
        monkeypatch.setenv("LEAN_EXPLORE_PACKAGE_ALIASES", "0")
        literal = _engine(search_data, tree_files, FakeDecider())
        options = {"ranking": ranking, "packages": ["PhysLean"], "limit": 5}
        try:
            assert aliased.package_aliases and not literal.package_aliases
            found = await aliased.search("SpaceTime", bm25_k=20, **options)
            nothing = await literal.search("SpaceTime", bm25_k=20, **options)
            exact = await literal.search(
                "SpaceTime", bm25_k=20, **{**options, "packages": ["Physlib"]}
            )
        finally:
            await aliased.close()
            await literal.close()
        assert found and all(r.module.startswith("Physlib.") for r in found)
        assert nothing == []
        assert [r.name for r in exact] == [r.name for r in found]

    def test_argument_overrides_the_environment(self, search_data, monkeypatch):
        """The constructor argument wins over the variable."""
        monkeypatch.setenv("LEAN_EXPLORE_PACKAGE_ALIASES", "0")
        engine = _engine(search_data, package_aliases=True)
        assert engine.package_aliases is True


class TestClosingAndDeadlines:
    """A cancelled close still closes the database; the caller's deadline holds."""

    async def test_cancelled_sole_close_still_closes_the_database(self, search_data):
        """The one shutdown disposes the database whatever happens to the caller."""
        import threading

        class Database:
            disposed = 0

            async def dispose(self):
                self.disposed += 1

        engine = _engine(search_data)
        real, database = engine.engine, Database()
        engine.engine = database
        release = threading.Event()
        busy = asyncio.ensure_future(engine._in_worker(release.wait, 5))
        await asyncio.sleep(0.05)

        closing = asyncio.ensure_future(engine.close())
        await asyncio.sleep(0.05)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert database.disposed == 0  # Still waiting for the worker.
        release.set()
        await busy
        await asyncio.wrap_future(engine._closing)

        assert database.disposed == 1
        await engine.close()  # Nothing more to do, and nothing done twice.
        assert database.disposed == 1
        await real.dispose()

    async def test_close_disposes_the_real_database(self, search_data, tree_files):
        """After close() the connection pool holds no connection."""
        engine = _engine(search_data, tree_files)
        assert await _names(engine, "Nat.add", ranking="tree")
        await engine.close()
        assert engine.engine.pool.checkedout() == 0
        assert engine.engine.pool.checkedin() == 0

    async def test_caller_deadline_holds_while_the_http_loop_is_blocked(
        self, monkeypatch
    ):
        """A busy background loop cannot make the caller wait past its timeout."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        decider = OpenRouterDecider(DeciderSettings(), transport=CountingTransport())
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"
        http = decider._http
        http._loop.call_soon_threadsafe(time.sleep, 0.8)
        await asyncio.sleep(0.05)
        started = time.monotonic()
        try:
            with pytest.raises(asyncio.TimeoutError):
                await http.post(decider.settings.endpoint, {}, {}, 0.2)
            waited = time.monotonic() - started
        finally:
            await asyncio.sleep(0.8)
            await decider.aclose()
        assert waited < 0.3


def test_update_removes_the_view_with_the_text_index(tmp_path):
    """A view is outdated whenever the text index is."""
    from lean_explore.extract.update import remove_text_index

    for name in ("text_index", "embedding_view", "bm25_name_raw"):
        (tmp_path / name).mkdir()
    remove_text_index(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bm25_name_raw"]


def test_engine_default_view_path(search_data):
    """Without configuration the view is looked for beside the FAISS index."""
    engine = SearchEngine(
        db_url=search_data.db_url,
        embedding_client=FakeEmbeddingClient(),
        data_directory=search_data.directory,
    )
    assert engine.embedding_view_path == search_data.directory / "embedding_view"
