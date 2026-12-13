"""The package feature, the retrieve/decide split, package aliases and closing."""


# ruff: noqa: F811  (tree_files is a fixture imported from styles_test)

import asyncio
import time

import numpy as np
import pytest

from lean_explore.models import Declaration
from lean_explore.search.deciders import DeciderSettings, OpenRouterDecider
from lean_explore.search.engine import PendingSearch, SearchEngine
from lean_explore.search.text_index import (
    TextIndex,
)
from lean_explore.search.tree_ranker import (
    FEATURES,
    UNSEEN_PACKAGE,
    TreeModel,
    write_model_meta,
)
from tests.search.conftest import (
    FakeEmbeddingClient,
)
from tests.search.styles_test import (
    CountingTransport,
    FakeDecider,
    _declaration,
    _engine,
    _names,
    tree_files,  # noqa: F401  (a fixture, used by name)
)
from tests.search.view_helpers import (
    _train,
)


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
