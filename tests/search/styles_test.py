"""Tests for search styles: the text index, the tree ranker and the decider stage."""

import asyncio
import logging
import math
import shutil

import numpy as np
import pytest

from lean_explore.search import generations
from lean_explore.search import packages as packages_module
from lean_explore.search.engine import SearchEngine
from lean_explore.search.stages import TreeStage
from lean_explore.search.text_index import (
    TextIndex,
    build_text_index,
    declarations_fingerprint,
    tokens,
)
from lean_explore.search.trace import capture_search_trace
from lean_explore.search.tree_ranker import FEATURES, TreeModel
from tests.search.conftest import (
    DECLARATIONS,
)
from tests.search.style_fixtures import (  # noqa: F401  (autouse fixtures)
    _clean_environment,
    _tree_model_source,
)
from tests.search.style_helpers import (
    QUERIES,
    FakeDecider,
    RaisingDecider,
    _engine,
    _names,
    _reference_features,
    _replace,
    _rows,
    tree_files_model,
)


class TestTextIndex:
    """The text index built from the fixture database."""

    @pytest.fixture
    def text_index(self, tree_files) -> TextIndex:
        """The fixture's text index."""
        return TextIndex(tree_files / "text_index")

    def test_bm25_finds_declarations_by_name_words(self, text_index):
        """BM25 over names, docstrings and source finds the prime lemmas."""
        positions, scores = text_index.bm25({"prime"}, 1000)
        names = {text_index.names[p] for p in positions}

        assert names == {
            name for name, *_ in DECLARATIONS if name.startswith("Nat.Prime")
        }
        assert list(scores) == sorted(scores, reverse=True)

    def test_bm25_depth_truncates(self, text_index):
        """No more than depth declarations come back."""
        positions, _ = text_index.bm25({"nat"}, 3)

        assert len(positions) == 3

    def test_unknown_words_find_nothing(self, text_index):
        """Words outside the vocabulary give an empty channel."""
        positions, scores = text_index.bm25({"zzzz"}, 10)

        assert len(positions) == 0 and len(scores) == 0

    def test_overlap_counts_shared_words(self, text_index, search_data):
        """Vectorized overlaps equal set intersections."""
        rows = _rows(search_data)
        words = {"nat", "add", "prime", "list", "comm"}
        positions = np.arange(len(rows))
        counts = text_index.overlap("name", positions, text_index.columns(words))

        expected = [len(words & set(tokens(row.name))) for row in rows]
        assert counts.tolist() == expected

    def test_attributes(self, text_index, search_data):
        """Kind, dependents and package are stored per declaration."""
        position = text_index.names.index("Nat.add")

        assert text_index.static[position, 4] == 0  # "theorem"
        # The four fixture declarations that list it as a dependency.
        assert text_index.static[position, 5] == pytest.approx(math.log1p(4))
        assert text_index.packages[text_index.package_codes[position]] == "Init"

    def test_records_which_database_it_fits(self, text_index, search_data):
        """The fingerprint covers all the text the index was built from."""

        def fingerprint(rows):
            return declarations_fingerprint(
                (
                    r.id,
                    r.name,
                    r.module,
                    r.docstring,
                    r.source_text,
                    r.informalization,
                    r.dependencies,
                )
                for r in rows
            )

        rows = _rows(search_data)
        last = rows[-1]
        assert text_index.fingerprint == fingerprint(rows)
        assert fingerprint(rows[:-1]) != fingerprint(rows)
        swapped = "".join(reversed(last.source_text))  # Same length, other text.
        variants = [
            _replace(last, name=last.name + "'"),
            _replace(last, module="Elsewhere.Module"),
            _replace(last, source_text=swapped),
            _replace(last, informalization=(last.informalization or "") + "."),
            _replace(last, docstring="cat" if last.docstring != "cat" else "dog"),
            _replace(last, dependencies='["Some.other.declaration"]'),
        ]
        prints = {fingerprint([*rows[:-1], variant]) for variant in variants}
        assert len(prints | {fingerprint(rows)}) == len(variants) + 1
        # Values cannot run into one another.
        assert declarations_fingerprint([(1, "ab", "c")]) != declarations_fingerprint(
            [(1, "a", "bc")]
        )
        assert declarations_fingerprint([(1, None, "")]) != declarations_fingerprint(
            [(1, "", None)]
        )

    def test_rejects_other_formats(self, tree_files, tmp_path):
        """An index written by another version is refused."""
        copy = tmp_path / "text_index"
        shutil.copytree(tree_files / "text_index", copy)
        (generations.current(copy) / "meta.json").write_text('{"format": 99}')

        with pytest.raises(ValueError, match="format"):
            TextIndex(copy)


class TestTreeFeatures:
    """The tree ranker's features equal the training code's."""

    @pytest.mark.parametrize("query", QUERIES)
    async def test_features_match_reference(
        self, tree_engine: SearchEngine, search_data, query
    ):
        """Every feature of every candidate matches the per-candidate loop."""
        stage = TreeStage(tree_engine)
        channels, query_vector = await stage.channels(query, 1000, 20)
        positions, x = stage.features(query, channels, query_vector, None)
        ids = tree_engine.text_index.declaration_ids[positions].tolist()
        similarities = tree_engine.indexes.semantic_vectors(ids) @ query_vector

        expected = _reference_features(
            query, channels, positions, similarities, _rows(search_data)
        )
        assert x.shape == (len(positions), len(FEATURES))
        assert len(positions) > 0
        np.testing.assert_allclose(x, expected, rtol=1e-5, atol=1e-6)

    async def test_package_filter_drops_candidates(self, tree_engine: SearchEngine):
        """Only candidates from the filter's packages are featurized."""
        stage = TreeStage(tree_engine)
        channels, query_vector = await stage.channels("Nat.add", 1000, 20)
        positions, x = stage.features("Nat.add", channels, query_vector, ["Mathlib"])
        packages = tree_engine.text_index.packages

        assert len(positions) > 0
        assert {packages[int(code)] for code in x[:, -1]} == {"Mathlib"}

    def test_model_must_use_known_features(self, tmp_path):
        """A model naming a feature this version does not compute is refused."""
        lightgbm = pytest.importorskip("lightgbm")
        x = np.random.default_rng(0).random((200, 2))
        booster = lightgbm.train(
            {"objective": "regression", "verbose": -1, "min_data_in_leaf": 5},
            lightgbm.Dataset(x, x[:, 0], feature_name=["dense_sim", "bogus"]),
            num_boost_round=2,
        )
        booster.save_model(str(tmp_path / "model.txt"))

        with pytest.raises(ValueError, match="bogus"):
            TreeModel(tmp_path / "model.txt")


class TestTreeStyles:
    """End-to-end searches with the tree styles."""

    async def test_exact_name_first(self, tree_engine: SearchEngine):
        """The exact name ranks first."""
        assert (await _names(tree_engine, "Nat.add", ranking="tree"))[0] == "Nat.add"

    async def test_limit(self, tree_engine: SearchEngine):
        """No more than limit results come back."""
        assert len(await _names(tree_engine, "Nat", ranking="tree", limit=4)) == 4

    async def test_package_filter(self, tree_engine: SearchEngine):
        """A package filter keeps only that package's declarations."""
        found = await _names(
            tree_engine, "hash map insert", ranking="tree", packages=["Std"]
        )

        assert found and all(name.startswith("Std.") for name in found)

    @pytest.mark.parametrize("ranking", ["tree", "reranker", "fusion"])
    async def test_old_package_names(self, tree_engine: SearchEngine, ranking):
        """PhysLean and HepLean filters find Physlib declarations."""
        for package in ("PhysLean", "HepLean"):
            found = await _names(
                tree_engine, "space time", ranking=ranking, packages=[package]
            )

            assert found == ["Physlib.SpaceTime"]

    @pytest.mark.parametrize("ranking", ["tree", "reranker", "fusion"])
    async def test_renamed_package_still_matches_its_old_name(
        self, tree_engine: SearchEngine, ranking, monkeypatch
    ):
        """A dataset from before a rename keeps answering its own name.

        Here the fixture's Std plays the old name of a package since renamed:
        the filter must still find the Std modules the dataset has.
        """
        monkeypatch.setitem(packages_module.PACKAGE_ALIASES, "Std", ("StdNext",))

        found = await _names(
            tree_engine, "hash map insert", ranking=ranking, packages=["Std"]
        )

        assert found and all(name.startswith("Std.") for name in found)

    async def test_database_decides_the_package(self, search_data, tmp_path):
        """A declaration the text index files under another package is dropped.

        The index here says every declaration is in Std; the database knows
        better, so a Std filter returns only what really is in Std.
        """
        rows = [_replace(row, module="Std.Moved") for row in _rows(search_data)]
        build_text_index(rows, tmp_path / "text_index")
        engine = _engine(
            search_data,
            tree_files_model(tmp_path),
            text_index_path=tmp_path / "text_index",
        )
        engine._text_index_checked = True  # As if the fingerprint had matched.
        try:
            found = await _names(engine, "Nat add", ranking="tree", packages=["Std"])
            everything = await _names(engine, "Nat add", ranking="tree")
        finally:
            await engine.close()

        assert any(not name.startswith("Std.") for name in everything)
        assert all(name.startswith("Std.") for name in found)

    async def test_trace_records_stages(self, tree_engine: SearchEngine):
        """The trace names the style and times each stage."""
        with capture_search_trace() as trace:
            results = await tree_engine.search("Nat.add", bm25_k=20, ranking="tree")

        assert trace.completed and trace.ranking == "tree"
        assert trace.score_kind == "tree"
        assert trace.candidate_count >= len(results)
        assert trace.features_ms > 0 and trace.tree_ms > 0
        assert set(trace.scores) == {result.id for result in results}

    async def test_tree_with_reranker(self, tree_engine: SearchEngine):
        """tree+reranker reranks the tree's first rerank_top candidates."""
        reranker = tree_engine._reranker_client
        reranker.calls.clear()
        with capture_search_trace() as trace:
            await tree_engine.search(
                "Nat.add", bm25_k=20, ranking="tree+reranker", rerank_top=5
            )

        assert len(reranker.calls) == 1 and len(reranker.calls[0][1]) == 5
        assert trace.score_kind == "reranker_combined"

    async def test_tree_skips_the_reranker(self, tree_engine: SearchEngine):
        """The tree style never calls the cross-encoder."""
        reranker = tree_engine._reranker_client
        reranker.calls.clear()
        await tree_engine.search("Nat.add", bm25_k=20, ranking="tree", rerank_top=25)

        assert reranker.calls == []

    async def test_preload(self, search_data, tree_files):
        """Preloading a tree style loads the text index and the model."""
        engine = _engine(search_data, tree_files)
        try:
            assert engine.preload("tree").name == "tree"
            assert engine._text_index is not None and engine._tree_model is not None
        finally:
            await engine.close()


class TestDeciderStage:
    """The decider reorders the first results and never breaks a search."""

    async def test_reorders_first_results(self, search_data, tree_files):
        """The decider's scores reorder its top_n; later results keep order."""
        decider = FakeDecider(top_n=3)
        engine = _engine(search_data, tree_files, decider)
        try:
            tree = await _names(engine, "Nat", ranking="tree", limit=6)
            with capture_search_trace() as trace:
                decided = await _names(engine, "Nat", ranking="tree+jev", limit=6)
        finally:
            await engine.close()

        assert decider.calls == [("Nat", tree[:3])]
        assert decided == tree[:3][::-1] + tree[3:]
        assert trace.decision_status == "ok" and trace.decision_cost == 0.0001

    async def test_ties_keep_tree_order(self, search_data, tree_files):
        """Equal decider scores leave the tree's order."""
        decider = FakeDecider(top_n=4, scores=[0.5, 0.5, 0.5, 0.5])
        engine = _engine(search_data, tree_files, decider)
        try:
            tree = await _names(engine, "Nat", ranking="tree", limit=6)
            decided = await _names(engine, "Nat", ranking="tree+jev", limit=6)
        finally:
            await engine.close()

        assert decided == tree

    @pytest.mark.parametrize("status", ["timeout", "error", "circuit_open"])
    async def test_failure_keeps_tree_order(self, search_data, tree_files, status):
        """A failed decision returns the tree's results and records why."""
        engine = _engine(search_data, tree_files, FakeDecider(status=status))
        try:
            tree = await _names(engine, "Nat", ranking="tree", limit=6)
            with capture_search_trace() as trace:
                decided = await _names(engine, "Nat", ranking="tree+jev", limit=6)
        finally:
            await engine.close()

        assert decided == tree
        assert trace.decision_status == status

    async def test_raising_decider_keeps_tree_order(
        self, search_data, tree_files, caplog
    ):
        """A decider that raises does not fail the search."""
        engine = _engine(search_data, tree_files, RaisingDecider())
        try:
            tree = await _names(engine, "Nat", ranking="tree", limit=6)
            with caplog.at_level(logging.WARNING), capture_search_trace() as trace:
                decided = await _names(engine, "Nat", ranking="tree+jev", limit=6)
        finally:
            await engine.close()

        assert decided == tree and trace.decision_status == "error"
        assert "AttributeError" in caplog.text and "has no attribute" not in caplog.text

    @pytest.mark.parametrize(
        "scores", [[1.0, float("nan"), 0.5], [1.0, 2.0], ["a", "b", "c"], [None] * 3]
    )
    async def test_unusable_scores_keep_tree_order(
        self, search_data, tree_files, scores
    ):
        """Scores that are missing, not numbers or not finite are ignored."""
        engine = _engine(search_data, tree_files, FakeDecider(top_n=3, scores=scores))
        try:
            tree = await _names(engine, "Nat", ranking="tree", limit=6)
            with capture_search_trace() as trace:
                decided = await _names(engine, "Nat", ranking="tree+jev", limit=6)
        finally:
            await engine.close()

        assert decided == tree and trace.decision_status == "error"

    async def test_cancellation_is_not_swallowed(self, search_data, tree_files):
        """Cancelling a search during the decision cancels it."""

        class Waiting(FakeDecider):
            async def decide(self, query, candidates):
                await asyncio.sleep(30)

        engine = _engine(search_data, tree_files, Waiting())
        try:
            task = asyncio.ensure_future(
                engine.search("Nat", bm25_k=20, ranking="tree+jev")
            )
            await asyncio.sleep(0.3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            await engine.close()

    async def test_results_carry_the_scores_of_the_decider(
        self, search_data, tree_files
    ):
        """Results the decider read have its score as relevance; others none."""
        engine = _engine(
            search_data, tree_files, FakeDecider(top_n=3, scores=[0.2, 0.9, 0.4])
        )
        try:
            results = await engine.search("Nat", ranking="tree+jev", limit=5)
            plain = await engine.search("Nat", ranking="tree", limit=5)
        finally:
            await engine.close()
        assert [r.relevance for r in results] == [0.9, 0.4, 0.2, None, None]
        assert all(r.relevance is None for r in plain)
        assert "relevance" not in results[0].model_dump()

    async def test_decider_sees_top_n_even_with_small_limit(
        self, search_data, tree_files
    ):
        """With limit below top_n, the decider still reorders its full head."""
        decider = FakeDecider(top_n=5)
        engine = _engine(search_data, tree_files, decider)
        try:
            await _names(engine, "Nat", ranking="tree+jev", limit=2)
        finally:
            await engine.close()

        assert len(decider.calls[0][1]) == 5
