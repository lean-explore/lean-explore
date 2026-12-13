"""Tests for search styles: the text index, the tree ranker, deciders, fallbacks."""

import asyncio
import json
import logging
import math
import shutil
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import numpy as np
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from lean_explore.models import Declaration
from lean_explore.search import generations
from lean_explore.search import packages as packages_module
from lean_explore.search.deciders import (
    CircuitBreaker,
    DeciderSettings,
    Decision,
    OpenRouterDecider,
    decision_document,
)
from lean_explore.search.engine import SearchEngine
from lean_explore.search.packages import resolve_packages
from lean_explore.search.query_forms import FORMS, classify
from lean_explore.search.stages import TreeStage
from lean_explore.search.styles import STYLES, SearchStyleError, get_style
from lean_explore.search.text_index import (
    SOURCE_CHARS,
    DeclarationText,
    TextIndex,
    build_text_index,
    declarations_fingerprint,
    kind_of,
    statement,
    title,
    tokens,
)
from lean_explore.search.trace import capture_search_trace
from lean_explore.search.tree_ranker import FEATURES, TreeModel
from tests.search.conftest import (
    DECLARATIONS,
    FakeEmbeddingClient,
    FakeRerankerClient,
    SearchData,
)

ENVIRONMENT = (
    "LEAN_EXPLORE_RANKING",
    "LEAN_EXPLORE_TEXT_INDEX",
    "LEAN_EXPLORE_TREE_MODEL",
    "LEAN_EXPLORE_TREE_DENSE_DEPTH",
    "JEV_OPENROUTER_API_KEY",
    "OPENROUTER_API_KEY",
    "LEAN_EXPLORE_JEV_MODEL",
    "LEAN_EXPLORE_JEV_TIMEOUT",
    "LEAN_EXPLORE_JEV_TOP_N",
)
QUERIES = (
    "Nat.add",
    "adding two naturals in either order gives one sum",
    "prime divides product",
    "hash map insert",
    "∀ a b : ℕ, a + b = b + a",
    "List.map length",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    """No style, path or key settings leak in from the environment."""
    for variable in ENVIRONMENT:
        monkeypatch.delenv(variable, raising=False)


def _rows(search_data: SearchData) -> list[DeclarationText]:
    """Every fixture declaration as the text index reads it."""
    engine = create_engine(search_data.db_url.replace("+aiosqlite", ""))
    with Session(engine) as session:
        rows = [
            DeclarationText(
                id=d.id,
                name=d.name,
                module=d.module,
                docstring=d.docstring,
                source_text=d.source_text,
                informalization=d.informalization,
                dependencies=d.dependencies,
            )
            for d in session.scalars(select(Declaration).order_by(Declaration.id))
        ]
    engine.dispose()
    return rows


@pytest.fixture(scope="session")
def tree_files(search_data: SearchData, tmp_path_factory) -> Path:
    """A text index of the fixture and a small tree model.

    The model is trained on synthetic rows to prefer exact name matches, then
    dense similarity and name coverage, so its rankings are predictable. Like
    the production model, it leaves out the package feature.
    """
    lightgbm = pytest.importorskip("lightgbm")
    directory = tmp_path_factory.mktemp("tree")
    build_text_index(_rows(search_data), directory / "text_index")
    names = [feature for feature in FEATURES if feature != "package"]
    generator = np.random.default_rng(0)
    x = generator.random((4000, len(names)))
    exact = names.index("exact_name")
    x[:, exact] = generator.random(4000) < 0.1
    y = (
        3 * x[:, exact]
        + x[:, names.index("dense_sim")]
        + x[:, names.index("name_cover_query")]
    )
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
    booster.save_model(str(directory / "tree_ranker.txt"))
    return directory


class FakeDecider:
    """A decider that reverses its candidates, or fails with a given status."""

    name = "jev"

    def __init__(self, top_n: int = 3, status: str = "ok", reason=None, scores=None):
        """Configure the answer."""
        self.top_n = top_n
        self.status = status
        self.reason = reason
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def available(self):
        """Why the decider cannot run, if set."""
        return self.reason

    async def decide(self, query, candidates):
        """Score later candidates higher, so the head comes back reversed."""
        self.calls.append((query, [c.name for c in candidates]))
        if self.status != "ok":
            return Decision(scores=None, status=self.status, latency_ms=3.0)
        scores = self.scores or [float(i) for i in range(len(candidates))]
        return Decision(scores=scores, status="ok", latency_ms=3.0, cost=0.0001)


def _replace(row: DeclarationText, **changes) -> DeclarationText:
    """A copy of a row with some fields changed."""
    import dataclasses

    return dataclasses.replace(row, **changes)


class RaisingDecider:
    """A decider that breaks its contract and raises."""

    name = "jev"
    top_n = 3

    def available(self):
        """It claims to be able to run."""
        return None

    async def decide(self, query, candidates):
        """Fail the way a buggy provider client would."""
        raise AttributeError("'list' object has no attribute 'get'")


def _engine(search_data, tree_files=None, decider=None, **options) -> SearchEngine:
    """A SearchEngine over the fixture with fake models."""
    if tree_files is not None:
        options.setdefault("text_index_path", tree_files / "text_index")
        options.setdefault("tree_model_path", tree_files / "tree_ranker.txt")
    return SearchEngine(
        db_url=search_data.db_url,
        embedding_client=FakeEmbeddingClient(),
        reranker_client=FakeRerankerClient(),
        data_directory=search_data.directory,
        deciders={"jev": decider} if decider else None,
        **options,
    )


def tree_files_model(directory: Path) -> Path:
    """A directory with a copy of the session's small tree model."""
    shutil.copy(tree_files_model.source / "tree_ranker.txt", directory)
    return directory


@pytest.fixture(autouse=True)
def _tree_model_source(request):
    """Let tree_files_model find the session's model when a test uses it."""
    if "tree_files" in request.fixturenames or request.node.get_closest_marker(
        "needs_tree_files"
    ):
        tree_files_model.source = request.getfixturevalue("tree_files")


@pytest.fixture
async def tree_engine(search_data, tree_files) -> AsyncIterator[SearchEngine]:
    """An engine that can run every style, with a fake decider."""
    engine = _engine(search_data, tree_files, FakeDecider())
    yield engine
    await engine.close()


async def _names(engine: SearchEngine, query: str, **options) -> list[str]:
    """Search with depths that fit the small dataset; return names."""
    results = await engine.search(query, **{"bm25_k": 20, **options})
    return [result.name for result in results]


def _reference_features(query, channels, positions, similarities, rows):
    """The offline training code's feature loop, written out per candidate."""
    bags = []
    dependents: Counter = Counter()
    for row in rows:
        bag = Counter()
        for token in [*tokens(row.name), row.name.lower()]:
            bag[token] += 3
        bag.update(tokens(row.docstring or ""))
        bag.update(tokens((row.source_text or "")[:SOURCE_CHARS]))
        bags.append(bag)
        try:
            for dependency in __import__("json").loads(row.dependencies or "[]"):
                dependents[dependency] += 1
        except ValueError:
            pass
    present = Counter(token for bag in bags for token in bag)

    def idf_of(token):
        if token not in present:
            return 0.0
        return math.log(1 + (len(bags) - present[token] + 0.5) / (present[token] + 0.5))

    packages = sorted({(row.module or "").split(".")[0] for row in rows})
    depth = channels.depth
    query_tokens = tokens(query)
    qset = set(query_tokens) | {part.lower() for part in query.split()}
    qwords = set(query_tokens)
    dense = set(channels.dense_positions.tolist())
    drank = {d: r for r, d in enumerate(channels.dense_positions.tolist())}
    bm = dict(zip(channels.text_positions.tolist(), channels.text_scores.tolist()))
    brank = {d: r for r, d in enumerate(channels.text_positions.tolist())}
    nm = channels.name_scores
    nrank = {d: r for r, d in enumerate(sorted(nm, key=lambda d: -nm[d]))}
    qidf = sum(idf_of(t) for t in qset) or 1.0
    ql = query.strip().lower()
    qlen = max(len(qset), 1)
    form = FORMS.index(classify(query))
    symbols = sum(ch in "⊢∀∃→↔≤≥≠∈∉⊆∑∏λ:=()" for ch in query) / max(len(query), 1)
    miss_n, miss_s = len(nm) + 1, depth + 1
    x = np.zeros((len(positions), len(FEATURES)), dtype=np.float32)
    for j, d in enumerate(positions.tolist()):
        row = rows[d]
        low = row.name.lower()
        parts = set(tokens(row.name))
        st = set(tokens(statement(row.source_text)[:SOURCE_CHARS]))
        row_title = title(row.informalization)
        ts = set(tokens(row_title))
        both = len(qwords & ts)
        dr, br, nr = drank.get(d, depth), brank.get(d, depth), nrank.get(d)
        x[j, :16] = (
            float(similarities[j]),
            dr,
            d in dense,
            bm.get(d, 0.0),
            br,
            d in bm,
            1 / (60 + dr) + 1 / (60 + br),
            low == ql,
            low.rsplit(".", 1)[-1] == ql,
            len(qset & parts) / qlen,
            len(qset & parts) / max(len(parts), 1),
            ql in low,
            len(qset & st) / qlen,
            sum(idf_of(t) for t in qset & st) / qidf,
            len(qset & set(tokens(row.informalization or ""))) / qlen,
            len(qset & set(tokens(row.docstring or ""))) / qlen,
        )
        x[j, 16:22] = (
            row.name.count("."),
            len(statement(row.source_text)),
            len(row.informalization or ""),
            bool(row.docstring),
            kind_of(row.source_text),
            math.log1p(dependents.get(row.name, 0)),
        )
        x[j, 26:30] = (
            row_title == ql.strip(" .?"),
            both / max(len(qwords), 1),
            both / max(len(ts), 1),
            len(ts),
        )
        x[j, 36:40] = (
            nm.get(d, 0.0),
            nr if nr is not None else depth,
            nr is not None,
            1 / ((nr + 1) if nr is not None else miss_n)
            + 1 / ((dr + 1) if d in dense else miss_s),
        )
        x[j, 40] = packages.index((row.module or "").split(".")[0])
    x[:, 22:26] = (len(query_tokens), len(query), symbols, form)
    sim, b25 = x[:, 0], x[:, 3]
    top = np.sort(sim)[::-1]
    tenth = top[min(9, len(top) - 1)]
    x[:, 30] = sim - top[0]
    x[:, 31] = sim - tenth
    x[:, 32] = (sim - sim.mean()) / (sim.std() + 1e-6)
    x[:, 33] = b25 / (b25.max() + 1e-6)
    x[:, 34] = top[0] - tenth
    x[:, 35] = np.log1p(x[:, 1])
    return x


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
        import shutil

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


class TestStyleResolution:
    """Which style runs, and what happens when one cannot."""

    def test_presets(self):
        """The documented presets exist with the documented stages."""
        assert set(STYLES) == {
            "fusion",
            "reranker",
            "tree",
            "tree+reranker",
            "tree+jev",
        }
        assert get_style("reranker").reranker and not get_style("tree").reranker
        assert get_style("tree+jev").decider == "jev"

    async def test_package_default_is_reranker(self, search_data):
        """Without settings, searches run the reranker style, as before."""
        engine = _engine(search_data)
        try:
            assert engine.default_ranking == "reranker"
            with capture_search_trace() as trace:
                await engine.search("Nat.add", bm25_k=20)
            assert trace.ranking == "reranker"
            assert trace.score_kind == "reranker_combined"
        finally:
            await engine.close()

    async def test_unknown_style(self, search_data):
        """An unknown style is an error naming the choices."""
        engine = _engine(search_data)
        try:
            with pytest.raises(SearchStyleError, match="tree\\+jev"):
                await engine.search("Nat.add", bm25_k=20, ranking="best")
        finally:
            await engine.close()

    async def test_requested_style_must_run(self, search_data, tmp_path):
        """A requested tree style without its files is an error."""
        engine = _engine(search_data, tree_model_path=tmp_path / "missing.txt")
        try:
            with pytest.raises(SearchStyleError, match="cannot run"):
                await engine.search("Nat.add", bm25_k=20, ranking="tree")
        finally:
            await engine.close()

    async def test_text_index_of_another_database(
        self, search_data, tree_files, tmp_path
    ):
        """A text index built from other declarations cannot run the tree."""
        build_text_index(_rows(search_data)[:-1], tmp_path / "text_index")
        engine = _engine(
            search_data, tree_files, text_index_path=tmp_path / "text_index"
        )
        try:
            assert "another database" in engine.unavailable(get_style("tree"))
            with pytest.raises(SearchStyleError, match="another database"):
                await engine.search("Nat.add", bm25_k=20, ranking="tree")
        finally:
            await engine.close()

    @pytest.mark.parametrize(
        "change",
        [
            {"name": "Renamed.declaration"},
            {"module": "Std.Moved"},
            {"source_text": "theorem changed : True := trivial"},
            {"informalization": "**Changed.** Another description."},
            {"same length": "source_text"},
            {"same length": "informalization"},
            {"dependencies": '["Nat.succ", "Some.other.declaration"]'},
            {"docstring": "A docstring nobody had written."},
        ],
    )
    async def test_text_index_of_a_changed_database(
        self, search_data, tree_files, tmp_path, change
    ):
        """Same ids but another name, module or text: still another database."""
        rows = _rows(search_data)
        if field := change.get("same length"):
            text = getattr(rows[0], field)
            swapped = text[:-3] + ("dog" if text[-3:] != "dog" else "cat")
            assert len(swapped) == len(text) and swapped != text
            change = {field: swapped}
        rows[0] = _replace(rows[0], **change)
        build_text_index(rows, tmp_path / "text_index")
        engine = _engine(
            search_data, tree_files, text_index_path=tmp_path / "text_index"
        )
        try:
            assert "another database" in engine.unavailable(get_style("tree"))
        finally:
            await engine.close()

    async def test_fingerprint_agrees_on_unusual_text(self, tmp_path):
        """The index and the database agree on NULs, non-ASCII text and NULLs."""
        from sqlalchemy.ext.asyncio import create_async_engine

        from lean_explore.extract.index import build_text_index as extract_index
        from lean_explore.models import Base

        database = tmp_path / "lean_explore.db"
        sync = create_engine(f"sqlite:///{database}")
        Base.metadata.create_all(sync)
        with Session(sync) as session:
            session.add_all(
                [
                    Declaration(
                        id=1,
                        name="A.nul",
                        module="A.B",
                        source_text="theorem A.nul : True := trivial",
                        source_link="https://example.org/a",
                        informalization="**Nul.** before\x00after",
                    ),
                    Declaration(
                        id=2,
                        name="A.unicode",
                        module="A.B",
                        source_text="theorem A.unicode : ∀ x : ℕ, x = x := rfl",
                        source_link="https://example.org/b",
                        docstring="ℕ ≤ ℝ, 𝔸",
                        informalization=None,
                    ),
                ]
            )
            session.commit()
        sync.dispose()
        url = f"sqlite+aiosqlite:///{database}"
        async_engine = create_async_engine(url)
        await extract_index(async_engine, output_directory=tmp_path)
        await async_engine.dispose()
        engine = SearchEngine.__new__(SearchEngine)
        engine.db_url = url

        recorded = TextIndex(tmp_path / "text_index").fingerprint
        assert recorded == engine._database_fingerprint()

    def _broken(self, tree_files, tmp_path, what) -> dict:
        """Engine options with one of the tree's files unusable."""
        text_index = tmp_path / "text_index"
        shutil.copytree(tree_files / "text_index", text_index)
        files = generations.current(text_index)
        model = tmp_path / "tree_ranker.txt"
        shutil.copy(tree_files / "tree_ranker.txt", model)
        if what == "format":
            meta = json.loads((files / "meta.json").read_text())
            (files / "meta.json").write_text(json.dumps({**meta, "format": 99}))
        elif what == "missing file":
            (files / "bm25_weights.npz").unlink()
        elif what == "corrupt file":
            (files / "static.npy").write_bytes(b"not an array")
        elif what == "model":
            model.write_text("this is not a LightGBM model\n")
        return {"text_index_path": text_index, "tree_model_path": model}

    @pytest.mark.parametrize(
        "what", ["format", "missing file", "corrupt file", "model"]
    )
    async def test_default_falls_back_when_files_cannot_be_loaded(
        self, search_data, tree_files, tmp_path, what, caplog
    ):
        """Files that exist but do not load make the default fall back."""
        engine = _engine(
            search_data,
            default_ranking="tree",
            **self._broken(tree_files, tmp_path, what),
        )
        try:
            with caplog.at_level(logging.WARNING), capture_search_trace() as trace:
                first = await engine.search("Nat.add", bm25_k=20)
            with capture_search_trace() as again:
                await engine.search("Nat.add", bm25_k=20)
            reason = engine.unavailable(get_style("tree"))
        finally:
            await engine.close()

        assert first and trace.ranking == "reranker" and again.ranking == "reranker"
        assert "using reranker" in caplog.text
        assert reason

    @pytest.mark.parametrize("what", ["format", "corrupt file", "model"])
    async def test_requested_style_reports_files_that_cannot_be_loaded(
        self, search_data, tree_files, tmp_path, what
    ):
        """A requested tree style over unusable files is a style error."""
        engine = _engine(search_data, **self._broken(tree_files, tmp_path, what))
        try:
            with pytest.raises(SearchStyleError, match="cannot run"):
                await engine.search("Nat.add", bm25_k=20, ranking="tree")
            with pytest.raises(SearchStyleError, match="cannot run"):
                engine.preload("tree")
            assert await engine.search("Nat.add", bm25_k=20)  # The default works.
        finally:
            await engine.close()

    async def test_lightgbm_that_cannot_be_loaded(
        self, search_data, tree_files, monkeypatch
    ):
        """An installed LightGBM that fails to import falls back too."""
        import lightgbm

        def broken(*args, **kwargs):
            raise OSError("libgomp.so.1: cannot open shared object file")

        monkeypatch.setattr(lightgbm, "Booster", broken)
        engine = _engine(search_data, tree_files, default_ranking="tree")
        try:
            with capture_search_trace() as trace:
                await engine.search("Nat.add", bm25_k=20)
        finally:
            await engine.close()

        assert trace.ranking == "reranker"

    async def test_requested_decider_needs_a_key(self, search_data, tree_files):
        """tree+jev without an API key is an error when requested."""
        engine = _engine(search_data, tree_files)
        try:
            with pytest.raises(SearchStyleError, match="JEV_OPENROUTER_API_KEY"):
                await engine.search("Nat.add", bm25_k=20, ranking="tree+jev")
        finally:
            await engine.close()

    async def test_default_falls_back_to_tree(self, search_data, tree_files, caplog):
        """A server default of tree+jev without a key runs tree, with a warning."""
        engine = _engine(
            search_data,
            tree_files,
            FakeDecider(reason="no key"),
            default_ranking="tree+jev",
        )
        try:
            with caplog.at_level(logging.WARNING), capture_search_trace() as trace:
                await engine.search("Nat.add", bm25_k=20)
        finally:
            await engine.close()

        assert trace.ranking == "tree"
        assert "using tree" in caplog.text

    async def test_default_falls_back_to_reranker(self, search_data, tmp_path):
        """A server default of tree without its files runs reranker."""
        engine = _engine(
            search_data, text_index_path=tmp_path / "none", default_ranking="tree"
        )
        try:
            with capture_search_trace() as trace:
                await engine.search("Nat.add", bm25_k=20)
        finally:
            await engine.close()

        assert trace.ranking == "reranker"

    async def test_default_from_environment(self, search_data, monkeypatch):
        """LEAN_EXPLORE_RANKING sets the default style."""
        monkeypatch.setenv("LEAN_EXPLORE_RANKING", "fusion")
        engine = _engine(search_data)
        try:
            engine._reranker_client.calls.clear()
            with capture_search_trace() as trace:
                await engine.search("Nat.add", bm25_k=20)
        finally:
            await engine.close()

        assert trace.ranking == "fusion"
        assert engine._reranker_client.calls == []

    def test_invalid_environment(self, search_data, monkeypatch):
        """An unknown style in LEAN_EXPLORE_RANKING fails at startup."""
        monkeypatch.setenv("LEAN_EXPLORE_RANKING", "fastest")

        with pytest.raises(SearchStyleError):
            _engine(search_data)

    def test_paths_from_environment(self, search_data, monkeypatch, tmp_path):
        """Text index and model paths can be set by environment variables."""
        monkeypatch.setenv("LEAN_EXPLORE_TEXT_INDEX", str(tmp_path / "t"))
        monkeypatch.setenv("LEAN_EXPLORE_TREE_MODEL", str(tmp_path / "m.txt"))
        engine = _engine(search_data)

        assert engine.text_index_path == tmp_path / "t"
        assert engine.tree_model_path == tmp_path / "m.txt"

    def test_paths_default_to_data_directory(self, search_data):
        """Without settings, the files are looked for in the data directory."""
        engine = _engine(search_data)

        assert engine.text_index_path == search_data.directory / "text_index"
        assert engine.tree_model_path == search_data.directory / "tree_ranker.txt"


class TestPackages:
    """Old package names in filters."""

    def test_aliases(self):
        """Old names are kept and their current names added, without repeats."""
        assert resolve_packages(["PhysLean", "Mathlib", "HepLean"]) == [
            "PhysLean",
            "Physlib",
            "Mathlib",
            "HepLean",
        ]
        assert resolve_packages(["lean4"]) == ["lean4", "Init", "Std", "Lean"]
        assert resolve_packages(["Physlib", "PhysLean"]) == ["Physlib", "PhysLean"]

    def test_no_filter(self):
        """No packages means no filter."""
        assert resolve_packages(None) is None
        assert resolve_packages([]) is None


def _declaration(i: int) -> Declaration:
    return Declaration(
        id=i,
        name=f"Decl{i}",
        module="Mathlib.Test",
        source_text=f"/-- doc -/\ntheorem Decl{i} : x = x := rfl",
        informalization=f"**Decl {i}.** Description {i}.",
    )


@pytest.fixture
def jev(monkeypatch):
    """Build an OpenRouterDecider whose HTTP calls go to a handler."""
    monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
    requests: list[httpx.Request] = []
    built: list[OpenRouterDecider] = []

    def build(handler, **settings) -> OpenRouterDecider:
        async def record(request):
            requests.append(request)
            response = handler(request)
            return await response if asyncio.iscoroutine(response) else response

        decider = OpenRouterDecider(
            DeciderSettings(**settings), transport=httpx.MockTransport(record)
        )
        decider.requests = requests
        built.append(decider)
        return decider

    yield build
    for decider in built:
        decider.close()


class CountingTransport(httpx.AsyncBaseTransport):
    """A transport that answers every request and counts what happens to it."""

    def __init__(self):
        """Nothing has happened yet."""
        self.requests = 0
        self.closes = 0
        self.threads: set[str] = set()

    async def handle_async_request(self, request):
        """Answer as Jev would."""
        self.requests += 1
        self.threads.add(threading.current_thread().name)
        response = _answer(request)
        return httpx.Response(200, content=response.content)

    async def aclose(self):
        """Count the close."""
        self.closes += 1


def _answer(request: httpx.Request, cost: float = 0.0002) -> httpx.Response:
    import json

    body = json.loads(request.content)
    answers = {key: {"noul": 1.0 / (1 + int(key[1:]))} for key in body["questions"]}
    return httpx.Response(200, json={"answers": answers, "usage": {"cost": cost}})


class TestOpenRouterDecider:
    """The Jev decider's requests, answers and failures."""

    async def test_request_and_scores(self, jev):
        """One listwise request with zero data retention; one score each."""
        import json

        decider = jev(_answer)
        decision = await decider.decide(
            "x equals x", [_declaration(1), _declaration(2)]
        )

        assert decision.status == "ok"
        assert decision.scores == [1.0, 0.5]
        assert decision.cost == 0.0002
        (request,) = decider.requests
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test-key"
        assert str(request.url) == "https://openrouter.ai/api/v1/systemone"
        assert body["model"] == "jev-1.14"
        assert body["provider"] == {"zdr": True}
        assert body["state"]["query"] == "x equals x"
        assert set(body["state"]["candidates"]) == {"c00", "c01"}
        assert body["questions"]["c01"]["type"] == "noul"
        assert "c01" in body["questions"]["c01"]["instructions"]
        assert "Lean 4" in body["questions"]["c01"]["instructions"]

    async def test_retries_once_on_server_error(self, jev):
        """A 5xx is retried once."""
        responses = iter([httpx.Response(502), None])

        def handler(request):
            response = next(responses)
            return response if response is not None else _answer(request)

        decider = jev(handler)
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "ok" and len(decider.requests) == 2

    async def test_client_error_is_not_retried(self, jev):
        """A 4xx other than 408 and 429 fails at once."""
        decider = jev(lambda request: httpx.Response(400))
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.scores is None and decision.status == "http_400"
        assert len(decider.requests) == 1

    async def test_timeout(self, jev):
        """A slow answer is abandoned at the total timeout."""

        async def slow(request):
            await asyncio.sleep(0.5)
            return _answer(request)

        decider = jev(slow, timeout_s=0.2)
        started = time.monotonic()
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "timeout" and decision.scores is None
        assert time.monotonic() - started < 0.45

    async def test_timeout_stops_the_request(self, jev):
        """At the deadline the request itself is cancelled, not just left."""
        state = {"cancelled": False, "finished": False}

        async def slow(request):
            try:
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            state["finished"] = True
            return _answer(request)

        decider = jev(slow, timeout_s=0.1)
        decision = await decider.decide("q", [_declaration(1)])
        await asyncio.sleep(0.05)

        assert decision.status == "timeout"
        assert state == {"cancelled": True, "finished": False}
        await asyncio.sleep(0.6)
        assert not state["finished"]

    async def test_slow_stream_is_cut_at_the_total_deadline(self, jev):
        """An answer that keeps trickling in still ends at the deadline.

        Each chunk arrives well within any per-read timeout; only a deadline
        on the whole request stops it.
        """
        state = {"chunks": 0, "closed": False}

        class Trickle(httpx.AsyncByteStream):
            async def __aiter__(self):
                while True:
                    state["chunks"] += 1
                    yield b" "
                    await asyncio.sleep(0.02)

            async def aclose(self):
                state["closed"] = True

        decider = jev(
            lambda request: httpx.Response(200, stream=Trickle()), timeout_s=0.2
        )
        started = time.monotonic()
        decision = await decider.decide("q", [_declaration(1)])
        elapsed = time.monotonic() - started
        chunks = state["chunks"]
        await asyncio.sleep(0.2)

        assert decision.status == "timeout" and elapsed < 0.45
        assert state["closed"] and state["chunks"] == chunks

    async def test_cancelling_a_decision_cancels_the_request(self, jev):
        """A cancelled search leaves no request behind and no stuck probe."""
        state = {"cancelled": False}

        async def slow(request):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        decider = jev(slow, timeout_s=2.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(0.05)
        assert state["cancelled"] and decider.breaker.admit() is not None

    @pytest.mark.parametrize(
        "payload",
        [
            {"answers": {"c00": {"noul": 0.7}}, "usage": ["bad"]},
            {"answers": {"c00": {"noul": 0.7}}, "usage": {"cost": "free"}},
            {"answers": {"c00": {"noul": 0.7}}, "usage": {"cost": float("inf")}},
            {"answers": {"c00": {"noul": 0.7}}},
        ],
    )
    async def test_odd_usage_does_not_lose_the_scores(self, jev, payload):
        """Usage of an unexpected shape costs the cost figure, not the answer."""
        text = json.dumps(payload).replace("Infinity", "1e999")
        decider = jev(lambda request: httpx.Response(200, content=text))

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "ok" and decision.scores == [0.7]
        assert decision.cost is None

    @pytest.mark.parametrize(
        "payload",
        [
            ["not", "an", "object"],
            {"answers": ["c00"]},
            {"answers": {"c00": 0.7}},
            {"answers": {"c00": {"noul": "high"}}},
            {"answers": {"c00": {"noul": True}}},
            {"answers": {"c00": {"noul": None}}},
            {"answers": {"c00": {"noul": 1e999}}},
        ],
    )
    async def test_answers_of_the_wrong_shape(self, jev, payload):
        """Any answer without a finite number per candidate is an error."""
        text = json.dumps(payload).replace("Infinity", "1e999")
        decider = jev(lambda request: httpx.Response(200, content=text))

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "error" and decision.scores is None

    async def test_unexpected_exception_is_an_error(self, jev, caplog):
        """An exception of no expected kind still yields a Decision."""

        def explode(request):
            raise RuntimeError("secret query words")

        decider = jev(explode)
        with caplog.at_level(logging.DEBUG):
            decision = await decider.decide("secret query words", [_declaration(1)])

        assert decision.status == "error" and decision.scores is None
        assert "RuntimeError" in caplog.text and "secret" not in caplog.text

    def test_event_loops_come_and_go_with_one_client(self, monkeypatch):
        """Many asyncio.run lifecycles share one client, closed exactly once."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        transport = CountingTransport()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        before = threading.active_count()

        statuses = [
            asyncio.run(decider.decide("q", [_declaration(1)])).status for _ in range(5)
        ]

        assert statuses == ["ok"] * 5 and transport.requests == 5
        assert transport.threads == {"lean-explore-decider"}
        assert threading.active_count() == before + 1 and transport.closes == 0
        decider.close()
        assert transport.closes == 1 and threading.active_count() == before
        decider.close()
        assert transport.closes == 1

    async def test_aclose_closes_the_client_and_ends_decisions(self, monkeypatch):
        """After aclose the client is closed and decisions keep the order."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        transport = CountingTransport()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"

        await decider.aclose()
        after = await decider.decide("q", [_declaration(1)])

        assert transport.closes == 1 and transport.requests == 1
        assert after.status == "error" and after.scores is None

    async def test_close_cancels_requests_in_flight(self, jev):
        """Closing while a request is out cancels it and returns promptly."""
        state = {"cancelled": False}

        async def slow(request):
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        decider = jev(slow, timeout_s=3.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        started = time.monotonic()
        await decider.aclose()
        decision = await task

        assert state["cancelled"] and time.monotonic() - started < 1.0
        assert decision.scores is None

    async def test_cancelling_the_caller_after_close_still_cancels(
        self, jev, monkeypatch
    ):
        """A caller's own cancellation is never taken for shutdown.

        Also once the decider is closed, and without asking the task whether
        it is being cancelled, which only Python 3.11 and later can answer
        (the built-in Task cannot be made to forget it, so the source is
        checked instead).
        """
        import inspect

        from lean_explore.search import deciders

        assert ".cancelling" not in inspect.getsource(deciders)
        assert '"cancelling"' not in inspect.getsource(deciders)

        async def slow(request):
            await asyncio.sleep(5)

        decider = jev(slow, timeout_s=3.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        decider._http._closed = True  # As close() sets it, before it cancels.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

        decider._http._closed = False
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(decider.decide("q", [_declaration(1)]), 0.05)

    async def test_close_is_an_error_not_a_cancellation(self, jev, monkeypatch):
        """A request that close() ends reports a failure, and its task ends."""

        async def slow(request):
            await asyncio.sleep(5)

        decider = jev(slow, timeout_s=3.0)
        task = asyncio.ensure_future(decider.decide("q", [_declaration(1)]))
        await asyncio.sleep(0.05)
        await decider.aclose()

        decision = await task
        assert decision.status == "error" and decision.scores is None

    def test_requests_racing_close_are_drained_or_refused(self):
        """No request slips past close(): one client, closed, no thread left."""
        from lean_explore.search.deciders import DeciderClosed, _HttpLoop

        class Slow(CountingTransport):
            async def handle_async_request(self, request):
                self.requests += 1
                await asyncio.sleep(5)

        before = threading.active_count()
        for _ in range(25):
            transport = Slow()
            http = _HttpLoop(transport)
            outcomes: list[str] = []
            barrier = threading.Barrier(9)

            async def call(http=http):
                try:
                    await http.post("https://example.invalid/", {}, {}, 3.0)
                except DeciderClosed:
                    return "closed"
                return "answered"

            def caller(barrier=barrier, outcomes=outcomes, call=call):
                barrier.wait()
                outcomes.append(asyncio.run(call()))

            threads = [threading.Thread(target=caller) for _ in range(8)]
            for thread in threads:
                thread.start()
            barrier.wait()
            started = time.monotonic()
            http.close()
            for thread in threads:
                thread.join(4)

            assert outcomes == ["closed"] * 8
            assert time.monotonic() - started < 2.0
            assert transport.closes == (1 if transport.requests else 0)
            assert http._client is None
        assert threading.active_count() == before

    async def test_closing_from_its_own_loop_is_refused(self, monkeypatch):
        """close() on the decider's loop raises at once and closes nothing."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        outcome: dict = {}
        decider = None

        class Reentrant(CountingTransport):
            async def handle_async_request(self, request):
                started = time.monotonic()
                try:
                    decider.close()
                except RuntimeError as error:
                    outcome["error"] = str(error)
                outcome["seconds"] = time.monotonic() - started
                return await super().handle_async_request(request)

        transport = Reentrant()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        decision = await decider.decide("q", [_declaration(1)])

        assert "own background loop" in outcome["error"]
        assert outcome["seconds"] < 0.5 and decision.status == "ok"
        assert transport.closes == 0
        await decider.aclose()
        assert transport.closes == 1

    async def test_never_used_decider_closes_quietly(self, monkeypatch):
        """Closing a decider that made no request starts nothing."""
        before = threading.active_count()
        decider = OpenRouterDecider(DeciderSettings(), transport=CountingTransport())

        await decider.aclose()

        assert threading.active_count() == before

    async def test_one_decider_serves_several_event_loops(self, monkeypatch):
        """Each event loop gets its own connection pool."""
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        decider = OpenRouterDecider(
            DeciderSettings(), transport=httpx.MockTransport(_answer)
        )

        def run():
            return asyncio.run(decider.decide("q", [_declaration(1)])).status

        first = await asyncio.to_thread(run)
        second = await asyncio.to_thread(run)
        here = await decider.decide("q", [_declaration(1)])
        await decider.aclose()

        assert (first, second, here.status) == ("ok", "ok", "ok")

    async def test_malformed_answer(self, jev):
        """An answer missing a candidate is an error."""
        decider = jev(lambda request: httpx.Response(200, json={"answers": {}}))

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "error" and decision.scores is None

    async def test_circuit_opens_after_failures(self, jev):
        """After repeated failures, no request is made until the cooldown ends."""
        decider = jev(lambda request: httpx.Response(400), breaker_failures=2)
        for _ in range(2):
            await decider.decide("q", [_declaration(1)])

        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "circuit_open"
        assert len(decider.requests) == 2

    async def test_recovery_sends_one_probe(self, jev):
        """After the cooldown, concurrent searches make one request, not ten."""
        state = {"fail": True}

        async def handler(request):
            await asyncio.sleep(0.05)
            return httpx.Response(400) if state["fail"] else _answer(request)

        decider = jev(handler, breaker_failures=1, breaker_cooldown_s=0.1)
        await decider.decide("q", [_declaration(1)])
        await asyncio.sleep(0.12)

        decisions = await asyncio.gather(
            *(decider.decide("q", [_declaration(1)]) for _ in range(10))
        )
        statuses = sorted(d.status for d in decisions)
        assert statuses == ["circuit_open"] * 9 + ["http_400"]
        assert len(decider.requests) == 2
        # The failed probe reopened the circuit at once.
        assert (await decider.decide("q", [_declaration(1)])).status == "circuit_open"
        assert len(decider.requests) == 2

        state["fail"] = False
        await asyncio.sleep(0.12)
        decisions = await asyncio.gather(
            *(decider.decide("q", [_declaration(1)]) for _ in range(10))
        )
        assert sorted(d.status for d in decisions) == ["circuit_open"] * 9 + ["ok"]
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"

    async def test_no_key(self, monkeypatch):
        """Without a key the decider is unavailable and decides nothing."""
        decider = OpenRouterDecider(DeciderSettings())

        assert "JEV_OPENROUTER_API_KEY" in decider.available()
        assert (await decider.decide("q", [_declaration(1)])).status == "no_key"

    def test_fallback_key(self, monkeypatch):
        """OPENROUTER_API_KEY is used when JEV_OPENROUTER_API_KEY is unset."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "other")

        assert DeciderSettings().api_key() == "other"
        assert OpenRouterDecider(DeciderSettings()).available() is None

    def test_settings_from_environment(self, monkeypatch):
        """Model, timeout and top_n can be set by environment variables."""
        monkeypatch.setenv("LEAN_EXPLORE_JEV_MODEL", "jev-2")
        monkeypatch.setenv("LEAN_EXPLORE_JEV_TIMEOUT", "1.5")
        monkeypatch.setenv("LEAN_EXPLORE_JEV_TOP_N", "10")
        settings = DeciderSettings.from_env()

        assert (settings.model, settings.timeout_s, settings.top_n) == (
            "jev-2",
            1.5,
            10,
        )

    async def test_logs_never_contain_the_query(self, jev, caplog):
        """Logs record status, latency and cost, never the search text."""
        decider = jev(_answer)
        with caplog.at_level(logging.DEBUG):
            await decider.decide("secret query words", [_declaration(1)])
            failing = jev(lambda request: httpx.Response(500))
            await failing.decide("secret query words", [_declaration(1)])

        assert "status=ok" in caplog.text and "cost=" in caplog.text
        assert "secret" not in caplog.text

    def test_decision_document(self):
        """Name, statement up to :=, and the description, each truncated."""
        declaration = Declaration(
            id=1,
            name="A.b",
            source_text="theorem A.b : " + "x" * 900 + " := rfl",
            informalization="d" * 700,
        )
        name, statement_line, informal = decision_document(declaration).split("\n")

        assert name == "A.b"
        assert (
            statement_line.startswith("theorem A.b : ") and len(statement_line) == 800
        )
        assert informal == "d" * 600


class TestCircuitBreaker:
    """The circuit breaker's states."""

    def test_opens_and_recovers(self):
        """It opens, lets a call through after the cooldown, then closes."""
        breaker = CircuitBreaker(failures=2, cooldown_s=0.05)
        breaker.record(breaker.admit(), False)
        token = breaker.admit()
        assert token is not None
        breaker.record(token, False)
        assert breaker.admit() is None
        time.sleep(0.06)
        probe = breaker.admit()
        assert probe is not None
        breaker.record(probe, True)
        assert breaker.admit() is not None and breaker.admit() is not None

    def test_half_open_admits_one_probe(self):
        """After the cooldown only one caller gets through until it reports."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.05)
        breaker.record(breaker.admit(), False)
        time.sleep(0.06)

        barrier = threading.Barrier(16)
        admitted = []

        def caller():
            barrier.wait()
            admitted.append(breaker.admit())

        threads = [threading.Thread(target=caller) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sum(token is not None for token in admitted) == 1
        assert breaker.admit() is None

    def test_failed_probe_reopens_at_once(self):
        """One failed probe opens the circuit for a whole new cooldown."""
        breaker = CircuitBreaker(failures=3, cooldown_s=0.05)
        for _ in range(3):
            breaker.record(breaker.admit(), False)
        time.sleep(0.06)
        probe = breaker.admit()
        breaker.record(probe, False)

        assert breaker.admit() is None
        time.sleep(0.06)
        probe = breaker.admit()
        assert probe is not None
        breaker.record(probe, True)
        assert breaker.admit() is not None

    def test_abandoned_probe_frees_the_slot(self):
        """A probe that ends without an outcome lets the next caller probe."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.05)
        breaker.record(breaker.admit(), False)
        time.sleep(0.06)
        probe = breaker.admit()
        assert probe is not None and breaker.admit() is None
        breaker.abandon(probe)

        assert breaker.admit() is not None

    def test_probe_keeps_its_slot_for_its_lease(self):
        """A probe with a long deadline is not doubled while it is running."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.02)
        breaker.record(breaker.admit(), False)
        time.sleep(0.03)
        probe = breaker.admit(lease_s=60.0)
        time.sleep(0.1)

        assert probe is not None and breaker.admit(lease_s=60.0) is None
        breaker.record(probe, True)
        assert breaker.admit() is not None

    @pytest.mark.parametrize("late", ["abandon", "failure", "success"])
    def test_expired_probe_cannot_touch_its_successor(self, late):
        """What a replaced probe reports later changes nothing."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.02)
        breaker.record(breaker.admit(), False)
        time.sleep(0.03)
        first = breaker.admit(lease_s=0.05)
        time.sleep(0.06)
        second = breaker.admit(lease_s=60.0)
        assert first is not None and second is not None and first != second

        if late == "abandon":
            breaker.abandon(first)
        else:
            breaker.record(first, late == "success")

        # The second probe still holds the slot, and the circuit is still open.
        assert breaker.admit(lease_s=60.0) is None
        breaker.record(second, True)
        assert breaker.admit() is not None

    def test_expired_probe_still_counts_if_nobody_replaced_it(self):
        """A slow probe's own result is its result until another takes over."""
        breaker = CircuitBreaker(failures=1, cooldown_s=0.02)
        breaker.record(breaker.admit(), False)
        time.sleep(0.03)
        probe = breaker.admit(lease_s=0.01)
        time.sleep(0.03)
        breaker.record(probe, True)

        assert breaker.admit() is not None and breaker.admit() is not None

    def test_calls_from_before_it_opened_do_not_count_later(self):
        """Outcomes of calls admitted before the circuit opened are dropped."""
        breaker = CircuitBreaker(failures=2, cooldown_s=0.03)
        slow, other = breaker.admit(), breaker.admit()
        breaker.record(breaker.admit(), False)
        breaker.record(other, False)  # Opens.
        time.sleep(0.02)
        breaker.record(slow, False)  # Does not restart the cooldown.
        time.sleep(0.02)
        probe = breaker.admit()
        assert probe is not None
        breaker.record(slow, True)  # Does not close it either.
        assert breaker.admit() is None
        breaker.record(probe, True)
        # Closed again: an old failure does not count towards opening it.
        breaker.record(slow, False)
        breaker.record(other, False)
        assert breaker.admit() is not None

    def test_success_resets_the_count(self):
        """Failures separated by a success do not open it."""
        breaker = CircuitBreaker(failures=2, cooldown_s=60)
        breaker.record(breaker.admit(), False)
        breaker.record(breaker.admit(), True)
        breaker.record(breaker.admit(), False)

        assert breaker.admit() is not None


class TestQueryForms:
    """The query-form classifier the ranker was trained with."""

    @pytest.mark.parametrize("query", QUERIES)
    def test_every_query_has_a_form(self, query):
        """Each query is classified into one of the known forms."""
        assert classify(query) in FORMS

    def test_examples(self):
        """Clear cases get the expected form."""
        assert classify("Widget.frob_comm") == "name"
        assert classify("∀ a b : ℕ, a + b = b + a") in {"formal", "goal"}


async def test_concurrent_tree_searches(tree_engine: SearchEngine):
    """Concurrent tree searches each get their own trace and results."""

    async def search(query):
        with capture_search_trace() as trace:
            results = await tree_engine.search(
                query, bm25_k=20, ranking="tree", limit=1
            )
        return results, trace

    (first, first_trace), (second, second_trace) = await asyncio.gather(
        search("Nat.add"), search("List.map")
    )
    assert first[0].name == "Nat.add" and second[0].name == "List.map"
    assert first_trace is not second_trace


async def _longest_pause(work) -> float:
    """Run ``work`` and return the longest the event loop went without a turn."""
    longest = 0.0
    done = False

    async def tick():
        nonlocal longest
        last = time.perf_counter()
        while not done:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            longest = max(longest, now - last)
            last = now

    ticker = asyncio.ensure_future(tick())
    await asyncio.sleep(0.02)
    try:
        await work
    finally:
        done = True
        await ticker
    return longest


async def test_tree_search_leaves_the_event_loop_free(
    tree_engine: SearchEngine, monkeypatch
):
    """Retrieval, features and scoring run off the loop, in worker threads."""
    stage = tree_engine._first_stages["tree"]
    channels, features, score = stage._channels, stage.features, None
    threads: set[str] = set()

    def slow_channels(*arguments):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return channels(*arguments)

    def slow_features(*arguments):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return features(*arguments)

    await _names(tree_engine, "Nat.add", ranking="tree")  # Load everything.
    score = tree_engine.tree_model.score

    def slow_score(x):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return score(x)

    monkeypatch.setattr(stage, "_channels", slow_channels)
    monkeypatch.setattr(stage, "features", slow_features)
    monkeypatch.setattr(tree_engine.tree_model, "score", slow_score)

    pause = await _longest_pause(_names(tree_engine, "Nat.add", ranking="tree"))

    assert len(threads) == 1 and threading.current_thread().name not in threads
    assert next(iter(threads)).startswith("lean-explore-search")
    assert pause < 0.15


async def test_first_tree_search_loads_off_the_event_loop(
    search_data, tree_files, monkeypatch
):
    """The first search checks and loads the tree's files in a worker."""
    from lean_explore.search import engine as engine_module

    loaded_in: list[str] = []

    class SlowTextIndex(TextIndex):
        def __init__(self, directory):
            loaded_in.append(threading.current_thread().name)
            time.sleep(0.3)
            super().__init__(directory)

    monkeypatch.setattr(engine_module, "TextIndex", SlowTextIndex)
    engine = _engine(search_data, tree_files)
    fingerprint = engine._database_fingerprint

    def slow_fingerprint():
        loaded_in.append(threading.current_thread().name)
        time.sleep(0.3)
        return fingerprint()

    monkeypatch.setattr(engine, "_database_fingerprint", slow_fingerprint)
    try:
        pause = await _longest_pause(_names(engine, "Nat.add", ranking="tree"))
    finally:
        await engine.close()

    assert len(loaded_in) == 2
    assert all(name.startswith("lean-explore-search") for name in loaded_in)
    assert pause < 0.15


async def test_concurrent_first_searches_load_once(
    search_data, tree_files, monkeypatch
):
    """Searches that arrive together share one load of the tree's files."""
    from lean_explore.search import engine as engine_module

    loads = []

    class CountingTextIndex(TextIndex):
        def __init__(self, directory):
            loads.append(directory)
            time.sleep(0.1)
            super().__init__(directory)

    monkeypatch.setattr(engine_module, "TextIndex", CountingTextIndex)
    engine = _engine(search_data, tree_files)
    try:
        results = await asyncio.gather(
            *(_names(engine, "Nat.add", ranking="tree") for _ in range(6))
        )
    finally:
        await engine.close()

    assert len(loads) == 1
    assert all(found == results[0] and found for found in results)


def test_ivf_search_does_not_change_the_shared_index(search_data: SearchData):
    """Probe counts are per query: searches in threads never touch the index."""
    import faiss

    from lean_explore.search.indexes import FAISS_PROBE_ALL, SearchIndexes

    generator = np.random.default_rng(0)
    vectors = generator.random((400, 16), dtype=np.float32)
    faiss.normalize_L2(vectors)
    quantizer = faiss.IndexFlatIP(16)
    index = faiss.IndexIVFFlat(quantizer, 16, 20, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add(vectors)
    index.nprobe = 3
    indexes = SearchIndexes(search_data.directory, faiss_nprobe=1)
    indexes._faiss_index = index
    indexes._faiss_id_map = list(range(400))
    exact = faiss.IndexFlatIP(16)
    exact.add(vectors)

    def search(i):
        query = vectors[i]
        approximate = indexes.semantic_candidates(query, 10)
        everything = indexes.semantic_candidates(query, 10, nprobe=FAISS_PROBE_ALL)
        return approximate, everything

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(search, range(200)))

    assert index.nprobe == 3
    for i, (approximate, everything) in enumerate(results):
        _, truth = exact.search(vectors[i : i + 1], 10)
        assert set(everything) == set(truth[0].tolist())
        assert set(approximate) <= set(range(400))
    assert any(set(a) != set(e) for a, e in results)


async def test_searches_during_the_first_load_leave_the_loop_free(
    search_data, tree_files, monkeypatch
):
    """While one search loads the tree's files, others never stall the loop.

    The second and third searches arrive while the first holds the load:
    they wait for it in worker threads, not on the event loop.
    """
    from lean_explore.search import engine as engine_module

    class SlowTextIndex(TextIndex):
        def __init__(self, directory):
            time.sleep(0.35)
            super().__init__(directory)

    monkeypatch.setattr(engine_module, "TextIndex", SlowTextIndex)
    engine = _engine(search_data, tree_files, default_ranking="tree")
    fingerprint = engine._database_fingerprint

    def slow_fingerprint():
        time.sleep(0.2)
        return fingerprint()

    monkeypatch.setattr(engine, "_database_fingerprint", slow_fingerprint)

    async def staggered():
        first = asyncio.ensure_future(_names(engine, "Nat.add", ranking="tree"))
        await asyncio.sleep(0.1)  # The first search is checking or loading now.
        return await asyncio.gather(
            first,
            _names(engine, "Nat.add", ranking="tree"),
            _names(engine, "Nat.add"),  # The default, resolved by fallback rules.
            _names(engine, "Nat.add", ranking="fusion"),
        )

    try:
        pause = await _longest_pause(staggered())
    finally:
        await engine.close()

    assert pause < 0.15


async def test_fusion_search_leaves_the_event_loop_free(search_data, monkeypatch):
    """The default styles' index searches run in worker threads too."""
    engine = _engine(search_data)
    names, semantic = engine.indexes.name_candidates, engine.indexes.semantic_candidates
    threads: set[str] = set()

    def slow_names(*arguments):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return names(*arguments)

    def slow_semantic(*arguments, **options):
        threads.add(threading.current_thread().name)
        time.sleep(0.25)
        return semantic(*arguments, **options)

    monkeypatch.setattr(engine.indexes, "name_candidates", slow_names)
    monkeypatch.setattr(engine.indexes, "semantic_candidates", slow_semantic)
    try:
        pause = await _longest_pause(_names(engine, "Nat.add"))
    finally:
        await engine.close()

    assert threads and all(t.startswith("lean-explore-search") for t in threads)
    assert pause < 0.15


class TestClosing:
    """Closing an engine releases what it started."""

    async def test_close_stops_threads_and_deciders(self, search_data, tree_files):
        """The worker threads end, the decider is closed, searches fail."""

        class Closable(FakeDecider):
            closed = 0

            async def aclose(self):
                self.closed += 1

        decider = Closable()
        engine = _engine(search_data, tree_files, decider)
        assert await _names(engine, "Nat.add", ranking="tree+jev")
        assert any(
            t.name.startswith("lean-explore-search") for t in threading.enumerate()
        )

        await engine.close()
        await engine.close()

        assert decider.closed == 1
        assert not any(
            t.name.startswith("lean-explore-search") for t in threading.enumerate()
        )
        with pytest.raises(RuntimeError, match="closed"):
            await engine.search("Nat.add", bm25_k=20)

    async def test_first_searches_share_one_decider(
        self, search_data, tree_files, monkeypatch
    ):
        """Concurrent first uses build one decider, and close() closes it."""
        from lean_explore.search import engine as engine_module

        built: list[FakeDecider] = []

        class Closable(FakeDecider):
            closed = 0

            async def aclose(self):
                self.closed += 1

        def make(name):
            time.sleep(0.05)  # Long enough for every thread to get here.
            built.append(Closable())
            return built[-1]

        monkeypatch.setattr(engine_module, "make_decider", make)
        engine = _engine(search_data, tree_files)
        barrier = threading.Barrier(8)

        def first_use():
            barrier.wait()
            return engine.decider("jev")

        got = await asyncio.gather(*(asyncio.to_thread(first_use) for _ in range(8)))
        await engine.close()

        assert len(built) == 1 and all(decider is built[0] for decider in got)
        assert built[0].closed == 1
        with pytest.raises(RuntimeError, match="closed"):
            engine.decider("other")
        assert len(built) == 1

    async def test_cancelled_close_still_finishes(self, search_data, monkeypatch):
        """A close() that times out leaves the one shutdown running.

        The worker is busy, so the first close() cannot finish; once the
        worker is released, the decider is closed exactly once, with or
        without another close(), and no thread is left.
        """
        monkeypatch.setenv("JEV_OPENROUTER_API_KEY", "test-key")
        before = set(threading.enumerate())
        transport = CountingTransport()
        decider = OpenRouterDecider(DeciderSettings(), transport=transport)
        assert (await decider.decide("q", [_declaration(1)])).status == "ok"
        engine = _engine(search_data, decider=decider)
        release = threading.Event()
        busy = asyncio.ensure_future(engine._in_worker(release.wait, 5))
        await asyncio.sleep(0.05)

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(engine.close(), 0.1)
        assert transport.closes == 0
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(engine.close(), 0.1)
        release.set()
        await engine.close()
        await engine.close()
        await busy

        assert transport.closes == 1
        deadline = time.monotonic() + 2
        while set(threading.enumerate()) - before and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        left = {thread.name for thread in set(threading.enumerate()) - before}
        assert not {n for n in left if n.startswith("lean-explore")}

    async def test_abandoned_close_finishes_by_itself(self, search_data):
        """The shutdown ends even if nobody calls close() again."""

        class Closable(FakeDecider):
            closed = 0

            async def aclose(self):
                self.closed += 1

        decider = Closable()
        engine = _engine(search_data, decider=decider)
        release = threading.Event()
        busy = asyncio.ensure_future(engine._in_worker(release.wait, 5))
        await asyncio.sleep(0.05)
        closing = asyncio.ensure_future(engine.close())
        await asyncio.sleep(0.05)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing

        release.set()
        await busy
        deadline = time.monotonic() + 2
        while not decider.closed and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert decider.closed == 1

    async def test_closing_from_a_worker_is_refused(self, search_data):
        """close() in one of the engine's workers raises instead of hanging."""
        engine = _engine(search_data)

        def close_inside():
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="own worker threads"):
                asyncio.run(engine.close())
            return time.monotonic() - started

        assert await engine._in_worker(close_inside) < 0.5
        assert await _names(engine, "Nat.add")  # Still open.
        await engine.close()

    async def test_context_manager(self, search_data):
        """An engine used with ``async with`` is closed on the way out."""
        async with _engine(search_data) as engine:
            assert await _names(engine, "Nat.add")
        with pytest.raises(RuntimeError, match="closed"):
            await engine.search("Nat.add", bm25_k=20)

    async def test_close_waits_off_the_loop_and_cancels_queued_work(self, search_data):
        """Running work finishes, queued work is cancelled, the loop stays free."""
        engine = _engine(search_data)
        engine._worker_count = 1
        release = threading.Event()
        ran: list[int] = []

        def job(i):
            release.wait(0.3)
            ran.append(i)

        tasks = [asyncio.ensure_future(engine._in_worker(job, i)) for i in range(4)]
        await asyncio.sleep(0.05)

        pause = await _longest_pause(engine.close())
        results = await asyncio.gather(*tasks, return_exceptions=True)

        assert ran == [0] and results[0] is None
        assert all(isinstance(r, asyncio.CancelledError) for r in results[1:])
        assert pause < 0.15

    async def test_service_closes_its_engine(self, search_data):
        """Service.close and its context manager close the engine."""
        from lean_explore.search.service import Service

        async with Service(engine=_engine(search_data)) as service:
            assert await service.get_by_id(1) is not None
        with pytest.raises(RuntimeError, match="closed"):
            await service.search("Nat.add")
