"""Tests for search styles: the text index, the tree ranker, deciders, fallbacks."""

import asyncio
import logging
import math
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


@pytest.fixture
async def tree_engine(search_data, tree_files) -> AsyncIterator[SearchEngine]:
    """An engine that can run every style, with a fake decider."""
    engine = _engine(search_data, tree_files, FakeDecider())
    yield engine
    await engine.engine.dispose()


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
        """The index stores a digest of its declaration ids."""
        from lean_explore.search.text_index import ids_digest

        ids = [row.id for row in _rows(search_data)]
        assert text_index.ids_digest == ids_digest(ids)
        assert ids_digest(reversed(ids)) == ids_digest(ids)
        assert ids_digest(ids[:-1]) != ids_digest(ids)

    def test_rejects_other_formats(self, tree_files, tmp_path):
        """An index written by another version is refused."""
        import shutil

        copy = tmp_path / "text_index"
        shutil.copytree(tree_files / "text_index", copy)
        (copy / "meta.json").write_text('{"format": 99}')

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
            await engine.engine.dispose()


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
            await engine.engine.dispose()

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
            await engine.engine.dispose()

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
            await engine.engine.dispose()

        assert decided == tree
        assert trace.decision_status == status

    async def test_decider_sees_top_n_even_with_small_limit(
        self, search_data, tree_files
    ):
        """With limit below top_n, the decider still reorders its full head."""
        decider = FakeDecider(top_n=5)
        engine = _engine(search_data, tree_files, decider)
        try:
            await _names(engine, "Nat", ranking="tree+jev", limit=2)
        finally:
            await engine.engine.dispose()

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
            await engine.engine.dispose()

    async def test_unknown_style(self, search_data):
        """An unknown style is an error naming the choices."""
        engine = _engine(search_data)
        try:
            with pytest.raises(SearchStyleError, match="tree\\+jev"):
                await engine.search("Nat.add", bm25_k=20, ranking="best")
        finally:
            await engine.engine.dispose()

    async def test_requested_style_must_run(self, search_data, tmp_path):
        """A requested tree style without its files is an error."""
        engine = _engine(search_data, tree_model_path=tmp_path / "missing.txt")
        try:
            with pytest.raises(SearchStyleError, match="cannot run"):
                await engine.search("Nat.add", bm25_k=20, ranking="tree")
        finally:
            await engine.engine.dispose()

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
            await engine.engine.dispose()

    async def test_requested_decider_needs_a_key(self, search_data, tree_files):
        """tree+jev without an API key is an error when requested."""
        engine = _engine(search_data, tree_files)
        try:
            with pytest.raises(SearchStyleError, match="JEV_OPENROUTER_API_KEY"):
                await engine.search("Nat.add", bm25_k=20, ranking="tree+jev")
        finally:
            await engine.engine.dispose()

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
            await engine.engine.dispose()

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
            await engine.engine.dispose()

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
            await engine.engine.dispose()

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
        """Renamed packages map to their current names, without repeats."""
        assert resolve_packages(["PhysLean", "Mathlib", "HepLean"]) == [
            "Physlib",
            "Mathlib",
        ]
        assert resolve_packages(["lean4"]) == ["Init", "Std", "Lean"]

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

    def build(handler, **settings) -> OpenRouterDecider:
        def record(request):
            requests.append(request)
            return handler(request)

        decider = OpenRouterDecider(DeciderSettings(**settings))
        decider._client = httpx.Client(transport=httpx.MockTransport(record))
        decider.requests = requests
        return decider

    return build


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

        def slow(request):
            time.sleep(0.5)
            return _answer(request)

        decider = jev(slow, timeout_s=0.2)
        started = time.monotonic()
        decision = await decider.decide("q", [_declaration(1)])

        assert decision.status == "timeout" and decision.scores is None
        assert time.monotonic() - started < 0.45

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
        breaker.record(False)
        assert breaker.allow()
        breaker.record(False)
        assert not breaker.allow()
        time.sleep(0.06)
        assert breaker.allow()
        breaker.record(True)
        assert breaker.allow()

    def test_success_resets_the_count(self):
        """Failures separated by a success do not open it."""
        breaker = CircuitBreaker(failures=2, cooldown_s=60)
        breaker.record(False)
        breaker.record(True)
        breaker.record(False)

        assert breaker.allow()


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
