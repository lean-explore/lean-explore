"""Tests for resolving search styles, package filters and query forms."""

import json
import logging
import shutil

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from lean_explore.models import Declaration
from lean_explore.search import generations
from lean_explore.search.engine import SearchEngine
from lean_explore.search.packages import resolve_packages
from lean_explore.search.query_forms import FORMS, classify
from lean_explore.search.styles import STYLES, SearchStyleError, get_style
from lean_explore.search.text_index import (
    TextIndex,
    build_text_index,
)
from lean_explore.search.trace import capture_search_trace
from tests.search.style_fixtures import (  # noqa: F401  (autouse fixtures)
    _clean_environment,
    _tree_model_source,
)
from tests.search.style_helpers import (
    QUERIES,
    FakeDecider,
    _engine,
    _replace,
    _rows,
)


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
        engine._reading_engine = engine._make_reading_engine()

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
