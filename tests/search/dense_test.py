"""Tests for exact search on a device and the faster name selection."""

import numpy as np
import pytest

from lean_explore.search import dense
from lean_explore.search.embedding_view import EmbeddingView
from lean_explore.search.indexes import FAISS_PROBE_ALL, SearchIndexes
from lean_explore.search.stages import TreeStage
from tests.search.conftest import SearchData, fake_embed
from tests.search.style_helpers import _engine
from tests.search.view_helpers import _build_view

QUERIES = ["prime number", "Nat.add", "continuous function on a compact set"]


@pytest.fixture
def on_device(monkeypatch):
    """Vectors go to torch's CPU device, which runs the same code as a GPU."""
    pytest.importorskip("torch")
    monkeypatch.setenv("LEAN_EXPLORE_GPU_SEARCH", "1")
    monkeypatch.setattr(dense, "gpu_search_device", lambda needed, what: "cpu")


class TestSetting:
    """LEAN_EXPLORE_GPU_SEARCH and the choice of a device."""

    @pytest.mark.parametrize(
        ("value", "setting"),
        [
            (None, "auto"),
            ("", "auto"),
            ("auto", "auto"),
            ("0", "off"),
            ("off", "off"),
            ("1", "on"),
            ("true", "on"),
        ],
    )
    def test_values(self, monkeypatch, value, setting):
        """Unset means automatic; anything but a refusal asks for the GPU."""
        if value is None:
            monkeypatch.delenv("LEAN_EXPLORE_GPU_SEARCH")
        else:
            monkeypatch.setenv("LEAN_EXPLORE_GPU_SEARCH", value)
        assert dense.gpu_search_setting() == setting

    def test_off_never_asks_for_a_device(self):
        """With the setting off nothing is loaded."""
        assert dense.gpu_search_device(1, "vectors") is None
        assert dense.load_on_gpu(lambda: 1 / 0, 1, "vectors") is None

    def test_no_cuda_device(self, monkeypatch):
        """Without CUDA the CPU path is used, whatever the setting."""
        torch = pytest.importorskip("torch")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        for value in ("auto", "1"):
            monkeypatch.setenv("LEAN_EXPLORE_GPU_SEARCH", value)
            assert dense.gpu_search_device(1, "vectors") is None

    def test_not_enough_memory(self, monkeypatch):
        """Vectors that do not fit beside a margin stay on the CPU."""
        torch = pytest.importorskip("torch")
        monkeypatch.setenv("LEAN_EXPLORE_GPU_SEARCH", "auto")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (3 * 2**30, 8 * 2**30))
        assert dense.gpu_search_device(2 * 2**30, "vectors") is None
        assert dense.gpu_search_device(2**29, "vectors") == "cuda"

    def test_failed_copy_falls_back(self, on_device):
        """A device that cannot take the vectors leaves the CPU path."""
        text = np.array([["a"]])
        assert dense.load_on_gpu(lambda: text, 1, "vectors") is None


class TestDeviceMatrix:
    """Exact search over a matrix on a device."""

    @pytest.mark.parametrize("kind", [np.float32, np.float16])
    def test_matches_numpy(self, kind):
        """Nearest rows and similarities equal the plain matrix product."""
        pytest.importorskip("torch")
        generator = np.random.default_rng(0)
        rows = generator.standard_normal((500, 16)).astype(kind)
        query = generator.standard_normal(16).astype(np.float32)
        matrix = dense.DeviceMatrix(rows, "cpu")
        expected = rows.astype(np.float32) @ query

        scores, positions = matrix.nearest(query, 20)
        chosen = np.array([7, 3, 499, 3])

        assert len(matrix) == 500
        assert positions.tolist() == np.argsort(-expected)[:20].tolist()
        np.testing.assert_allclose(scores, expected[positions], rtol=1e-5)
        np.testing.assert_allclose(
            matrix.similarities(chosen, query), expected[chosen], rtol=1e-5
        )
        assert len(matrix.nearest(query, 10_000)[1]) == 500
        assert len(matrix.nearest(query, 0)[1]) == 0
        assert matrix.similarities(np.array([], dtype=np.int64), query).shape == (0,)

    def test_other_types_are_refused(self):
        """Only the two precisions the files use are loaded."""
        pytest.importorskip("torch")
        with pytest.raises(ValueError, match="float32 or float16"):
            dense.DeviceMatrix(np.zeros((2, 2), dtype=np.float64), "cpu")


class TestIndexesOnDevice:
    """The informalization embeddings searched on a device."""

    @pytest.mark.parametrize("query", QUERIES)
    def test_exact_search_matches_faiss(self, search_data, on_device, query):
        """The same declarations with the same similarities as FAISS finds."""
        vector = fake_embed(query).tolist()
        plain = SearchIndexes(search_data.directory)
        indexes = SearchIndexes(search_data.directory)
        assert indexes.use_gpu() and indexes.use_gpu()
        assert not plain._device_checked

        expected = plain.semantic_candidates(vector, 5, nprobe=FAISS_PROBE_ALL)
        found = indexes.semantic_candidates(vector, 5, nprobe=FAISS_PROBE_ALL)

        assert found.keys() == expected.keys()
        for declaration_id, similarity in expected.items():
            assert found[declaration_id] == pytest.approx(similarity, abs=1e-5)
        everything = indexes.semantic_candidates(vector, 1000, nprobe=FAISS_PROBE_ALL)
        assert len(everything) == indexes.faiss_index.ntotal

    def test_similarities_match_stored_vectors(self, search_data, on_device):
        """Similarities equal the product with the vectors read back."""
        indexes = SearchIndexes(search_data.directory)
        ids = [3, 1, 10_000, 2]
        query = fake_embed("prime number")
        expected = indexes.semantic_vectors(ids) @ query
        np.testing.assert_allclose(
            indexes.semantic_similarities(ids, query), expected, atol=1e-6
        )
        assert indexes.use_gpu()
        found = indexes.semantic_similarities(ids, query)
        np.testing.assert_allclose(found, expected, atol=1e-5)
        assert found[2] == 0.0

    def test_approximate_search_stays_with_faiss(
        self, search_data, on_device, monkeypatch
    ):
        """Only exact searches read the device."""
        indexes = SearchIndexes(search_data.directory)
        assert indexes.use_gpu()
        monkeypatch.setattr(indexes._device_matrix, "nearest", lambda *a: 1 / 0)
        assert indexes.semantic_candidates(fake_embed("prime").tolist(), 3, nprobe=4)

    def test_device_failure_falls_back(self, search_data, on_device, monkeypatch):
        """A device that fails during a search leaves the CPU's answer."""
        vector = fake_embed("prime number")
        indexes = SearchIndexes(search_data.directory)
        expected = indexes.semantic_candidates(vector, 5, nprobe=FAISS_PROBE_ALL)
        similarities = indexes.semantic_similarities([1, 2], vector)
        assert indexes.use_gpu()
        monkeypatch.setattr(indexes._device_matrix, "nearest", lambda *a: 1 / 0)
        monkeypatch.setattr(indexes._device_matrix, "similarities", lambda *a: 1 / 0)

        assert indexes.semantic_candidates(vector, 5, nprobe=0) == expected
        np.testing.assert_array_equal(
            indexes.semantic_similarities([1, 2], vector), similarities
        )

    def test_setting_off_keeps_the_cpu(self, search_data):
        """Nothing is loaded when the setting refuses."""
        indexes = SearchIndexes(search_data.directory)
        assert not indexes.use_gpu()
        assert indexes._device_matrix is None


class TestViewOnDevice:
    """An embedding view read on a device."""

    def test_matches_the_file(self, search_data, tree_files, tmp_path, on_device):
        """Similarities and nearest declarations equal the memory-mapped read."""
        _, texts = _build_view(search_data, tree_files, tmp_path / "v", "m")
        plain, view = EmbeddingView(tmp_path / "v"), EmbeddingView(tmp_path / "v")
        assert view.use_gpu() and view.use_gpu()
        query = fake_embed(texts[3])
        positions = np.array([5, 3, 0, 3])

        np.testing.assert_allclose(
            view.similarities(positions, query),
            plain.similarities(positions, query),
            rtol=1e-5,
        )
        assert view.nearest(query, 5).tolist() == plain.nearest(query, 5).tolist()
        assert view.nearest(query, 5).dtype == np.int64

    def test_device_failure_falls_back(
        self, search_data, tree_files, tmp_path, on_device, monkeypatch
    ):
        """A device that fails during a search leaves the file's answer."""
        _, texts = _build_view(search_data, tree_files, tmp_path / "v", "m")
        view = EmbeddingView(tmp_path / "v")
        query, positions = fake_embed(texts[3]), np.array([5, 3])
        expected = view.similarities(positions, query)
        assert view.use_gpu()
        monkeypatch.setattr(view._device_matrix, "similarities", lambda *a: 1 / 0)
        monkeypatch.setattr(view._device_matrix, "nearest", lambda *a: 1 / 0)

        np.testing.assert_array_equal(view.similarities(positions, query), expected)
        assert view.nearest(query, 2)[0] == 3


class TestTreeOnDevice:
    """Tree searches with the vectors on a device."""

    @pytest.mark.parametrize("query", QUERIES)
    async def test_same_results(self, search_data, tree_files, on_device, query):
        """A tree search ranks as it does on the CPU."""
        async with _engine(search_data, tree_files) as engine:
            found = await engine.search(query, limit=10, ranking="tree")
            assert engine.indexes._device_matrix is not None
        async with _engine(search_data, tree_files) as engine:
            engine.indexes._device_checked = True  # Stay on the CPU.
            expected = await engine.search(query, limit=10, ranking="tree")
        assert [r.id for r in found] == [r.id for r in expected]


class TestFastNameSearch:
    """Selecting the best names among those that match."""

    @pytest.mark.parametrize("query", [*QUERIES, "List.filter", "zzz", ""])
    @pytest.mark.parametrize("k", [1, 3, 10])
    def test_same_scores(self, search_data: SearchData, query, k):
        """Every declaration above the last place is found with its score."""
        slow = SearchIndexes(search_data.directory).name_candidates(query, k)
        fast = SearchIndexes(
            search_data.directory, fast_name_search=True
        ).name_candidates(query, k)

        assert sorted(fast.values()) == sorted(slow.values())
        last = min(slow.values(), default=0.0)
        assert {i for i, s in fast.items() if s > last} == {
            i for i, s in slow.items() if s > last
        }

    def test_ties_keep_index_order(self, search_data: SearchData):
        """Among equal scores the first declarations in the index are kept."""
        indexes = SearchIndexes(search_data.directory, fast_name_search=True)
        spaced, _ = indexes._load_bm25()
        scores = spaced.get_scores(["nat"])
        matching = np.flatnonzero(scores > scores.min())
        positions, found = indexes._best_names(spaced, ["nat"], 2)

        assert len(matching) > 2
        assert found.tolist() == sorted(scores[matching].tolist(), reverse=True)[:2]
        for position, score in zip(positions, found):
            earlier = matching[(scores[matching] == score) & (matching < position)]
            assert set(earlier) <= set(positions.tolist())

    def test_setting(self, search_data, tree_files, monkeypatch):
        """LEAN_EXPLORE_FAST_NAME_SEARCH turns it on; it is off by default."""
        assert not _engine(search_data, tree_files).indexes.fast_name_search
        monkeypatch.setenv("LEAN_EXPLORE_FAST_NAME_SEARCH", "1")
        assert _engine(search_data, tree_files).indexes.fast_name_search


class TestConcurrentChannels:
    """The BM25 channels run while the query is embedded."""

    async def test_embedding_failure_is_raised(self, search_data, tree_files):
        """A failed embedding fails the search, as before."""

        class Broken:
            async def embed(self, texts, is_query=False):
                raise RuntimeError("model failed")

        async with _engine(search_data, tree_files) as engine:
            engine.preload("tree")
            engine._embedding_client = Broken()
            with pytest.raises(RuntimeError, match="model failed"):
                await engine.search("Nat.add", ranking="tree")

    async def test_channels_given_or_computed(self, search_data, tree_files):
        """Channels are the same whether the BM25 part ran before or within."""
        async with _engine(search_data, tree_files) as engine:
            engine.preload("tree")
            stage = TreeStage(engine)
            channels, vector = await stage.channels("Nat.add", 20, 20)
            within = stage._channels("Nat.add", vector, 20, 20)
        assert within.name_scores == channels.name_scores
        np.testing.assert_array_equal(within.text_positions, channels.text_positions)
        np.testing.assert_array_equal(within.dense_positions, channels.dense_positions)
