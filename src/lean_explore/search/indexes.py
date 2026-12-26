"""On-disk retrieval indices used by the search engine.

Two independent candidate generators are loaded lazily from a data directory:

- BM25+ over declaration names, with a spaced tokenization (split on dots,
  underscores, and camelCase) and a raw tokenization (whole name as one token).
- A FAISS index over embeddings of the natural-language informalizations.

Note: On macOS, torch and FAISS have OpenMP library conflicts. FAISS is therefore
imported lazily, only after the caller has computed the query embedding (which
loads torch first).
"""

import json
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import bm25s
import numpy as np

from lean_explore.search.gpu_vectors import GpuVectors, load_gpu_vectors
from lean_explore.search.id_positions import IdPositions
from lean_explore.search.tokenization import tokenize_raw, tokenize_spaced

if TYPE_CHECKING:
    import faiss

logger = logging.getLogger(__name__)

FAISS_INDEX_FILENAME = "informalization_faiss.index"
FAISS_IDS_MAP_FILENAME = "informalization_faiss_ids_map.json"
BM25_SPACED_DIRNAME = "bm25_name_spaced"
BM25_RAW_DIRNAME = "bm25_name_raw"
BM25_IDS_MAP_FILENAME = "bm25_ids_map.json"

FAISS_NPROBE = 64
"""Number of inverted lists probed per query when the index is an IVF index."""

FAISS_PROBE_ALL = 0
"""nprobe value that searches every inverted list, which is an exact search."""

SHORTLIST_MARGIN = 100
"""Vectors a GPU shortlist holds beyond the number wanted."""

SHORTLIST_ROUNDING = 2**-22
"""Per dimension, more than a similarity can differ between GPU and CPU.

In single precision, a sum of n products of normalized vectors is off by at most
about n * 2**-24, in whatever order it is made. Here two such sums are compared,
and as much again is allowed for."""

SHORTLIST_LIMIT = 65536
"""Longest shortlist; past it FAISS searches everything."""


@contextmanager
def _one_faiss_thread() -> Iterator[None]:
    """Run small FAISS calls of this thread without OpenMP helpers.

    Starting a thread per core costs more than such a call takes, and with
    many searches at once the cores are busy. The setting is per thread.
    """
    import faiss

    threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(threads)


def faiss_nprobe_from_env(default: int = FAISS_NPROBE) -> int:
    """Read LEAN_EXPLORE_FAISS_NPROBE, where 0 means every inverted list.

    Args:
        default: Value used when the variable is unset.

    Returns:
        The number of inverted lists to probe.

    Raises:
        ValueError: If the variable is not a non-negative integer.
    """
    value = os.getenv("LEAN_EXPLORE_FAISS_NPROBE")
    if value is None or not value.strip():
        return default
    if not value.strip().isdigit():
        raise ValueError(
            f"LEAN_EXPLORE_FAISS_NPROBE must be a non-negative integer, got {value!r}"
        )
    return int(value)


class SearchIndexes:
    """Lazily loaded BM25 name indices and FAISS informalization index."""

    def __init__(
        self,
        data_directory: Path,
        faiss_index_path: Path | None = None,
        faiss_ids_map_path: Path | None = None,
        faiss_nprobe: int = FAISS_NPROBE,
    ):
        """Locate the index files and check that they exist.

        Args:
            data_directory: Directory holding the index files.
            faiss_index_path: Override for the FAISS index file.
            faiss_ids_map_path: Override for the FAISS id mapping file.
            faiss_nprobe: Inverted lists probed per query on an IVF index;
                FAISS_PROBE_ALL (0) searches every list.

        Raises:
            FileNotFoundError: If any required index file is missing.
            ValueError: If faiss_nprobe is negative.
        """
        if faiss_nprobe < 0:
            raise ValueError("faiss_nprobe must be non-negative")
        self.faiss_nprobe = faiss_nprobe
        self.faiss_index_path = faiss_index_path or (
            data_directory / FAISS_INDEX_FILENAME
        )
        self.faiss_ids_map_path = faiss_ids_map_path or (
            data_directory / FAISS_IDS_MAP_FILENAME
        )
        self.bm25_spaced_path = data_directory / BM25_SPACED_DIRNAME
        self.bm25_raw_path = data_directory / BM25_RAW_DIRNAME
        self.bm25_ids_map_path = data_directory / BM25_IDS_MAP_FILENAME

        self._faiss_index: faiss.Index | None = None
        self._faiss_id_map: list[int] = []
        self._bm25_spaced: bm25s.BM25 | None = None
        self._bm25_raw: bm25s.BM25 | None = None
        self._bm25_ids = np.zeros(0, dtype=np.int64)
        self._faiss_positions: IdPositions | None = None
        self._gpu_vectors: GpuVectors | None = None
        self._gpu_checked = False
        self._gpu_released = False
        self._gpu_release_lock = threading.Lock()
        # Searches may run in worker threads: loading happens once, and
        # nothing shared is changed per query.
        self._lock = threading.RLock()

        self._validate_paths()

    def _validate_paths(self) -> None:
        """Raise FileNotFoundError for the first missing index file."""
        for path in (
            self.faiss_index_path,
            self.faiss_ids_map_path,
            self.bm25_spaced_path,
            self.bm25_raw_path,
            self.bm25_ids_map_path,
        ):
            if not path.exists():
                raise FileNotFoundError(
                    f"Required file not found at {path}. "
                    "Please run 'lean-explore data fetch' to download the data."
                )

    @property
    def faiss_index(self) -> "faiss.Index":
        """The FAISS informalization index, loaded on first use."""
        if self._faiss_index is None:
            with self._lock:
                if self._faiss_index is None:
                    import faiss

                    logger.info("Loading FAISS index from %s", self.faiss_index_path)
                    id_map = json.loads(self.faiss_ids_map_path.read_text())
                    self._faiss_id_map = id_map
                    self._faiss_index = faiss.read_index(str(self.faiss_index_path))
        return self._faiss_index

    @property
    def faiss_id_map(self) -> list[int]:
        """Declaration id for each FAISS vector position."""
        _ = self.faiss_index
        return self._faiss_id_map

    def _load_bm25(self) -> tuple[bm25s.BM25, bm25s.BM25]:
        """Return the spaced and raw BM25 indices, loading them on first use."""
        if self._bm25_spaced is None or self._bm25_raw is None:
            with self._lock:
                if self._bm25_spaced is None or self._bm25_raw is None:
                    logger.info(
                        "Loading BM25 indices from %s", self.bm25_spaced_path.parent
                    )
                    self._bm25_ids = np.array(
                        json.loads(self.bm25_ids_map_path.read_text()), dtype=np.int64
                    )
                    raw = bm25s.BM25.load(str(self.bm25_raw_path))
                    self._bm25_spaced = bm25s.BM25.load(str(self.bm25_spaced_path))
                    self._bm25_raw = raw
                    logger.info(
                        "BM25 indices loaded (%d declarations)", len(self._bm25_ids)
                    )
        return self._bm25_spaced, self._bm25_raw

    def name_candidates(self, query: str, k: int) -> dict[int, float]:
        """Retrieve candidates by BM25 on declaration names.

        Both tokenizations are queried and each declaration keeps its best score.

        Args:
            query: Search query string.
            k: Number of candidates to retrieve from each index.

        Returns:
            Map of declaration id to BM25 score.
        """
        bm25_spaced, bm25_raw = self._load_bm25()
        found = [
            index.retrieve([tokens], k=k, show_progress=False)
            for index, tokens in (
                (bm25_spaced, tokenize_spaced(query)),
                (bm25_raw, tokenize_raw(query)),
            )
        ]
        positions = np.concatenate([positions[0] for positions, _ in found])
        scores = np.concatenate([scores[0] for _, scores in found])
        ids, first, row = np.unique(
            self._bm25_ids[positions], return_index=True, return_inverse=True
        )
        best = np.zeros(len(ids), dtype=np.float64)
        np.fmax.at(best, row, scores)
        order = np.argsort(first)  # As the indices returned them.
        scores_by_id = dict(zip(ids[order].tolist(), best[order].tolist()))

        logger.info("BM25 name: %d candidates", len(scores_by_id))
        return scores_by_id

    def semantic_candidates(
        self,
        query_embedding: "list[float] | np.ndarray",
        k: int,
        nprobe: int | None = None,
    ) -> dict[int, float]:
        """Retrieve candidates by cosine similarity to informalization embeddings.

        Args:
            query_embedding: Embedding of the search query.
            k: Number of nearest neighbours to retrieve.
            nprobe: Inverted lists to probe for this query, overriding the
                index's setting; FAISS_PROBE_ALL (0) makes the search exact.

        Returns:
            Map of declaration id to similarity score, best first.
        """
        import faiss

        query_vector = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vector)

        probe = self.faiss_nprobe if nprobe is None else nprobe
        if probe == FAISS_PROBE_ALL:
            similarities, positions = self._search_everything(query_vector, k)
        else:
            similarities, positions = self._search_faiss(query_vector, k, probe)

        id_map = self.faiss_id_map
        scores_by_id: dict[int, float] = {}
        for position, similarity in zip(
            positions[0].tolist(), similarities[0].tolist()
        ):
            if position == -1 or position >= len(id_map):
                continue
            declaration_id = id_map[position]
            scores_by_id[declaration_id] = max(
                scores_by_id.get(declaration_id, 0.0), similarity
            )

        logger.info("FAISS informal: %d candidates", len(scores_by_id))
        return scores_by_id

    def _search_faiss(
        self, query_vector: np.ndarray, k: int, probe: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Similarities and positions FAISS finds, probing this many lists."""
        import faiss

        index = self.faiss_index
        if isinstance(index, faiss.IndexIVF) and hasattr(faiss, "SearchParametersIVF"):
            # Per-query parameters: concurrent searches with different probe
            # counts never change the shared index.
            parameters = faiss.SearchParametersIVF()
            parameters.nprobe = probe or index.nlist
            return index.search(query_vector, k, params=parameters)
        if hasattr(index, "nprobe"):
            # An index that only takes nprobe as an attribute: set and search
            # under the lock, so a concurrent search cannot change it between.
            with self._lock:
                index.nprobe = probe or getattr(index, "nlist")
                return index.search(query_vector, k)
        return index.search(query_vector, k)

    def _search_everything(
        self, query_vector: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The nearest of all vectors, by way of a GPU's shortlist if there is one."""
        vectors = self._gpu_vectors  # Read once: release_gpu may take them away.
        if vectors is not None:
            try:
                found = self._search_shortlist(vectors, query_vector, k)
                if found is not None:
                    return found
            except Exception as error:  # The device failed: FAISS alone.
                logger.warning(
                    "GPU search failed (%s); searching on the CPU",
                    type(error).__name__,
                )
        return self._search_faiss(query_vector, k, FAISS_PROBE_ALL)

    def _search_shortlist(
        self, vectors: GpuVectors, query_vector: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Let a GPU name the candidates, and FAISS score and order them.

        The shortlist grows until its last vector is clearly further than the
        k-th result, so that rounding cannot have kept a result out of it, not
        even among many declarations with the same description.

        Returns:
            What FAISS finds among all vectors, or None when that would take
            too long a shortlist.
        """
        index = self.faiss_index
        rounding = SHORTLIST_ROUNDING * index.d
        count = k + SHORTLIST_MARGIN
        while count <= SHORTLIST_LIMIT:
            count = min(count, len(vectors))
            rows, lowest = vectors.nearest(query_vector[0], count)
            similarities, positions = self._search_among(index, query_vector, k, rows)
            if count == len(vectors) or similarities[0][-1] - lowest > rounding:
                return similarities, positions
            count *= 4
        return None

    @staticmethod
    def _search_among(
        index: "faiss.Index", query_vector: np.ndarray, k: int, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """An exact FAISS search among the vectors at these positions only."""
        import faiss

        library: Any = faiss  # Its type stubs lack these arguments.
        chosen = np.zeros(index.ntotal, dtype=bool)
        chosen[rows] = True
        bitmap = np.packbits(chosen, bitorder="little")
        selector = library.IDSelectorBitmap(bitmap)
        if isinstance(index, faiss.IndexIVF):
            parameters = library.SearchParametersIVF(sel=selector, nprobe=index.nlist)
        else:
            parameters = library.SearchParameters(sel=selector)
        return index.search(query_vector, k, params=parameters)

    def use_gpu(self) -> bool:
        """Copy the embeddings to a GPU for exact searches, if one can hold them.

        Decided on the first call, which should come after the models are
        loaded: they need the memory more. Searches that probe only some lists
        stay with FAISS.

        Returns:
            Whether exact searches use a GPU.
        """
        if not self._gpu_checked:
            with self._lock:
                if not self._gpu_checked:
                    self._positions_of_ids()  # Lets vectors be read by position.
                    self._gpu_vectors = load_gpu_vectors(self.faiss_index)
                    self._gpu_checked = True
        return self._gpu_vectors is not None

    def release_gpu(self) -> bool:
        """Give the embeddings' GPU memory back; FAISS then searches alone.

        Returns:
            Whether they held any, now or before an earlier call: that memory is
            free by now, so what did not fit may fit.
        """
        with self._gpu_release_lock:
            with self._lock:
                vectors, self._gpu_vectors = self._gpu_vectors, None
                self._gpu_checked = True
            if vectors is not None:
                vectors.release()
                self._gpu_released = True
            return self._gpu_released

    def _positions_of_ids(self) -> IdPositions:
        """FAISS position of each declaration id."""
        import faiss

        if self._faiss_positions is None:
            with self._lock:
                if self._faiss_positions is None:
                    positions = IdPositions(self.faiss_id_map)
                    ivf = faiss.try_extract_index_ivf(self.faiss_index)
                    if ivf is not None:
                        ivf.make_direct_map()
                    self._faiss_positions = positions
        return self._faiss_positions

    def semantic_vectors(self, declaration_ids: "list[int] | np.ndarray") -> np.ndarray:
        """The stored informalization embeddings of these declarations.

        Declarations without an embedding get a zero vector.

        Args:
            declaration_ids: Declaration ids.

        Returns:
            A float32 array with one row per id.
        """
        index = self.faiss_index
        positions = self._positions_of_ids().find(declaration_ids)
        vectors = np.zeros((len(positions), index.d), dtype=np.float32)
        known = positions >= 0
        if known.any():
            with _one_faiss_thread():
                vectors[known] = index.reconstruct_batch(positions[known])
        return vectors
