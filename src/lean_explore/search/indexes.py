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
from pathlib import Path
from typing import TYPE_CHECKING

import bm25s
import numpy as np

from lean_explore.search.dense import DeviceMatrix, load_on_gpu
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
        fast_name_search: bool = False,
    ):
        """Locate the index files and check that they exist.

        Args:
            data_directory: Directory holding the index files.
            faiss_index_path: Override for the FAISS index file.
            faiss_ids_map_path: Override for the FAISS id mapping file.
            faiss_nprobe: Inverted lists probed per query on an IVF index;
                FAISS_PROBE_ALL (0) searches every list.
            fast_name_search: Select the best name matches among the
                declarations that match at all (see name_candidates).

        Raises:
            FileNotFoundError: If any required index file is missing.
            ValueError: If faiss_nprobe is negative.
        """
        if faiss_nprobe < 0:
            raise ValueError("faiss_nprobe must be non-negative")
        self.faiss_nprobe = faiss_nprobe
        self.fast_name_search = fast_name_search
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
        self._bm25_id_map: list[int] = []
        self._faiss_position_of_id: dict[int, int] | None = None
        self._device_matrix: DeviceMatrix | None = None
        self._device_checked = False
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
                    self._bm25_id_map = json.loads(self.bm25_ids_map_path.read_text())
                    raw = bm25s.BM25.load(str(self.bm25_raw_path))
                    self._bm25_spaced = bm25s.BM25.load(str(self.bm25_spaced_path))
                    self._bm25_raw = raw
                    logger.info(
                        "BM25 indices loaded (%d declarations)", len(self._bm25_id_map)
                    )
        return self._bm25_spaced, self._bm25_raw

    def name_candidates(self, query: str, k: int) -> dict[int, float]:
        """Retrieve candidates by BM25 on declaration names.

        Both tokenizations are queried and each declaration keeps its best score.

        BM25+ gives every declaration a score, and the ones matching no query
        word all share the lowest. Selecting the best ``k`` of an array that
        is mostly one value is slow (about 0.2 s for a million declarations).
        With ``fast_name_search`` the selection is made among the declarations
        scoring above the lowest, which takes milliseconds. The scores are the
        same either way, and so is every declaration scoring more than the
        ``k``-th. What differs is the order of declarations with equal scores,
        and which of those tied with the ``k``-th are kept: index order with
        the fast selection, an arbitrary order without it. Names are short,
        so equal scores are common and later stages that read name ranks can
        order results differently.

        Args:
            query: Search query string.
            k: Number of candidates to retrieve from each index.

        Returns:
            Map of declaration id to BM25 score.
        """
        bm25_spaced, bm25_raw = self._load_bm25()
        scores_by_id: dict[int, float] = {}
        for index, tokens in (
            (bm25_spaced, tokenize_spaced(query)),
            (bm25_raw, tokenize_raw(query)),
        ):
            positions, scores = self._best_names(index, tokens, k)
            for position, score in zip(positions, scores):
                declaration_id = self._bm25_id_map[position]
                scores_by_id[declaration_id] = max(
                    scores_by_id.get(declaration_id, 0.0), float(score)
                )

        logger.info("BM25 name: %d candidates", len(scores_by_id))
        return scores_by_id

    def _best_names(
        self, index: bm25s.BM25, tokens: list[str], k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Positions and scores of the best ``k`` names for these tokens."""
        if self.fast_name_search and tokens:
            scores = index.get_scores(tokens)
            matching = np.flatnonzero(scores > scores.min())
            if len(matching) >= k > 0:
                found = scores[matching]
                # Best first; equal scores in index order.
                order = np.lexsort((matching, -found))[:k]
                return matching[order], found[order]
        positions, scores = index.retrieve([tokens], k=k, show_progress=False)
        return positions[0], scores[0]

    def use_gpu(self) -> bool:
        """Hold the embeddings on a GPU for exact searches, if one can.

        Decided once, on the first call (see lean_explore.search.dense).
        Approximate searches keep using the FAISS index.

        Returns:
            Whether exact searches now run on a GPU.
        """
        if not self._device_checked:
            with self._lock:
                if not self._device_checked:
                    self._device_matrix = self._load_device_matrix()
                    self._device_checked = True
        return self._device_matrix is not None

    def _load_device_matrix(self) -> DeviceMatrix | None:
        """The index's vectors on a GPU, or None to search on the CPU."""
        import faiss

        index = self.faiss_index
        if index.metric_type != faiss.METRIC_INNER_PRODUCT or index.ntotal == 0:
            return None

        def vectors() -> np.ndarray:
            self._direct_map()
            return index.reconstruct_n(0, index.ntotal)

        try:
            return load_on_gpu(
                vectors, index.ntotal * index.d * 4, "The informalization embeddings"
            )
        except Exception as error:  # An index that cannot give its vectors.
            logger.warning("Exact search stays on the CPU: %s", type(error).__name__)
            return None

    def _direct_map(self) -> dict[int, int]:
        """FAISS position of each declaration id; lets vectors be read back."""
        import faiss

        if self._faiss_position_of_id is None:
            with self._lock:
                if self._faiss_position_of_id is None:
                    position_of_id: dict[int, int] = {}
                    for position, declaration_id in enumerate(self.faiss_id_map):
                        position_of_id.setdefault(declaration_id, position)
                    ivf = faiss.try_extract_index_ivf(self.faiss_index)
                    if ivf is not None:
                        ivf.make_direct_map()
                    self._faiss_position_of_id = position_of_id
        return self._faiss_position_of_id

    def _nearest(
        self, query_vector: np.ndarray, k: int, probe: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Similarities and FAISS positions of the nearest ``k`` vectors."""
        import faiss

        index = self.faiss_index
        matrix = self._device_matrix
        if matrix is not None and probe == FAISS_PROBE_ALL:
            try:
                return matrix.nearest(query_vector[0], k)
            except Exception as error:  # The device failed: back to the CPU.
                logger.warning("GPU search failed (%s)", type(error).__name__)
        if isinstance(index, faiss.IndexIVF) and hasattr(faiss, "SearchParametersIVF"):
            # Per-query parameters: concurrent searches with different probe
            # counts never change the shared index.
            parameters = faiss.SearchParametersIVF()
            parameters.nprobe = probe or index.nlist
            similarities, positions = index.search(query_vector, k, params=parameters)
        elif hasattr(index, "nprobe"):
            # An index that only takes nprobe as an attribute: set and search
            # under the lock, so a concurrent search cannot change it between.
            with self._lock:
                index.nprobe = probe or getattr(index, "nlist")
                similarities, positions = index.search(query_vector, k)
        else:
            similarities, positions = index.search(query_vector, k)
        return similarities[0], positions[0]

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
        similarities, positions = self._nearest(query_vector, k, probe)

        id_map = self.faiss_id_map
        scores_by_id: dict[int, float] = {}
        for position, similarity in zip(positions, similarities):
            if position == -1 or position >= len(id_map):
                continue
            declaration_id = id_map[position]
            scores_by_id[declaration_id] = max(
                scores_by_id.get(declaration_id, 0.0), float(similarity)
            )

        logger.info("FAISS informal: %d candidates", len(scores_by_id))
        return scores_by_id

    def semantic_vectors(self, declaration_ids: list[int]) -> np.ndarray:
        """The stored informalization embeddings of these declarations.

        Declarations without an embedding get a zero vector.

        Args:
            declaration_ids: Declaration ids.

        Returns:
            A float32 array with one row per id.
        """
        index = self.faiss_index
        position_of_id = self._direct_map()
        positions = np.array(
            [position_of_id.get(i, -1) for i in declaration_ids],
            dtype=np.int64,
        )
        vectors = np.zeros((len(declaration_ids), index.d), dtype=np.float32)
        known = positions >= 0
        if known.any():
            vectors[known] = index.reconstruct_batch(positions[known])
        return vectors

    def semantic_similarities(
        self, declaration_ids: list[int], query_vector: np.ndarray
    ) -> np.ndarray:
        """Inner product of a query with these declarations' stored embeddings.

        Declarations without an embedding get zero.

        Args:
            declaration_ids: Declaration ids.
            query_vector: The query vector.

        Returns:
            A float32 array with one value per id.
        """
        matrix = self._device_matrix
        if matrix is None:
            return self.semantic_vectors(declaration_ids) @ query_vector
        position_of_id = self._direct_map()
        positions = np.array(
            [position_of_id.get(i, -1) for i in declaration_ids], dtype=np.int64
        )
        known = positions >= 0
        result = np.zeros(len(declaration_ids), dtype=np.float32)
        try:
            result[known] = matrix.similarities(positions[known], query_vector)
        except Exception as error:  # The device failed: back to the CPU.
            logger.warning("GPU search failed (%s)", type(error).__name__)
            return self.semantic_vectors(declaration_ids) @ query_vector
        return result
