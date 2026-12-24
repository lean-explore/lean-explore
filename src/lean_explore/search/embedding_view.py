"""An additional embedding view: one more vector per declaration, for the tree.

The FAISS index embeds each declaration's informal description. A view embeds
another text of the same declarations, such as the name, statement and
description together, possibly with another model. The tree ranker reads the
query's similarity to each candidate in that view as extra features, and can
take the view's nearest declarations as one more retrieval channel. A view is
optional: engines and tree models that do not use one never load it.

On disk a view is a directory published in generations (see generations),
holding ``meta.json`` (model, view, dimension, the fingerprint of the
declarations it was built from) and ``vectors.npy`` (float16, normalized, one
row per declaration in id order).
"""

import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lean_explore.search import generations
from lean_explore.search.dense import DeviceMatrix, load_on_gpu

logger = logging.getLogger(__name__)

EMBEDDING_VIEW_DIRNAME = "embedding_view"
"""Directory of the view, beside the FAISS index, unless configured."""

VIEW_FORMAT = 1
VIEW_TEXT_VERSION = 2
"""Raise this when ``view_text`` gives another text for some declaration.

Vectors of an earlier view are reused only if it has the same version. Version 1,
which views do not record, ended a statement at the first ``:=`` anywhere.
"""

VIEW_FILES = ("meta.json", "vectors.npy")
STATEMENT_LIMIT = 1200
"""Characters of the statement kept in a view text."""

VIEWS = ("combined", "formal")

_OPENING, _CLOSING = "([{⟨", ")]}⟩"


def _statement(source: str | None) -> str:
    """The declaration up to its body, cut to STATEMENT_LIMIT characters.

    The body starts at the first ``:=`` outside brackets: one inside a binder,
    such as the default value in ``(x : Nat := 0)``, belongs to the statement.
    """
    source = source or ""
    depth = 0
    cut = -1
    for position, character in enumerate(source):
        if character in _OPENING:
            depth += 1
        elif character in _CLOSING:
            depth = max(depth - 1, 0)
        elif character == ":" and depth == 0 and source.startswith(":=", position):
            cut = position
            break
    if cut < 0:  # Unbalanced brackets, or no body: the first one, if any.
        cut = source.find(":=")
    return (source if cut < 0 else source[:cut]).strip()[:STATEMENT_LIMIT]


def view_text(
    view: str, name: str, source: str | None, informalization: str | None
) -> str:
    """The text of one declaration in a view.

    Args:
        view: "combined" (name, statement and description) or "formal" (name
            and statement).
        name: The declaration name.
        source: Its Lean source.
        informalization: Its informal description.

    Raises:
        ValueError: If the view is unknown.
    """
    if view == "formal":
        return f"{name}\n{_statement(source)}"
    if view == "combined":
        return f"{name}\n{_statement(source)}\n{informalization or ' '}"
    raise ValueError(f"Unknown embedding view {view!r}; choose one of {VIEWS}")


@dataclass(frozen=True)
class KnownVectors:
    """Vectors of an earlier view that hold for some of the texts of a new one.

    Attributes:
        vectors: The earlier view's vectors.
        rows: For each new text, its row in ``vectors``, or -1 if it has none.
    """

    vectors: np.ndarray
    rows: np.ndarray


def build_embedding_view(
    texts: Sequence[str],
    encode: Callable[[list[str]], np.ndarray],
    output: Path,
    *,
    model: str,
    view: str,
    max_length: int,
    fingerprint: str,
    batch: int = 4096,
    known: KnownVectors | None = None,
) -> None:
    """Embed the view texts and publish them as the view at ``output``.

    A view already there stays complete and readable until the new one is
    published in its place (see generations).

    Args:
        texts: One view text per declaration, in id order.
        encode: Embeds a list of documents; returns one row per text.
        output: Directory of the view.
        model: Name of the embedding model, recorded for the engine.
        view: Name of the view, recorded for the engine.
        max_length: Token limit the texts were embedded with.
        fingerprint: declarations_fingerprint of the declarations.
        batch: Texts handed to ``encode`` at a time.
        known: Vectors made before with the same model and token limit, which
            are copied; only the other texts are embedded.
    """
    order = np.argsort([-len(text) for text in texts], kind="stable")
    vectors: np.ndarray | None = None
    if known is not None:
        copied = np.flatnonzero(known.rows >= 0)
        vectors = np.zeros((len(texts), known.vectors.shape[1]), dtype=np.float16)
        vectors[copied] = known.vectors[known.rows[copied]]
        order = order[known.rows[order] < 0]
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        rows = np.asarray(encode([texts[i] for i in chunk]), dtype=np.float32)
        rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        if vectors is None:
            vectors = np.zeros((len(texts), rows.shape[1]), dtype=np.float16)
        vectors[chunk] = rows.astype(np.float16)
    if vectors is None:
        vectors = np.zeros((0, 0), dtype=np.float16)
    files = generations.new_generation(output)
    np.save(files / "vectors.npy", vectors)
    meta = {
        "format": VIEW_FORMAT,
        "model": model,
        "view": view,
        "text_version": VIEW_TEXT_VERSION,
        "max_length": max_length,
        "count": len(texts),
        "dimension": int(vectors.shape[1]),
        "declarations_fingerprint": fingerprint,
    }
    (files / "meta.json").write_text(json.dumps(meta, indent=1))
    generations.publish(output, files, legacy=VIEW_FILES)


class EmbeddingView:
    """A view loaded from its directory."""

    def __init__(self, directory: Path):
        """Load the published view.

        Args:
            directory: The directory written by build_embedding_view.

        Raises:
            FileNotFoundError: If the directory or a file is missing.
            ValueError: If the view has an unknown format, is incomplete, or
                does not have the shape its metadata records.
        """
        self.directory = directory
        self._dense: np.ndarray | None = None
        self._dense_lock = threading.Lock()
        self._device_matrix: DeviceMatrix | None = None
        self._device_checked = False
        generations.load(directory, self._load)

    def _load(self, files: Path) -> None:
        """Read one generation's metadata and map its vectors."""
        started = time.time()
        meta = json.loads((files / "meta.json").read_text())
        if meta.get("format") != VIEW_FORMAT:
            raise ValueError(
                f"Embedding view at {self.directory} has format "
                f"{meta.get('format')}; this version of lean-explore reads "
                f"format {VIEW_FORMAT}."
            )
        vectors = np.load(files / "vectors.npy", mmap_mode="r")
        if vectors.ndim != 2 or len(vectors) != int(meta["count"]):
            raise ValueError(f"Embedding view at {self.directory} is incomplete")
        if vectors.shape[1] != int(meta["dimension"]):
            raise ValueError(
                f"Embedding view at {self.directory} has {vectors.shape[1]} "
                f"dimensions, but its metadata records {meta['dimension']}"
            )
        self.model: str = meta["model"]
        self.view: str = meta["view"]
        self.text_version: int = int(meta.get("text_version") or 1)
        self.max_length: int = int(meta.get("max_length") or 512)
        self.fingerprint: str | None = meta.get("declarations_fingerprint")
        self.vectors = vectors
        logger.info(
            "Loaded embedding view %s of %s (%d declarations, %d dimensions) in %.1f s",
            self.view,
            self.model,
            vectors.shape[0],
            vectors.shape[1],
            time.time() - started,
        )

    def __len__(self) -> int:
        """Number of declarations."""
        return int(self.vectors.shape[0])

    @property
    def dimension(self) -> int:
        """Number of values in each vector."""
        return int(self.vectors.shape[1])

    def use_gpu(self) -> bool:
        """Hold the vectors on a GPU, in half precision as on disk, if one can.

        Decided once, on the first call (see lean_explore.search.dense).
        Without a GPU the vectors are read from the memory-mapped file.

        Returns:
            Whether the view is now read on a GPU.
        """
        if not self._device_checked:
            with self._dense_lock:
                if not self._device_checked:
                    self._device_matrix = load_on_gpu(
                        lambda: self.vectors,
                        int(self.vectors.nbytes),
                        f"The embedding view of {self.model}",
                    )
                    self._device_checked = True
        return self._device_matrix is not None

    def _on_device(self, call: Callable[[DeviceMatrix], np.ndarray]):
        """The result of a call on the GPU's copy, or None to use the CPU."""
        matrix = self._device_matrix
        if matrix is None:
            return None
        try:
            return call(matrix)
        except Exception as error:  # The device failed: back to the CPU.
            logger.warning("GPU search failed (%s)", type(error).__name__)
            return None

    def similarities(self, positions: np.ndarray, query: np.ndarray) -> np.ndarray:
        """Similarity of the query to the declarations at these positions.

        Args:
            positions: Row numbers (declarations in id order).
            query: The normalized query vector in this view's model.
        """
        if len(positions) == 0:
            return np.zeros(0, dtype=np.float32)
        found = self._on_device(lambda matrix: matrix.similarities(positions, query))
        if found is not None:
            return found
        order = np.argsort(positions, kind="stable")
        rows = np.asarray(self.vectors[positions[order]], dtype=np.float32)
        result = np.empty(len(positions), dtype=np.float32)
        result[order] = rows @ np.asarray(query, dtype=np.float32)
        return result

    def nearest(self, query: np.ndarray, count: int) -> np.ndarray:
        """Positions of the declarations nearest the query, best first.

        An exact search over every vector. The first call copies the vectors
        into memory in single precision (1.6 GB for 400,000 declarations at
        1,024 dimensions); views that are only read for features never do.

        Args:
            query: The normalized query vector in this view's model.
            count: The most positions to return.
        """
        count = min(count, len(self))
        if count <= 0:
            return np.zeros(0, dtype=np.int64)
        found = self._on_device(lambda matrix: matrix.nearest(query, count)[1])
        if found is not None:
            return found
        if self._dense is None:
            with self._dense_lock:
                if self._dense is None:
                    self._dense = np.asarray(self.vectors, dtype=np.float32)
        scores = self._dense @ np.asarray(query, dtype=np.float32)
        best = np.argpartition(-scores, count - 1)[:count]
        return best[np.argsort(-scores[best], kind="stable")].astype(np.int64)
