"""An additional embedding view: one more vector per declaration, for the tree.

The FAISS index embeds each declaration's informal description. A view embeds
another text of the same declarations, such as the name, statement and
description together, possibly with another model. The tree ranker reads the
query's similarity to each candidate in that view as extra features. A view is
optional: engines and tree models that do not use one never load it.

On disk a view is a directory holding ``meta.json`` (model, view, dimension,
the fingerprint of the declarations it was built from) and ``vectors.npy``
(float16, normalized, one row per declaration in id order).
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_VIEW_DIRNAME = "embedding_view"
"""Directory of the view, beside the FAISS index, unless configured."""

VIEW_FORMAT = 1
STATEMENT_LIMIT = 1200
"""Characters of the statement kept in a view text."""

VIEWS = ("combined", "formal")


def _statement(source: str | None) -> str:
    """The declaration up to its body, cut to STATEMENT_LIMIT characters."""
    source = source or ""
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
) -> None:
    """Embed the view texts and write the view directory.

    Args:
        texts: One view text per declaration, in id order.
        encode: Embeds a list of documents; returns one row per text.
        output: Directory to write.
        model: Name of the embedding model, recorded for the engine.
        view: Name of the view, recorded for the engine.
        max_length: Token limit the texts were embedded with.
        fingerprint: declarations_fingerprint of the declarations.
        batch: Texts handed to ``encode`` at a time.
    """
    output.mkdir(parents=True, exist_ok=True)
    order = np.argsort([-len(text) for text in texts], kind="stable")
    vectors: np.ndarray | None = None
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        rows = np.asarray(encode([texts[i] for i in chunk]), dtype=np.float32)
        rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        if vectors is None:
            vectors = np.zeros((len(texts), rows.shape[1]), dtype=np.float16)
        vectors[chunk] = rows.astype(np.float16)
    if vectors is None:
        vectors = np.zeros((0, 0), dtype=np.float16)
    np.save(output / "vectors.npy", vectors)
    meta = {
        "format": VIEW_FORMAT,
        "model": model,
        "view": view,
        "max_length": max_length,
        "count": len(texts),
        "dimension": int(vectors.shape[1]),
        "declarations_fingerprint": fingerprint,
    }
    (output / "meta.json").write_text(json.dumps(meta, indent=1))


class EmbeddingView:
    """A view loaded from its directory."""

    def __init__(self, directory: Path):
        """Load the view.

        Args:
            directory: The directory written by build_embedding_view.

        Raises:
            FileNotFoundError: If the directory or a file is missing.
            ValueError: If the view has an unknown format or is incomplete.
        """
        started = time.time()
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("format") != VIEW_FORMAT:
            raise ValueError(
                f"Embedding view at {directory} has format {meta.get('format')}; "
                f"this version of lean-explore reads format {VIEW_FORMAT}."
            )
        self.directory = directory
        self.model: str = meta["model"]
        self.view: str = meta["view"]
        self.max_length: int = int(meta.get("max_length") or 512)
        self.fingerprint: str | None = meta.get("declarations_fingerprint")
        self.vectors = np.load(directory / "vectors.npy", mmap_mode="r")
        if len(self.vectors) != int(meta["count"]):
            raise ValueError(f"Embedding view at {directory} is incomplete")
        logger.info(
            "Loaded embedding view %s of %s (%d declarations, %d dimensions) in %.1f s",
            self.view,
            self.model,
            self.vectors.shape[0],
            self.vectors.shape[1],
            time.time() - started,
        )

    def __len__(self) -> int:
        """Number of declarations."""
        return int(self.vectors.shape[0])

    def similarities(self, positions: np.ndarray, query: np.ndarray) -> np.ndarray:
        """Similarity of the query to the declarations at these positions.

        Args:
            positions: Row numbers (declarations in id order).
            query: The normalized query vector in this view's model.
        """
        if len(positions) == 0:
            return np.zeros(0, dtype=np.float32)
        order = np.argsort(positions, kind="stable")
        rows = np.asarray(self.vectors[positions[order]], dtype=np.float32)
        result = np.empty(len(positions), dtype=np.float32)
        result[order] = rows @ np.asarray(query, dtype=np.float32)
        return result
