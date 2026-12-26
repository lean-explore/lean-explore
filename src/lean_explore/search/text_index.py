"""The text index: BM25 over declaration text, and what the tree ranker reads.

One directory beside the FAISS and BM25 name indices holds, for every
declaration in the database:

- a BM25 index over the name (weighted three times), the docstring and the
  first 1,500 characters of the source, used as the third retrieval channel;
- the token sets of the name, statement, description, docstring and
  description title, as sparse matrices over one vocabulary, so the ranker's
  word-overlap features need no per-declaration Python objects;
- per-declaration attributes: name depth, statement and description length,
  whether there is a docstring, the kind of declaration, the number of
  dependents, and the package.

The tokenization and the BM25 constants are those the tree ranker was trained
with; changing them needs a retrained ranker.
"""

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy import sparse

from lean_explore.search import generations
from lean_explore.search.id_positions import IdPositions
from lean_explore.search.name_matcher import NameMatcher
from lean_explore.search.text_base import (  # noqa: F401  (re-exported)
    _ATTR,
    _DOC,
    _KINDS,
    _MODIFIERS,
    _TITLE,
    _WORD,
    FORMAT_VERSION,
    K1,
    NAME_WEIGHT,
    OTHER_KIND,
    SOURCE_CHARS,
    STATIC_COLUMNS,
    TEXT_INDEX_DIRNAME,
    TEXT_INDEX_FILES,
    TOKEN_SETS,
    B,
    DeclarationText,
    declarations_fingerprint,
    kind_of,
    statement,
    strip_header,
    title,
    tokens,
)
from lean_explore.search.text_index_build import (  # noqa: F401  (re-exported)
    _bm25_weights,
    _set_matrix,
    build_text_index,
)

logger = logging.getLogger(__name__)


class TextIndex:
    """The text index loaded from its directory."""

    def __init__(self, directory: Path):
        """Load every file of the text index.

        Args:
            directory: The directory written by build_text_index.

        Raises:
            FileNotFoundError: If the directory or a file is missing.
            ValueError: If the index has an unknown format.
        """
        self.directory = directory
        generations.load(directory, self._load)

    def _load(self, directory: Path) -> None:
        """Read every file of one generation."""
        started = time.time()
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(
                f"Text index at {self.directory} has format {meta.get('format')}; "
                f"this version of lean-explore reads format {FORMAT_VERSION}."
            )
        self.fingerprint: str | None = meta.get("declarations_fingerprint")
        self.declaration_ids = np.load(directory / "declaration_ids.npy")
        self.positions = IdPositions(self.declaration_ids)
        self.bm25_weights = sparse.load_npz(directory / "bm25_weights.npz").tocsr()
        self.bm25_terms = int(meta["bm25_terms"])
        idf = np.load(directory / "bm25_idf.npy")
        tokens_by_column = json.loads((directory / "vocabulary.json").read_text())
        self.vocabulary = {
            token: column for column, token in enumerate(tokens_by_column)
        }
        # idf of every vocabulary token; tokens outside the BM25 vocabulary have 0.
        self.idf = np.zeros(len(tokens_by_column), dtype=np.float64)
        self.idf[: len(idf)] = idf
        self.token_sets = {
            key: sparse.load_npz(directory / f"tokens_{key}.npz").tocsr()
            for key in TOKEN_SETS
        }
        self.set_sizes = {
            key: np.diff(matrix.indptr) for key, matrix in self.token_sets.items()
        }
        self.static = np.load(directory / "static.npy")
        self.package_codes = np.load(directory / "package_codes.npy")
        self.packages: list[str] = meta["packages"]
        strings = json.loads((directory / "strings.json").read_text())
        self.names: list[str] = strings["names"]
        self.titles: list[str] = strings["titles"]
        self.matcher = NameMatcher(self.names, self.titles)
        logger.info(
            "Loaded the text index (%d declarations) in %.1f s",
            len(self.names),
            time.time() - started,
        )

    def __len__(self) -> int:
        """Number of declarations."""
        return len(self.names)

    def columns(self, words: Iterable[str]) -> np.ndarray:
        """Vocabulary columns of the words that are in the vocabulary, sorted."""
        return np.array(
            sorted({self.vocabulary[w] for w in words if w in self.vocabulary}),
            dtype=np.int64,
        )

    def idf_of(self, word: str) -> float:
        """BM25 idf of a word, or 0 when no declaration text contains it."""
        column = self.vocabulary.get(word)
        return float(self.idf[column]) if column is not None else 0.0

    def bm25(self, words: Iterable[str], depth: int) -> tuple[np.ndarray, np.ndarray]:
        """The best ``depth`` declarations by BM25 of these query words.

        Args:
            words: The query's words (a set; repeats do not count twice).
            depth: Number of declarations to return at most.

        Returns:
            (positions, scores), best first, only positive scores.
        """
        # The BM25 terms are the vocabulary's first columns.
        rows = sorted(
            {
                column
                for column in (self.vocabulary.get(w) for w in words)
                if column is not None and column < self.bm25_terms
            }
        )
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        scores = np.asarray(self.bm25_weights[rows].sum(axis=0)).ravel()
        if depth < len(scores):
            best = np.argpartition(-scores, depth)[:depth]
        else:
            best = np.arange(len(scores))
        best = best[np.argsort(-scores[best], kind="stable")]
        best = best[scores[best] > 0]
        return best.astype(np.int64), scores[best]

    def overlap(
        self, key: str, positions: np.ndarray, columns: np.ndarray, weights=None
    ) -> np.ndarray:
        """For each declaration, how many of the columns its token set holds.

        Args:
            key: One of TOKEN_SETS.
            positions: Declaration positions.
            columns: Sorted vocabulary columns of the query words.
            weights: Optional weight per vocabulary column; sums the weights of
                the shared words instead of counting them.

        Returns:
            One float64 value per position.
        """
        result = np.zeros(len(positions), dtype=np.float64)
        if len(positions) == 0 or len(columns) == 0:
            return result
        matrix = self.token_sets[key]
        starts = matrix.indptr[positions]
        ends = matrix.indptr[positions + 1]
        lengths = ends - starts
        if lengths.sum() == 0:
            return result
        # Every token of every declaration, one after the other, without a
        # Python loop: that would hold up all concurrent searches.
        ends_gathered = np.cumsum(lengths, dtype=np.int64)
        offsets = np.repeat(starts - (ends_gathered - lengths), lengths)
        gathered = matrix.indices[offsets + np.arange(ends_gathered[-1])]
        hits = np.flatnonzero(np.isin(gathered, columns))
        owner = np.searchsorted(ends_gathered, hits, side="right")
        values = None if weights is None else weights[gathered[hits]]
        result += np.bincount(owner, weights=values, minlength=len(positions))
        return result
