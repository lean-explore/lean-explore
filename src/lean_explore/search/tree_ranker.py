"""The tree ranker: features for every retrieved candidate, scored by LightGBM.

Three retrieval channels feed it: the dense channel over description
embeddings, BM25 over names (the production name indices) and BM25 over
declaration text (the text index). Every candidate any channel returns is
described by the features below and scored by a LightGBM model trained to put
the declarations searchers want into the first positions.

The features must stay exactly as they were in training; ``FEATURES`` lists
them in the column order the ranker's model files name.
"""

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lean_explore.search.query_forms import FORMS, classify
from lean_explore.search.text_index import TextIndex, tokens

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

TREE_MODEL_FILENAME = "tree_ranker.txt"
"""File name of the ranker's model inside a data directory."""

CHANNEL_DEPTH = 1000
"""Candidates each channel returns by default; also the rank given to a
candidate a channel did not return."""

LUMEN_FEATURES = (
    "dense_sim",
    "dense_rank",
    "in_dense",
    "bm25_score",
    "bm25_rank",
    "in_bm25",
    "rrf",
    "exact_name",
    "exact_last",
    "name_cover_query",
    "query_cover_name",
    "query_in_name",
    "statement_cover",
    "statement_cover_idf",
    "informal_cover",
    "docstring_cover",
    "name_depth",
    "statement_chars",
    "informal_chars",
    "has_docstring",
    "kind",
    "log_dependents",
    "query_tokens",
    "query_chars",
    "query_symbols",
    "query_form",
    "title_exact",
    "title_cover_query",
    "query_cover_title",
    "title_tokens",
)
RELATIVE_FEATURES = (
    "sim_gap_top",
    "sim_gap_10th",
    "sim_z",
    "bm25_share",
    "sim_spread",
    "log_dense_rank",
)
CHANNEL_FEATURES = (
    "name_bm25_score",
    "name_bm25_rank",
    "in_name_bm25",
    "prod_fusion",
    "package",
)
FEATURES = LUMEN_FEATURES + RELATIVE_FEATURES + CHANNEL_FEATURES
"""Every feature, in column order. In the dense, text-BM25 and RRF features
"bm25" means the text channel; the name channel's are the name_bm25 ones."""

VIEW_FEATURES = ("view_sim", "view_rank", "view_gap", "view_z")
"""Features from an additional embedding view (see embedding_view): the
query's similarity to the candidate in that view, its rank among the
candidates, its gap to the best, and its z-score. Computed only for a model
that uses them."""

ALL_FEATURES = FEATURES + VIEW_FEATURES

_SYMBOLS = "⊢∀∃→↔≤≥≠∈∉⊆∑∏λ:=()"


@dataclass
class Channels:
    """What the three retrieval channels returned for one query.

    Positions index the text index's declarations.
    """

    dense_positions: np.ndarray
    """Dense channel, best first."""
    dense_scores: np.ndarray
    name_scores: dict[int, float]
    """Name channel: position to BM25 score, in the name indices' order."""
    text_positions: np.ndarray
    """Text channel, best first."""
    text_scores: np.ndarray
    depth: int = CHANNEL_DEPTH


def candidate_positions(
    channels: Channels, text_index: TextIndex, packages: list[str] | None
) -> np.ndarray:
    """Union of the channels, in ascending position, kept to the packages.

    Args:
        channels: The channels' results.
        text_index: The text index.
        packages: Package filter, or None for every package.

    Returns:
        Candidate positions.
    """
    union = (
        set(channels.dense_positions.tolist())
        | set(channels.text_positions.tolist())
        | set(channels.name_scores)
    )
    positions = np.array(sorted(union), dtype=np.int64)
    if packages:
        allowed = [
            code
            for code, name in enumerate(text_index.packages)
            if name in set(packages)
        ]
        positions = positions[np.isin(text_index.package_codes[positions], allowed)]
    return positions


def featurize(
    query: str,
    channels: Channels,
    positions: np.ndarray,
    similarities: np.ndarray,
    text_index: TextIndex,
    view_similarities: np.ndarray | None = None,
) -> np.ndarray:
    """The feature matrix of the candidates, one row each, in FEATURES order.

    With ``view_similarities`` the VIEW_FEATURES columns follow (ALL_FEATURES).

    Args:
        query: The search query.
        channels: The channels' results.
        positions: Candidate positions (from candidate_positions).
        similarities: Dense similarity of the query to each candidate.
        text_index: The text index.
        view_similarities: Similarity of the query to each candidate in the
            additional embedding view, if the model uses one.

    Returns:
        A float32 array of shape (len(positions), len(FEATURES)), or
        len(ALL_FEATURES) with ``view_similarities``.
    """
    n = len(positions)
    width = len(FEATURES) + (len(VIEW_FEATURES) if view_similarities is not None else 0)
    x = np.zeros((n, width), dtype=np.float32)
    if n == 0:
        return x
    depth = channels.depth
    query_tokens = tokens(query)
    query_set = set(query_tokens) | {part.lower() for part in query.split()}
    query_words = set(query_tokens)
    lowered = query.strip().lower()
    set_size = max(len(query_set), 1)
    query_idf = sum(text_index.idf_of(t) for t in query_set) or 1.0
    form = FORMS.index(classify(query))
    symbols = sum(ch in _SYMBOLS for ch in query) / max(len(query), 1)

    dense_rank = {int(p): r for r, p in enumerate(channels.dense_positions.tolist())}
    text_score = dict(
        zip(channels.text_positions.tolist(), channels.text_scores.tolist())
    )
    text_rank = {int(p): r for r, p in enumerate(channels.text_positions.tolist())}
    name_scores = channels.name_scores
    name_order = sorted(name_scores, key=lambda p: -name_scores[p])
    name_rank = {p: r for r, p in enumerate(name_order)}
    missing_name, missing_dense = len(name_scores) + 1, depth + 1

    plist = positions.tolist()
    in_dense = np.array([p in dense_rank for p in plist])
    dr = np.array([dense_rank.get(p, depth) for p in plist], dtype=np.float64)
    in_text = np.array([p in text_score for p in plist])
    br = np.array([text_rank.get(p, depth) for p in plist], dtype=np.float64)
    bm = np.array([text_score.get(p, 0.0) for p in plist], dtype=np.float64)
    in_name = np.array([p in name_rank for p in plist])
    nr = np.array([name_rank.get(p, depth) for p in plist], dtype=np.float64)
    nm = np.array([name_scores.get(p, 0.0) for p in plist], dtype=np.float64)

    names = [text_index.names[p].lower() for p in plist]
    titles = [text_index.titles[p] for p in plist]
    query_columns = text_index.columns(query_set)
    word_columns = text_index.columns(query_words)
    name_hits = text_index.overlap("name", positions, query_columns)
    name_sizes = text_index.set_sizes["name"][positions]
    statement_hits = text_index.overlap("statement", positions, query_columns)
    statement_idf = text_index.overlap(
        "statement", positions, query_columns, weights=text_index.idf
    )
    informal_hits = text_index.overlap("informal", positions, query_columns)
    doc_hits = text_index.overlap("docstring", positions, query_columns)
    title_hits = text_index.overlap("title", positions, word_columns)
    title_sizes = text_index.set_sizes["title"][positions]

    x[:, 0] = similarities
    x[:, 1] = dr
    x[:, 2] = in_dense
    x[:, 3] = bm
    x[:, 4] = br
    x[:, 5] = in_text
    x[:, 6] = 1 / (60 + dr) + 1 / (60 + br)
    x[:, 7] = [name == lowered for name in names]
    x[:, 8] = [name.rsplit(".", 1)[-1] == lowered for name in names]
    x[:, 9] = name_hits / set_size
    x[:, 10] = name_hits / np.maximum(name_sizes, 1)
    x[:, 11] = [lowered in name for name in names]
    x[:, 12] = statement_hits / set_size
    x[:, 13] = statement_idf / query_idf
    x[:, 14] = informal_hits / set_size
    x[:, 15] = doc_hits / set_size
    x[:, 16:22] = text_index.static[positions]
    x[:, 22:26] = (len(query_tokens), len(query), symbols, form)
    stripped = lowered.strip(" .?")
    x[:, 26] = [t == stripped for t in titles]
    x[:, 27] = title_hits / max(len(query_words), 1)
    x[:, 28] = title_hits / np.maximum(title_sizes, 1)
    x[:, 29] = title_sizes
    similarity, text_bm25 = x[:, 0], x[:, 3]
    top = np.sort(similarity)[::-1]
    tenth = top[min(9, len(top) - 1)]
    x[:, 30] = similarity - top[0]
    x[:, 31] = similarity - tenth
    x[:, 32] = (similarity - similarity.mean()) / (similarity.std() + 1e-6)
    x[:, 33] = text_bm25 / (text_bm25.max() + 1e-6)
    x[:, 34] = top[0] - tenth
    x[:, 35] = np.log1p(x[:, 1])
    x[:, 36] = nm
    x[:, 37] = nr
    x[:, 38] = in_name
    x[:, 39] = 1 / np.where(in_name, nr + 1, missing_name) + 1 / np.where(
        in_dense, dr + 1, missing_dense
    )
    x[:, 40] = text_index.package_codes[positions]
    if view_similarities is not None:
        view = np.asarray(view_similarities, dtype=np.float32)
        base = len(FEATURES)
        x[:, base] = view
        x[np.argsort(-view, kind="stable"), base + 1] = np.arange(n)
        x[:, base + 2] = view - view.max()
        x[:, base + 3] = (view - view.mean()) / (view.std() + 1e-6)
    return x


class TreeModel:
    """A LightGBM ranking model over FEATURES (or a subset of them)."""

    def __init__(self, path: Path, num_threads: int = 4):
        """Load the model.

        Args:
            path: LightGBM model file.
            num_threads: Threads used to score one query's candidates.

        Raises:
            ImportError: If lightgbm is not installed.
            ValueError: If the model needs a feature this version does not compute.
        """
        try:
            import lightgbm
        except ImportError as error:
            raise ImportError(
                "The tree ranker needs LightGBM: pip install 'lean-explore[tree]'"
            ) from error
        started = time.time()
        self.path = path
        self.booster: lightgbm.Booster = lightgbm.Booster(model_file=str(path))
        names = self.booster.feature_name()
        unknown = [name for name in names if name not in ALL_FEATURES]
        if unknown:
            raise ValueError(
                f"Tree model {path} uses features this version does not compute: "
                f"{', '.join(unknown)}"
            )
        self.columns = np.array([ALL_FEATURES.index(name) for name in names])
        self.uses_view = any(name in VIEW_FEATURES for name in names)
        """Whether the model reads the additional embedding view's features."""
        self.num_threads = num_threads
        self._lock = threading.Lock()
        logger.info(
            "Loaded tree model %s (%d trees, %d features) in %.1f s",
            path.name,
            self.booster.num_trees(),
            len(names),
            time.time() - started,
        )

    def score(self, features: np.ndarray) -> np.ndarray:
        """Score each candidate; higher is better."""
        if len(features) == 0:
            return np.zeros(0)
        with self._lock:  # One prediction at a time on a shared booster.
            return np.asarray(
                self.booster.predict(
                    features[:, self.columns], num_threads=self.num_threads
                )
            )
