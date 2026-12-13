"""The tree ranker: features for every retrieved candidate, scored by LightGBM.

Three retrieval channels feed it: the dense channel over description
embeddings, BM25 over names (the production name indices) and BM25 over
declaration text (the text index). Every candidate any channel returns is
described by the features below and scored by a LightGBM model trained to put
the declarations searchers want into the first positions.

The features must stay exactly as they were in training; ``FEATURES`` lists
them in the column order the ranker's model files name.
"""

import json
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lean_explore.search.query_forms import FORMS, classify
from lean_explore.search.text_index import TextIndex, tokens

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

MODEL_META_SUFFIX = ".meta.json"
"""A model's metadata is in the file named like the model with this suffix."""

MODEL_META_FORMAT = 1

UNSEEN_PACKAGE = -1
"""The ``package`` feature of a package the model was not trained with."""


@dataclass(frozen=True)
class ViewSpec:
    """The additional embedding view a tree model was trained with."""

    view: str
    """Name of the view ("combined", "formal")."""
    model: str
    """The embedding model of the view and of its queries."""
    dimension: int
    retrieval_depth: int = 0
    """Nearest declarations of the view added to the candidates; 0 when the
    model was trained on the other channels' candidates only."""


def model_meta_path(model: Path) -> Path:
    """Where the metadata of a model file is kept."""
    return model.with_name(model.name + MODEL_META_SUFFIX)


def write_model_meta(
    model: Path,
    *,
    packages: Sequence[str] | None = None,
    embedding_view: ViewSpec | None = None,
) -> Path:
    """Record what a model was trained with, beside the model file.

    Args:
        model: The LightGBM model file.
        packages: The package of each ``package`` code in training, in code
            order (the training text index's ``packages``). Needed by a model
            that uses the ``package`` feature.
        embedding_view: The view whose features the model reads. Needed by a
            model that uses them.

    Returns:
        The metadata file.
    """
    meta: dict = {"format": MODEL_META_FORMAT}
    if packages is not None:
        meta["packages"] = list(packages)
    if embedding_view is not None:
        meta["embedding_view"] = {
            "view": embedding_view.view,
            "model": embedding_view.model,
            "dimension": embedding_view.dimension,
            "retrieval_depth": embedding_view.retrieval_depth,
        }
    path = model_meta_path(model)
    path.write_text(json.dumps(meta, indent=1))
    return path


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
    view_positions: np.ndarray | None = None
    """Nearest declarations in the additional embedding view, when the model
    takes candidates from it. They only add candidates: the view's features
    are computed for every candidate alike."""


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
    if channels.view_positions is not None:
        union |= set(channels.view_positions.tolist())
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
    package_map: np.ndarray | None = None,
) -> np.ndarray:
    """The feature matrix of the candidates, one row each, in FEATURES order.

    With ``view_similarities`` the VIEW_FEATURES columns follow (ALL_FEATURES).
    With ``package_map`` (see TreeModel.package_map) the ``package`` feature is
    the code the model was trained with, not the text index's own.

    Args:
        query: The search query.
        channels: The channels' results.
        positions: Candidate positions (from candidate_positions).
        similarities: Dense similarity of the query to each candidate.
        text_index: The text index.
        package_map: The model's code for each of the text index's package
            codes, or None to keep the text index's.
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
    codes = text_index.package_codes[positions]
    x[:, 40] = codes if package_map is None else package_map[codes]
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
        self.uses_package = "package" in names
        """Whether the model reads the ``package`` feature."""
        self.packages: list[str] | None = None
        """The package of each ``package`` code in training."""
        self.view: ViewSpec | None = None
        """The embedding view the model was trained with."""
        self._apply_meta(path)
        self.num_threads = num_threads
        self._lock = threading.Lock()
        logger.info(
            "Loaded tree model %s (%d trees, %d features) in %.1f s",
            path.name,
            self.booster.num_trees(),
            len(names),
            time.time() - started,
        )

    def _apply_meta(self, path: Path) -> None:
        """Take the model's metadata, requiring what its features need.

        Raises:
            ValueError: If the model reads the view or the package feature
                and the metadata does not record what it was trained with.
        """
        meta = self._read_meta(path)
        self.packages = meta.get("packages")
        if meta.get("embedding_view") is not None:
            self.view = ViewSpec(**meta["embedding_view"])
        if self.uses_view and self.view is None:
            raise ValueError(
                f"Tree model {path} reads an additional embedding view, but "
                f"{model_meta_path(path).name} does not record which"
            )
        if self.uses_package and self.packages is None:
            raise ValueError(
                f"Tree model {path} reads the package feature, but "
                f"{model_meta_path(path).name} does not record the packages "
                "it was trained with"
            )

    @staticmethod
    def _read_meta(path: Path) -> dict:
        """The model's metadata; empty when it has none."""
        meta_path = model_meta_path(path)
        if not meta_path.exists():
            return {}
        try:
            meta = json.loads(meta_path.read_text())
            if meta["format"] != MODEL_META_FORMAT:
                raise ValueError(f"format {meta['format']}")
            packages, view = meta.get("packages"), meta.get("embedding_view")
            if packages is not None and not all(isinstance(p, str) for p in packages):
                raise ValueError("packages")
            if view is not None:
                ViewSpec(**view)
                if not isinstance(view["dimension"], int) or view["dimension"] <= 0:
                    raise ValueError("dimension")
                if not isinstance(view.get("retrieval_depth", 0), int):
                    raise ValueError("retrieval_depth")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Tree model metadata {meta_path} cannot be read: {error}"
            ) from error
        return meta

    def package_map(self, packages: Sequence[str]) -> np.ndarray | None:
        """The training code of each of a text index's package codes.

        A text index numbers its packages in sorted order, so a new package
        shifts the codes of those after it. A model that reads the ``package``
        feature gets the codes it was trained with instead, and
        UNSEEN_PACKAGE for a package it never saw.

        Args:
            packages: The text index's packages, in code order.

        Returns:
            One training code per text-index code, or None for a model that
            does not read the feature.
        """
        if not self.uses_package or self.packages is None:
            return None
        trained = {name: code for code, name in enumerate(self.packages)}
        return np.array(
            [trained.get(name, UNSEEN_PACKAGE) for name in packages], dtype=np.float32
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
