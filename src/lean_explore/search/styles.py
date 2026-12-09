"""Search styles: named combinations of the ranking stages.

A search runs up to three stages after retrieval:

1. A first-stage ranker over every retrieved candidate: ``fusion`` (reciprocal
   rank fusion of the name and semantic rankings, then a dependency boost) or
   ``tree`` (a LightGBM model over features of every candidate, with BM25 over
   declaration text as a third retrieval channel).
2. An optional reranker: the cross-encoder, combined with lexical and
   structural signals, over the first ``rerank_top`` candidates.
3. An optional decider: a decision model that reorders the first results and
   falls back to the existing order when it fails.

A style names one combination. ``reranker`` is the default, and was the only
behaviour before styles existed.
"""

import os
from dataclasses import dataclass

RANKING_ENV = "LEAN_EXPLORE_RANKING"
"""Environment variable naming the default style of a server."""


@dataclass(frozen=True)
class SearchStyle:
    """One combination of ranking stages."""

    name: str
    first_stage: str
    """"fusion" or "tree"."""
    reranker: bool
    """Whether the cross-encoder reranks the first rerank_top candidates."""
    decider: str | None
    """Decision model reordering the first results, e.g. "jev", or None."""
    description: str


STYLES: dict[str, SearchStyle] = {
    style.name: style
    for style in (
        SearchStyle(
            "fusion",
            "fusion",
            False,
            None,
            "Name BM25 and embedding search, fused, with a dependency boost.",
        ),
        SearchStyle(
            "reranker",
            "fusion",
            True,
            None,
            "fusion, then the cross-encoder reranks the first candidates.",
        ),
        SearchStyle(
            "tree",
            "tree",
            False,
            None,
            "Name BM25, text BM25 and embedding search, ranked by a learned tree "
            "model.",
        ),
        SearchStyle(
            "tree+reranker",
            "tree",
            True,
            None,
            "tree, then the cross-encoder reranks the first candidates.",
        ),
        SearchStyle(
            "tree+jev",
            "tree",
            False,
            "jev",
            "tree, then the Jev decision model reorders the first results.",
        ),
    )
}

DEFAULT_STYLE = "reranker"
"""The package default: today's ranking, unchanged."""

FALLBACK = {"tree+jev": "tree", "tree+reranker": "reranker", "tree": "reranker"}
"""Style to try when a server's default style cannot run."""


class SearchStyleError(ValueError):
    """A style that does not exist or cannot run here."""


def get_style(name: str) -> SearchStyle:
    """The style with this name.

    Raises:
        SearchStyleError: If no style has this name.
    """
    style = STYLES.get(name.strip().lower())
    if style is None:
        raise SearchStyleError(
            f"Unknown search style {name!r}; choose one of: {', '.join(STYLES)}"
        )
    return style


def default_style_name() -> str:
    """The server default: LEAN_EXPLORE_RANKING, or the package default.

    Raises:
        SearchStyleError: If LEAN_EXPLORE_RANKING names no style.
    """
    value = os.getenv(RANKING_ENV)
    if value is None or not value.strip():
        return DEFAULT_STYLE
    return get_style(value).name
