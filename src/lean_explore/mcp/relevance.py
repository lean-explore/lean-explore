"""Leaving results that do not fit the query out of a search summary.

A search style with a decision model (``tree+jev``) gives each of the first
results a relevance: the model's estimate, from 0 to 1, that the declaration
is what the query is looking for. An agent pays for every result it reads, so
the ``search`` tool leaves out those below a cutoff.

The defaults were measured on the 640 development queries of LeanExplore
Bench, at ten results per search: leaving out results below 0.12, but never
the first three, halves the text of a summary and hides the right answer of 2
of the 566 queries that had one. Above 0.12 the number hidden grows quickly.
"""

import logging
import math
import os
from dataclasses import dataclass

from lean_explore.models import SearchResult

logger = logging.getLogger(__name__)

MIN_RELEVANCE_ENV = "LEAN_EXPLORE_MCP_MIN_RELEVANCE"
"""Results scored below this are left out of a summary; 0 keeps them all."""

DEFAULT_MIN_RELEVANCE = 0.12
ALWAYS_KEPT = 3
"""The first results are shown whatever their relevance."""

CONFIDENT_RELEVANCE = 0.4
"""A search whose best result scores below this has no confident match."""


@dataclass(frozen=True)
class RelevantResults:
    """The results of a search worth showing."""

    results: list[SearchResult]
    omitted: int = 0
    """How many results were left out."""

    confident: bool = True
    """False when even the best result probably is not what was asked for."""


def min_relevance_from_env() -> float:
    """The cutoff to use; an invalid setting is logged and ignored."""
    value = os.getenv(MIN_RELEVANCE_ENV, "").strip()
    if not value:
        return DEFAULT_MIN_RELEVANCE
    try:
        cutoff = float(value)
    except ValueError:
        cutoff = math.nan
    if not 0 <= cutoff <= 1:  # Also refuses NaN.
        logger.warning(
            "%s must be a number from 0 to 1; using %s",
            MIN_RELEVANCE_ENV,
            DEFAULT_MIN_RELEVANCE,
        )
        return DEFAULT_MIN_RELEVANCE
    return cutoff


def select_relevant(results: list[SearchResult], cutoff: float) -> RelevantResults:
    """Leave out the results a decision model rated below the cutoff.

    Without any relevance (a style without a decision model, or a model that
    failed or timed out) every result is kept. Results past those the model
    read rank below all of them and are left out too, unless the cutoff is 0.

    Args:
        results: The results of one search, best first.
        cutoff: The lowest relevance to show, from 0 (show everything) to 1.

    Returns:
        The results to show, in the same order.
    """
    scores = [r.relevance for r in results if r.relevance is not None]
    if not scores:
        return RelevantResults(results)
    kept = [
        result
        for position, result in enumerate(results)
        if cutoff <= 0
        or position < ALWAYS_KEPT
        or (result.relevance is not None and result.relevance >= cutoff)
    ]
    return RelevantResults(
        results=kept,
        omitted=len(results) - len(kept),
        confident=max(scores) >= CONFIDENT_RELEVANCE,
    )
