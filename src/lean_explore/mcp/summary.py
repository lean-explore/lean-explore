"""Turning the results of a search into a short summary for an agent.

The MCP ``search`` tool and the ``/search/summary`` endpoint of the website
both answer with it, so that they show the same results for a query.
"""

from lean_explore.mcp.relevance import min_relevance_from_env, select_relevant
from lean_explore.models import (
    SearchResult,
    SearchResultSummary,
    SearchSummaryResponse,
    extract_bold_description,
)

NO_CONFIDENT_MATCH = (
    "No confident match: these are only the closest results. Try rewording the "
    "query; the index may not have this declaration."
)


def summarize_search(
    query: str,
    results: list[SearchResult],
    *,
    include_weak_matches: bool = False,
    nothing_found: str | None = None,
) -> SearchSummaryResponse:
    """Keep what an agent needs to choose among the results of a search.

    Args:
        query: The query as asked.
        results: What the search found, best first.
        include_weak_matches: Also keep the results that probably do not fit.
        nothing_found: What to advise when there is no result at all.

    Returns:
        The id, name, module, and short description of each result kept, how
        many were left out, and a note when none is a confident match.
    """
    cutoff = 0.0 if include_weak_matches else min_relevance_from_env()
    selected = select_relevant(results, cutoff)
    note = None if selected.confident else NO_CONFIDENT_MATCH
    if not selected.results:
        note = nothing_found
    return SearchSummaryResponse(
        query=query,
        results=[
            SearchResultSummary(
                id=result.id,
                name=result.name,
                module=result.module,
                description=extract_bold_description(result.informalization),
            )
            for result in selected.results
        ],
        count=len(selected.results),
        omitted_weak_matches=selected.omitted or None,
        note=note,
    )
