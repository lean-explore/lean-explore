"""Tests for turning search results into a summary."""

from lean_explore.mcp.relevance import MIN_RELEVANCE_ENV
from lean_explore.mcp.summary import NO_CONFIDENT_MATCH, summarize_search
from lean_explore.models import SearchResult


def result(declaration_id: int, relevance: float | None) -> SearchResult:
    """A result that the decision model rated so."""
    return SearchResult(
        id=declaration_id,
        name=f"d{declaration_id}",
        module="M",
        docstring=None,
        source_text="def d := 1",
        source_link="https://example.com",
        dependencies=None,
        informalization="**Short.** And the rest.",
        relevance=relevance,
    )


def test_weak_matches_are_left_out_and_counted(monkeypatch):
    """What stays is short; what goes is counted, unless it is asked for."""
    monkeypatch.delenv(MIN_RELEVANCE_ENV, raising=False)
    results = [result(i, r) for i, r in enumerate([0.9, 0.5, 0.3, 0.05, 0.01])]

    summary = summarize_search("q", results)
    assert [r.id for r in summary.results] == [0, 1, 2]
    assert (summary.count, summary.omitted_weak_matches) == (3, 2)
    assert summary.results[0].description == "Short."
    assert summary.note is None

    everything = summarize_search("q", results, include_weak_matches=True)
    assert (everything.count, everything.omitted_weak_matches) == (5, None)


def test_notes():
    """A note says when no match is confident, or what to do without any."""
    weak = summarize_search("q", [result(1, 0.1)], nothing_found="Try again.")
    assert weak.note == NO_CONFIDENT_MATCH
    assert summarize_search("q", [], nothing_found="Try again.").note == "Try again."
    assert summarize_search("q", []).note is None
