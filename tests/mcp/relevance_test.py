"""Tests for leaving results that do not fit the query out of a summary."""

import pytest

from lean_explore.mcp.relevance import (
    DEFAULT_MIN_RELEVANCE,
    MIN_RELEVANCE_ENV,
    min_relevance_from_env,
    select_relevant,
)
from tests.mcp.conftest import make_result


def _results(*scores: float | None):
    return [make_result(i, relevance=s) for i, s in enumerate(scores, start=1)]


def test_results_past_those_scored_are_left_out():
    """Results the model never read rank below everything it did read."""
    selected = select_relevant(_results(0.9, 0.8, 0.7, 0.6, None, None), 0.12)
    assert [r.id for r in selected.results] == [1, 2, 3, 4]
    assert selected.omitted == 2 and selected.confident


def test_zero_keeps_everything():
    """A cutoff of 0 turns the filter off but still judges confidence."""
    selected = select_relevant(_results(0.1, 0.0, 0.0, 0.0, None), 0)
    assert len(selected.results) == 5 and not selected.confident


def test_no_results():
    """An empty search stays empty."""
    assert select_relevant([], 0.12).results == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", DEFAULT_MIN_RELEVANCE),
        ("0", 0.0),
        ("0.3", 0.3),
        ("1.5", DEFAULT_MIN_RELEVANCE),
        ("-1", DEFAULT_MIN_RELEVANCE),
        ("nan", DEFAULT_MIN_RELEVANCE),
        ("high", DEFAULT_MIN_RELEVANCE),
    ],
)
def test_cutoff_setting(monkeypatch, value, expected):
    """A valid setting is used; an invalid one falls back to the default."""
    monkeypatch.setenv(MIN_RELEVANCE_ENV, value)
    assert min_relevance_from_env() == expected
