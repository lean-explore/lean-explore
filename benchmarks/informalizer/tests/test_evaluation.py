"""Tests of the judge, calibration, round trip and search metrics."""

import json

import numpy as np
import pytest

from benchmarks.informalizer.calibrate import agreement
from benchmarks.informalizer.comparisons import bootstrap_interval, default_pairs
from benchmarks.informalizer.judge import (
    UNDESCRIBED,
    aggregate,
    majority,
    parts_of,
    ratings_of,
    summarize,
)
from benchmarks.informalizer.queries import BenchmarkQuery
from benchmarks.informalizer.round_trip import candidate_theorem, reference_theorem
from benchmarks.informalizer.score_search import ranking_scores

PARTS = [{"id": "P1", "text": "G is a group"}, {"id": "P2", "text": "ab = ba"}]


def rating(p1: str, p2: str, unsupported: str = "none") -> str:
    """A judge answer rating the two parts of ``PARTS``."""
    return json.dumps(
        {
            "ratings": [{"id": "P1", "rating": p1}, {"id": "P2", "rating": p2}],
            "unsupported": unsupported,
        }
    )


def test_parts_and_ratings_are_read_strictly():
    """Parts and ratings are read strictly."""
    assert parts_of(
        'Sure: {"parts": [{"id": "P1", "role": "conclusion", "text": "x"}]}'
    ) == [{"id": "P1", "role": "conclusion", "text": "x"}]
    assert parts_of('{"parts": []}') is None
    assert ratings_of(rating("match", "minor"), PARTS) == {
        "P1": "match",
        "P2": "minor",
        "unsupported": "none",
    }
    assert ratings_of('{"ratings": [{"id": "P1", "rating": "match"}]}', PARTS) is None
    assert parts_of('{"parts": [{"text": "no id"}, {"id": ["P1"]}]}') is None


def test_unusable_ratings_are_rejected_without_crashing():
    """Odd values make an answer unusable instead of crashing or scoring 0."""
    assert ratings_of(rating("match", "match", "odd"), PARTS) is None
    assert ratings_of(rating("match", "none"), PARTS) is None
    listed = json.dumps({"ratings": [{"id": "P1", "rating": ["match"]}]})
    assert ratings_of(listed, PARTS) is None
    claims = json.loads(rating("match", "match"))
    claims["unsupported"] = ["a claim"]
    assert ratings_of(json.dumps(claims), PARTS) is None
    for empty in (None, "", " "):
        claims["unsupported"] = empty
        assert ratings_of(json.dumps(claims), PARTS) is None
    assert ratings_of(rating("Match", "MINOR"), PARTS)["P2"] == "minor"


def test_majority_breaks_ties_towards_the_worse_rating():
    """Majority breaks ties towards the worse rating."""
    assert majority(["match", "match", "major"]) == "match"
    assert majority(["match", "minor"]) == "minor"


def test_scores_follow_leanscorer_levels():
    """Scores follow leanscorer levels."""
    votes = [ratings_of(rating("match", "minor"), PARTS)] * 2
    votes.append(ratings_of(rating("match", "major"), PARTS))
    verdict = aggregate(votes)
    assert verdict["score"] == 0.5 and not verdict["faithful"]
    assert aggregate([ratings_of(rating("match", "match"), PARTS)])["faithful"]
    assert aggregate([ratings_of(rating("minor", "minor"), PARTS)])["score"] == 0.25
    assert aggregate([ratings_of(rating("match", "major"), PARTS)])["score"] == 0.0


def test_summaries_compare_paired_declarations():
    """Summaries compare paired declarations."""

    def verdict(arm: str, name: str, score: float, majors: int) -> dict:
        return {
            "arm": arm,
            "name": name,
            "described": True,
            "score": score,
            "faithful": score == 1.0,
            "majors": majors,
        }

    results = [
        verdict("m/per-file", "a", 1.0, 0),
        verdict("m/current", "a", 0.5, 0),
        verdict("m/per-file", "b", 0.0, 1),
        {"arm": "m/current", "name": "b"} | UNDESCRIBED,
    ]
    pairs = default_pairs(["published", "m/current", "m/per-file"])
    assert pairs[-1] == "m/per-file:m/current"
    efforts = default_pairs(["m-default/current", "m-low/current"])
    assert efforts[-1] == "m-low/current:m-default/current"
    summary = summarize(results, pairs)
    assert summary["arms"]["m/per-file"]["major"] == 0.5
    # An undescribed declaration stays in the mean, as a failure.
    current = summary["arms"]["m/current"]
    assert current["judged"] == 2 and current["described"] == 1
    assert current["score"] == 0.25 and current["major"] == 0.5
    assert summary["comparisons"]["m/per-file:m/current"]["declarations"] == 2


def test_agreement_matches_hand_computed_values():
    """Agreement matches hand computed values."""
    pairs = [(True, True), (True, False), (False, False), (False, True)]
    result = agreement(pairs)
    assert result["precision"] == 0.5 and result["recall"] == 0.5
    assert result["kappa"] == 0.0
    perfect = agreement([(True, True), (False, False)])
    assert perfect["f1"] == 1.0 and perfect["kappa"] == 1.0


def test_candidates_are_cleaned_for_lean():
    """Candidates are cleaned for lean."""
    answer = (
        "Here it is.\n```lean\nimport Mathlib\nopen Real\n"
        "lemma candidate (x : ℝ) : x = x := by sorry\n```"
    )
    assert candidate_theorem(answer) == (
        "open Real\ntheorem candidate (x : ℝ) : x = x := by sorry"
    )
    lean4 = "```lean4\ntheorem t : True := by sorry\n```"
    assert candidate_theorem(lean4) == "theorem t : True := by sorry"
    assert candidate_theorem("no code here") is None
    assert reference_theorem("Nat.cast_pos") == (
        "theorem reference_statement : type_of% @_root_.Nat.cast_pos := by sorry"
    )


def test_ranking_scores_use_linear_gains():
    """Ranking scores use linear gains."""
    query = BenchmarkQuery("q", "text", "Formal", "test", {"a": 3, "b": 1})
    scores = ranking_scores(["x", "a", "b"], query)
    assert scores["success@1"] == 0.0 and scores["success@10"] == 1.0
    assert scores["mrr@10"] == 0.5
    ideal = 3 + 1 / np.log2(3)
    assert np.isclose(scores["ndcg@10"], (3 / np.log2(3) + 1 / 2) / ideal)


def test_bootstrap_interval_brackets_the_mean():
    """Bootstrap interval brackets the mean."""
    differences = np.array([0.0, 1.0] * 50)
    low, high = bootstrap_interval(differences)
    assert low < 0.5 < high


def test_cluster_bootstrap_preserves_related_variants():
    """Identical variants provide one independent draw, not fifty."""
    differences = np.array([1.0] * 50 + [-1.0] * 50)
    clustered = bootstrap_interval(differences, groups=["a"] * 50 + ["b"] * 50)
    assert clustered == (-1.0, 1.0)
    low, high = bootstrap_interval(differences)
    assert low > -0.5 and high < 0.5


def test_cluster_bootstrap_keeps_query_weighted_estimate():
    """Unequal cluster sizes use sums and counts rather than mean of means."""
    values = np.array([1.0, 1.0, 1.0, -1.0])
    actual = bootstrap_interval(values, seed=3, groups=["a", "a", "a", "b"])
    draws = np.random.default_rng(3).integers(0, 2, (10_000, 2))
    means = np.array([3.0, -1.0])[draws].sum(axis=1) / np.array([3, 1])[draws].sum(
        axis=1
    )
    assert actual == tuple(np.quantile(means, [0.025, 0.975]))
    assert bootstrap_interval(
        values, groups=["a", "b", "c", "d"]
    ) == bootstrap_interval(values)


def test_cluster_bootstrap_validates_alignment():
    """Misaligned grouping fails instead of producing misleading intervals."""
    with pytest.raises(ValueError, match="align"):
        bootstrap_interval(np.array([1.0, 0.0]), groups=["a"])
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_interval(np.array([]))
    assert "m/batched:m/current" in default_pairs(
        ["published", "m/current", "m/batched"]
    )


def test_search_empty_split_stops_before_loading_index(tmp_path, monkeypatch):
    """A split mismatch fails before embedding or expensive index work."""
    from types import SimpleNamespace

    from benchmarks.informalizer import score_search

    arguments = SimpleNamespace(out=tmp_path, inputs=tmp_path, queries=[], split="test")
    monkeypatch.setattr(score_search, "_arguments", lambda: arguments)
    monkeypatch.setattr(score_search, "arm_descriptions", lambda _: {})
    monkeypatch.setattr(score_search, "load_targets", lambda _: [{"name": "a"}])
    monkeypatch.setattr(
        score_search,
        "load_queries",
        lambda _: [BenchmarkQuery("q", "query", "Formal", "development", {"a": 3})],
    )
    with pytest.raises(ValueError, match="No queries"):
        score_search.main()
