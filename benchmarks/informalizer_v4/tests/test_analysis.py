"""Analysis helpers: stopping rule, paired tests, interaction, inputs, frontier."""

from typing import Any

import pytest

from benchmarks.informalizer_v4.analyze import stopping_status
from benchmarks.informalizer_v4.breakdowns import (
    cluster_bootstrap_upper,
    error_counts,
    file_breakdown,
    input_breakdown,
    weighted_estimate,
    weighted_status,
)
from benchmarks.informalizer_v4.compare import (
    interaction_tests,
    interactions_by_input,
    one_factor_pairs,
    paired_comparison,
)
from benchmarks.informalizer_v4.costs import frontier
from benchmarks.informalizer_v4.misses import adjusted_upper, unflagged_counts
from benchmarks.informalizer_v4.sample import Sample, sample_from_body
from benchmarks.informalizer_v4.stats import upper_bound
from benchmarks.informalizer_v4.tiers import (
    Tier,
    TiersConfig,
)

TIERS = TiersConfig(0.0001, 0.95, 302000, 500, {"x": Tier("x", "declarations", 1, 1)})


def sample_with(looks: list[list[int]], **extra: Any) -> Sample:
    """A sample with the given looks and attributes, and nothing else."""
    frame_counts = extra.pop("frame_counts", {})
    return sample_from_body(
        {
            "tier": "x",
            "design": "declarations",
            "seed": 1,
            "graded": [],
            "supplement": [],
            "files": [],
            "strata": {},
            "modules": {},
            "looks": looks,
            "stage_size": 1,
            "frame": {
                "size": 0,
                "sha256": "",
                "excluded": {},
                "databases": {},
                "input_status": frame_counts,
            },
            **extra,
        }
    )


def test_stopping_rule() -> None:
    """Futility, certification at a look, continuation and failure."""
    plan = sample_with([[32188, 0], [57737, 1]])
    assert stopping_status(1, 1, 500, plan, TIERS).startswith("futile")
    assert stopping_status(1, 1, 600, plan, TIERS) == "continue"
    assert stopping_status(0, 0, 32188, plan, TIERS) == "certified at 32188"
    assert stopping_status(1, 1, 57737, plan, TIERS) == "certified at 57737"
    assert stopping_status(2, 2, 40000, plan, TIERS) == "cannot certify"
    single = sample_with([])
    assert stopping_status(0, 0, 2000, single, TIERS) == "not ruled out"
    assert stopping_status(0, 0, 30000, single, TIERS) == "within target"


def test_unresolved_items_are_bounded_both_ways() -> None:
    """Unresolved items never rule an arm out, and never let it certify."""
    plan = sample_with([[32188, 0], [57737, 1]])
    single = sample_with([])
    assert stopping_status(0, 5, 600, single, TIERS) == "not ruled out"
    assert stopping_status(5, 5, 600, single, TIERS).startswith("futile")
    assert stopping_status(0, 1, 32188, plan, TIERS) == "continue"
    assert stopping_status(0, 1, 57737, plan, TIERS) == "certified at 57737"
    assert stopping_status(1, 2, 57737, plan, TIERS).startswith("undecided")
    assert stopping_status(0, 1, 30000, single, TIERS) == "not ruled out"
    verdicts = ["wrong", "undescribed", "unresolved", "unresolved", "faithful"]
    assert error_counts(verdicts) == {
        "wrong": 1,
        "undescribed": 1,
        "unresolved": 2,
        "errors_low": 2,
        "errors_high": 4,
    }


def test_paired_comparison_counts_discordant_pairs() -> None:
    """Only declarations both arms graded count; the test is exact."""
    first = {"a": "wrong", "b": "wrong", "c": "faithful", "d": "wrong"}
    second = {"a": "faithful", "b": "wrong", "c": "faithful", "d": "incomplete"}
    first["e"], second["e"] = "no_reference", "wrong"
    result = paired_comparison(first, second)
    counts = [result[k] for k in ("pairs", "only_first", "only_second", "both")]
    assert counts == [4, 2, 0, 1]
    assert result["p_value"] == pytest.approx(0.5)


def summary(route: str, effort: str) -> dict[str, Any]:
    """A generation summary with the factors that matter here."""
    return {"input": route, "model_key": "m", "effort": effort, "group_size": 8}


def four_arms() -> dict[str, dict[str, Any]]:
    """Parser and exact routes, reasoning off and high."""
    return {
        f"{route}__m__{effort}__g8": summary(route, effort)
        for route in ("parser", "exact")
        for effort in ("none", "high")
    }


def test_one_factor_pairs_and_interaction() -> None:
    """Pairs differ in one factor; the interaction contrasts reasoning across routes."""
    summaries = four_arms()
    pairs = one_factor_pairs(summaries)
    assert len(pairs) == 4
    assert {factor for _, _, factor in pairs} == {"input", "effort"}
    names = [f"d{i}" for i in range(10)]
    table = {arm: dict.fromkeys(names, "faithful") for arm in summaries}
    for name in names[:6]:
        table["parser__m__none__g8"][name] = "wrong"
    (test,) = interaction_tests(table, summaries)
    wrong = test["wrong"]
    assert wrong == {"parser_off": 6, "parser_on": 0, "exact_off": 0, "exact_on": 0}
    assert test["reasoning_helps_more_on_parser"] == 6
    assert test["p_value"] == pytest.approx(2 / 64)
    assert "by_file" not in test
    modules = {name: "A" if name < "d3" else "B" for name in names}
    (by_file,) = interaction_tests(table, summaries, modules)
    assert by_file["by_file"]["files_reasoning_helps_more_on_parser"] == 2
    assert by_file["by_file"]["p_value"] == pytest.approx(0.5)


def test_interaction_within_input_labels() -> None:
    """Restricted to one input label, the test sees only that label's names."""
    summaries = four_arms()
    names = [f"d{i}" for i in range(10)]
    table = {arm: dict.fromkeys(names, "faithful") for arm in summaries}
    for name in names[:4]:
        table["parser__m__none__g8"][name] = "wrong"
    labels = {n: "wrong" if n < "d5" else "exact" for n in names}
    sample = sample_with([], input_status=labels)
    result = interactions_by_input(table, summaries, sample)
    assert result["wrong"][0]["declarations"] == 5
    assert result["wrong"][0]["reasoning_helps_more_on_parser"] == 4
    assert result["exact"][0]["reasoning_helps_more_on_parser"] == 0


def test_input_breakdown_and_weighted_rate() -> None:
    """Per-label rates are exact; the overall rate is weighted to the frame."""
    names = [f"w{i}" for i in range(100)] + [f"e{i}" for i in range(100)]
    labels = {n: "wrong" if n.startswith("w") else "exact" for n in names}
    verdicts = dict.fromkeys(names, "faithful")
    for name in names[:10]:
        verdicts[name] = "wrong"
    sample = sample_with(
        [],
        input_status=labels,
        input_allocation={"wrong": 100, "exact": 100},
        frame_counts={"wrong": 1000, "exact": 9000},
    )
    by_label = input_breakdown(verdicts, sample, 0.95)
    assert (by_label["wrong"]["wrong"], by_label["exact"]["wrong"]) == (10, 0)
    estimate = weighted_estimate(by_label, sample, 0.95)
    assert estimate is not None
    assert estimate["rate"] == pytest.approx(0.1 * 0.1)
    expected = 0.1 * upper_bound(10, 100, 0.975) + 0.9 * upper_bound(0, 100, 0.975)
    assert estimate["wrong_upper"] == pytest.approx(expected)
    assert estimate["error_upper"] == pytest.approx(expected)
    assert weighted_status(by_label, estimate, TIERS) == "not ruled out"
    strict = TiersConfig(0.0001, 0.95, 302000, 50, TIERS.tiers)
    assert weighted_status(by_label, estimate, strict).startswith("futile")
    assert weighted_estimate(by_label, sample_with([]), 0.95) is None


def test_weighted_rate_counts_undescribed_and_bounds_unresolved() -> None:
    """The weighted path counts errors exactly as the unweighted one does."""
    names = [f"w{i}" for i in range(100)] + [f"e{i}" for i in range(100)]
    labels = {n: "wrong" if n.startswith("w") else "exact" for n in names}
    verdicts = dict.fromkeys(names, "faithful")
    verdicts.update({"w0": "wrong", "w1": "wrong", "w2": "undescribed"})
    verdicts.update({"w3": "unresolved", "w4": "unresolved", "w5": "unresolved"})
    verdicts["e0"] = "unresolved"
    sample = sample_with(
        [],
        input_status=labels,
        input_allocation={"wrong": 100, "exact": 100},
        frame_counts={"wrong": 1000, "exact": 9000},
    )
    by_label = input_breakdown(verdicts, sample, 0.95)
    assert by_label["wrong"]["errors_low"] == 3
    assert by_label["wrong"]["errors_high"] == 6
    estimate = weighted_estimate(by_label, sample, 0.95)
    assert estimate is not None
    assert estimate["rate"] == pytest.approx(0.1 * 0.02)
    assert estimate["error_rate_low"] == pytest.approx(0.1 * 0.03)
    assert estimate["error_rate_high"] == pytest.approx(0.1 * 0.06 + 0.9 * 0.01)

    def bound(errors: int) -> float:
        return upper_bound(errors, 100, 0.975)

    assert estimate["wrong_upper"] == pytest.approx(0.1 * bound(2) + 0.9 * bound(0))
    assert estimate["error_upper_if_unresolved_faithful"] == pytest.approx(
        0.1 * bound(3) + 0.9 * bound(0)
    )
    assert estimate["error_upper"] == pytest.approx(0.1 * bound(6) + 0.9 * bound(1))
    lax = TiersConfig(0.06, 0.95, 302000, 50, TIERS.tiers)
    assert estimate["wrong_upper"] < 0.06 < estimate["error_upper"]
    assert weighted_status(by_label, estimate, lax) == "not ruled out"


def test_weighted_futility_counts_undescribed_not_unresolved() -> None:
    """Grading failures alone never rule an arm out; missing descriptions do."""
    names = [f"w{i}" for i in range(100)] + [f"e{i}" for i in range(100)]
    sample = sample_with(
        [],
        input_status={n: "wrong" if n.startswith("w") else "exact" for n in names},
        input_allocation={"wrong": 100, "exact": 100},
        frame_counts={"wrong": 1000, "exact": 9000},
    )
    strict = TiersConfig(0.0001, 0.95, 302000, 50, TIERS.tiers)
    statuses = []
    for verdict in ("unresolved", "undescribed"):
        rows = input_breakdown(dict.fromkeys(names, verdict), sample, 0.95)
        estimate = weighted_estimate(rows, sample, 0.95)
        assert estimate is not None
        statuses.append(weighted_status(rows, estimate, strict))
    assert statuses[0] == "not ruled out" and statuses[1].startswith("futile")


def test_upper_with_misses_counts_unaudited_unflagged_main_items() -> None:
    """Hand-computed: 0 wrong of 100; 80 unflagged, 4 audited; 0 missed of 40."""
    names = [f"m{i}" for i in range(100)] + [f"s{i}" for i in range(50)]
    assignments: list[dict[str, Any]] = [
        {"arm": "a", "name": n, "item": f"i{n}"} for n in names
    ]
    assignments.append({"arm": "a", "name": "m0", "item": "gold", "gold": True})
    outcomes = {
        f"i{n}": {
            "first_pass": "faithful",
            "flagged": n in {f"m{i}" for i in range(20)},
            "audited": n in {"m20", "m21", "m22", "m23", "s0", "s1"},
        }
        for n in names
    }
    outcomes["gold"] = {"first_pass": "faithful", "flagged": False, "audited": False}
    counts = unflagged_counts(assignments, outcomes, set(names[:100]))
    assert counts == {"a": (80, 4)}
    audit = {"audited": 40, "wrong_found": 0}
    # UB(0, 100; 0.975) = 1 - 0.025 ** (1 / 100) = 0.0362167
    # UB(0, 40; 0.975) = 1 - 0.025 ** (1 / 40) = 0.0880973
    # 0.0362167 + (80 - 4) / 100 * 0.0880973 = 0.1031706
    assert adjusted_upper(0, 100, counts["a"], audit, 0.95) == pytest.approx(
        0.1031706, abs=1e-7
    )
    assert adjusted_upper(0, 100, (80, 4), {"audited": 0}, 0.95) is None


def test_frontier_keeps_non_dominated_arms() -> None:
    """An arm that is both dearer and less accurate than another is dropped."""
    points = [
        {"arm": "cheap", "wrong_rate": 0.01, "cost_per_1000": 0.1},
        {"arm": "good", "wrong_rate": 0.0, "cost_per_1000": 1.0},
        {"arm": "bad", "wrong_rate": 0.02, "cost_per_1000": 2.0},
        {"arm": "unpriced", "wrong_rate": 0.0, "cost_per_1000": None},
    ]
    assert frontier(points) == ["cheap", "good"]


def test_file_bootstrap_widens_the_bound_when_errors_cluster() -> None:
    """Hand-computed: ten files of ten, all ten errors in one file.

    Each draw takes ten files, so the rate is K / 10 with K ~ Binomial(10,
    0.1); P(K <= 2) = 0.930 and P(K <= 3) = 0.987, so the 95% bound is 0.3,
    against 0.164 for the exact bound on 100 independent declarations.
    """
    clustered = [(10, 10)] + [(10, 0)] * 9
    assert cluster_bootstrap_upper(clustered, 0.95) == pytest.approx(0.3)
    assert upper_bound(10, 100, 0.95) == pytest.approx(0.1637, abs=1e-4)
    spread = [(10, 1)] * 10
    assert cluster_bootstrap_upper(spread, 0.95) == pytest.approx(0.1)
    assert cluster_bootstrap_upper([(10, 0)] * 10, 0.95) == 0.0
    assert cluster_bootstrap_upper([], 0.95) is None


def test_file_breakdown_bootstraps_wrong_and_error_rates() -> None:
    """Undescribed and unresolved items count in the error bound only."""
    verdicts = {f"f{i}.d{j}": "faithful" for i in range(10) for j in range(10)}
    verdicts.update({f"f0.d{j}": "wrong" for j in range(5)})
    verdicts.update({f"f0.d{j}": "unresolved" for j in range(5, 10)})
    modules = {name: name.split(".")[0] for name in verdicts}
    plain = file_breakdown(verdicts, modules, 0.95)
    assert "wrong_upper_file_bootstrap" not in plain
    result = file_breakdown(verdicts, modules, 0.95, bootstrap=True)
    assert result["files_with_wrong"] == 1
    assert result["wrong_upper_file_bootstrap"] == pytest.approx(0.15)
    assert result["error_upper_file_bootstrap"] == pytest.approx(0.3)
