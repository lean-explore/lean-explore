"""Statistics against values computed independently."""

import pytest

from benchmarks.informalizer_v4 import stats


@pytest.mark.parametrize("trials", [626, 2000, 30000])
def test_upper_bound_with_no_errors_has_closed_form(trials: int) -> None:
    """With no errors the exact bound is 1 - alpha ** (1 / n)."""
    assert stats.upper_bound(0, trials) == pytest.approx(
        1 - 0.05 ** (1 / trials), rel=1e-9
    )


def test_upper_bound_is_close_to_the_rule_of_three() -> None:
    """The rule of three approximates the exact bound for large samples."""
    assert stats.upper_bound(0, 30000) == pytest.approx(3 / 30000, rel=0.01)


def test_upper_bound_with_errors_leaves_alpha_in_the_tail() -> None:
    """At the bound, observing so few errors has probability alpha."""
    for errors in (1, 2):
        bound = stats.upper_bound(errors, 2000)
        assert stats.binomial_cdf(errors, 2000, bound) == pytest.approx(0.05, abs=1e-9)


def test_lower_bound_with_one_error_has_closed_form() -> None:
    """With one error the lower bound is 1 - (1 - alpha) ** (1 / n)."""
    assert stats.lower_bound(1, 513) == pytest.approx(1 - 0.95 ** (1 / 513), rel=1e-9)


def test_required_sample_sizes_for_one_in_ten_thousand() -> None:
    """Declarations needed for a 0.01% bound with 0 to 3 errors."""
    sizes = [stats.required_sample_size(0.0001, errors) for errors in range(4)]
    assert sizes == [29956, 47437, 62956, 77535]


def test_two_sided_interval_with_no_errors() -> None:
    """The two-sided interval puts half of alpha in the upper tail."""
    low, high = stats.clopper_pearson(0, 10)
    assert low == 0.0
    assert high == pytest.approx(1 - 0.025**0.1, rel=1e-9)


def test_exact_mcnemar_p_values() -> None:
    """Exact p-values from the binomial distribution with p = 1/2."""
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert stats.mcnemar_exact(2, 8) == pytest.approx(2 * 56 / 1024)


def test_paired_sample_size_for_the_reasoning_effect() -> None:
    """1.45% against 0.10% needs 673 pairs, 585 when the errors are nested."""
    assert stats.mcnemar_sample_size(0.0145, 0.001) == 673
    assert stats.mcnemar_sample_size(0.0145, 0.001, both_rate=0.001) == 585


def test_certification_plan_and_its_risk() -> None:
    """The stored certification looks follow from the target and alpha shares."""
    looks = stats.design_plan(0.0001, [0, 1], [0.8, 0.2])
    assert [(look.n, look.accept_max) for look in looks] == [(32188, 0), (57737, 1)]
    assert stats.plan_outcomes(looks, 0.0001).certify <= 0.05 + 1e-12
    assert stats.plan_outcomes(looks, 0.0).expected_n == pytest.approx(32188)


def test_finite_population_bound() -> None:
    """No error in 30,000 of 302,000 leaves at most 28 in the population."""
    assert stats.hypergeometric_upper_count(0, 30000, 302000) == 28


def test_intracluster_correlation() -> None:
    """Undefined without errors; positive when errors share clusters."""
    assert stats.intracluster_correlation([(10, 0), (5, 0)]) is None
    clustered = stats.intracluster_correlation([(10, 5), (10, 0), (10, 0), (10, 0)])
    assert clustered is not None and clustered > 0
