"""Exact statistics for rare error rates.

Everything here is exact binomial or hypergeometric arithmetic: Clopper-Pearson
bounds, the sample size that certifies a target rate, McNemar's exact test for
paired arms, and the operating characteristics of a group-sequential
certification plan. No approximation is used where a claim depends on it.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass


def _log_pmf(successes: int, trials: int, rate: float) -> float:
    """Log probability of ``successes`` in ``trials`` at ``rate``."""
    if rate <= 0.0:
        return 0.0 if successes == 0 else -math.inf
    if rate >= 1.0:
        return 0.0 if successes == trials else -math.inf
    return (
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        + successes * math.log(rate)
        + (trials - successes) * math.log1p(-rate)
    )


def binomial_pmf(successes: int, trials: int, rate: float) -> float:
    """Probability of exactly ``successes`` in ``trials`` at ``rate``."""
    if not 0 <= successes <= trials:
        return 0.0
    return math.exp(_log_pmf(successes, trials, rate))


def binomial_cdf(successes: int, trials: int, rate: float) -> float:
    """Probability of at most ``successes`` in ``trials`` at ``rate``."""
    if successes < 0:
        return 0.0
    if successes >= trials:
        return 1.0
    if successes <= trials // 2:
        terms = (binomial_pmf(i, trials, rate) for i in range(successes + 1))
        return min(1.0, math.fsum(terms))
    upper = (binomial_pmf(i, trials, rate) for i in range(successes + 1, trials + 1))
    return max(0.0, 1.0 - math.fsum(upper))


def _bisect_rate(
    predicate_high: Callable[[float], bool], iterations: int = 200
) -> float:
    """Find the smallest rate at which a monotone condition holds, by bisection."""
    low, high = 0.0, 1.0
    for _ in range(iterations):
        middle = (low + high) / 2
        if predicate_high(middle):
            high = middle
        else:
            low = middle
    return high


def upper_bound(errors: int, trials: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper confidence bound on a rate.

    Args:
        errors: Observed errors.
        trials: Observed trials.
        confidence: One-sided confidence level.

    Returns:
        The largest rate at which seeing at most ``errors`` still has
        probability ``1 - confidence``; 1 when every trial failed.
    """
    _check(errors, trials)
    if errors >= trials:
        return 1.0
    alpha = 1.0 - confidence
    return _bisect_rate(lambda rate: binomial_cdf(errors, trials, rate) <= alpha)


def lower_bound(errors: int, trials: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) lower confidence bound on a rate."""
    _check(errors, trials)
    if errors == 0:
        return 0.0
    alpha = 1.0 - confidence
    return _bisect_rate(
        lambda rate: 1.0 - binomial_cdf(errors - 1, trials, rate) > alpha
    )


def clopper_pearson(
    errors: int, trials: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Two-sided exact confidence interval on a rate."""
    tail = (1.0 + confidence) / 2
    return lower_bound(errors, trials, tail), upper_bound(errors, trials, tail)


def _check(errors: int, trials: int) -> None:
    """Reject counts that cannot be binomial observations."""
    if trials < 1 or not 0 <= errors <= trials:
        raise ValueError(f"invalid counts: {errors} of {trials}")


def required_sample_size(
    target: float, max_errors: int, confidence: float = 0.95
) -> int:
    """Smallest sample that certifies ``rate <= target`` with ``max_errors`` seen.

    Args:
        target: Rate to certify.
        max_errors: Errors that may be observed.
        confidence: One-sided confidence level.

    Returns:
        The smallest ``n`` with ``P(X <= max_errors | n, target) <= 1 - confidence``.
    """
    alpha = 1.0 - confidence
    high = max(1, max_errors + 1)
    while binomial_cdf(max_errors, high, target) > alpha:
        high *= 2
    low = max_errors
    while high - low > 1:
        middle = (low + high) // 2
        if binomial_cdf(max_errors, middle, target) > alpha:
            low = middle
        else:
            high = middle
    return high


def hypergeometric_upper_count(
    errors: int, sample: int, population: int, confidence: float = 0.95
) -> int:
    """Exact upper bound on the number of errors in a finite population.

    Args:
        errors: Errors seen in a simple random sample.
        sample: Sample size.
        population: Population size.
        confidence: One-sided confidence level.

    Returns:
        The largest error count ``D`` for which seeing at most ``errors`` has
        probability above ``1 - confidence``.
    """
    alpha = 1.0 - confidence
    low, high = errors, population - sample + errors
    while high - low > 0:
        middle = (low + high + 1) // 2
        if _hypergeometric_cdf(errors, sample, middle, population) > alpha:
            low = middle
        else:
            high = middle - 1
    return low


def _hypergeometric_cdf(
    errors: int, sample: int, defects: int, population: int
) -> float:
    """Probability of at most ``errors`` defects in a sample without replacement."""

    def log_choose(n: int, k: int) -> float:
        if k < 0 or k > n:
            return -math.inf
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    total = log_choose(population, sample)
    terms = (
        math.exp(
            log_choose(defects, i)
            + log_choose(population - defects, sample - i)
            - total
        )
        for i in range(errors + 1)
    )
    return min(1.0, math.fsum(terms))


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    smaller = min(only_first, only_second)
    return min(1.0, 2.0 * binomial_cdf(smaller, discordant, 0.5))


def design_effect(cluster_size: float, correlation: float) -> float:
    """Variance inflation of a cluster sample with intra-cluster correlation."""
    return 1.0 + (cluster_size - 1.0) * correlation


def intracluster_correlation(clusters: Sequence[tuple[int, int]]) -> float | None:
    """ANOVA estimate of the intra-cluster correlation of a binary outcome.

    Args:
        clusters: ``(size, errors)`` of each cluster.

    Returns:
        The estimate, or None when it is undefined (no errors, or fewer than
        two clusters).
    """
    sizes = [size for size, _ in clusters if size > 0]
    total, count = sum(sizes), len(sizes)
    errors = sum(error for size, error in clusters if size > 0)
    if count < 2 or errors in (0, total):
        return None
    mean = errors / total
    between = sum(s * (e / s - mean) ** 2 for s, e in clusters if s > 0) / (count - 1)
    within = sum(e * (1 - e / s) for s, e in clusters if s > 0) / (total - count)
    size0 = (total - sum(s * s for s in sizes) / total) / (count - 1)
    denominator = between + (size0 - 1) * within
    return None if denominator == 0 else (between - within) / denominator


@dataclass(frozen=True)
class Look:
    """One look of a group-sequential plan."""

    n: int
    """Cumulative graded declarations at this look."""

    accept_max: int
    """Certify at this look when cumulative errors are at most this."""


@dataclass(frozen=True)
class PlanOutcome:
    """Operating characteristics of a sequential plan at one true rate."""

    certify: float
    """Probability of certifying at some look."""

    by_look: tuple[float, ...]
    """Probability of certifying at each look."""

    expected_n: float
    """Expected graded declarations, counting a futility stop at the look
    where it is detected (an upper bound: a stop can be declared as soon as
    the excess error is seen)."""


def plan_outcomes(looks: Sequence[Look], rate: float) -> PlanOutcome:
    """Exact operating characteristics of a curtailed group-sequential plan.

    The plan certifies at the first look whose cumulative errors are at most
    that look's acceptance number, and stops as soon as errors exceed the last
    look's acceptance number, since certification is then impossible.

    Args:
        looks: Looks with increasing ``n`` and non-decreasing ``accept_max``.
        rate: True error rate.

    Returns:
        The probability of certifying, overall and by look, and the expected
        sample size.
    """
    _check_looks(looks)
    ceiling = looks[-1].accept_max
    continuing = [1.0] + [0.0] * ceiling
    by_look, expected, previous = [], 0.0, 0
    for look in looks:
        step = [binomial_pmf(i, look.n - previous, rate) for i in range(ceiling + 1)]
        reached = [
            sum(continuing[j] * step[x - j] for j in range(x + 1))
            for x in range(ceiling + 1)
        ]
        alive = sum(continuing)
        accepted = sum(reached[: look.accept_max + 1])
        stopped = alive - sum(reached[look.accept_max + 1 :])
        expected += look.n * stopped
        by_look.append(accepted)
        continuing = [0.0] * (look.accept_max + 1) + reached[look.accept_max + 1 :]
        previous = look.n
    expected += previous * sum(continuing)
    return PlanOutcome(sum(by_look), tuple(by_look), expected)


def _check_looks(looks: Sequence[Look]) -> None:
    """Reject plans whose looks are not increasing."""
    if not looks:
        raise ValueError("a plan needs at least one look")
    for before, after in zip(looks, looks[1:]):
        if after.n <= before.n or after.accept_max < before.accept_max:
            raise ValueError("looks must increase in n and not decrease in accept_max")


def design_plan(
    target: float,
    accept_numbers: Sequence[int],
    alpha_shares: Sequence[float],
    confidence: float = 0.95,
) -> list[Look]:
    """Build the shortest plan whose false-certification risk is ``1 - confidence``.

    Look ``i`` gets the smallest ``n`` such that the probability of certifying
    by that look, if the true rate equals ``target``, is at most the cumulative
    share of ``1 - confidence`` given by ``alpha_shares``.

    Args:
        target: Rate to certify.
        accept_numbers: Acceptance number of each look.
        alpha_shares: Share of the error risk spent at each look; sums to 1.
        confidence: Confidence of the certification.

    Returns:
        The looks of the plan.
    """
    if len(accept_numbers) != len(alpha_shares) or abs(sum(alpha_shares) - 1) > 1e-9:
        raise ValueError("one alpha share per look, summing to 1")
    alpha, spent = 1.0 - confidence, 0.0
    looks: list[Look] = []
    for accept, share in zip(accept_numbers, alpha_shares):
        spent += share * alpha
        low = looks[-1].n if looks else accept
        high = max(low + 1, required_sample_size(target, accept, confidence))
        while plan_outcomes([*looks, Look(high, accept)], target).certify > spent:
            high *= 2
        while high - low > 1:
            middle = (low + high) // 2
            risk = plan_outcomes([*looks, Look(middle, accept)], target).certify
            low, high = (middle, high) if risk > spent else (low, middle)
        looks.append(Look(high, accept))
    return looks


def _mcnemar_critical(discordant: int, alpha: float) -> int:
    """Largest count ``k`` with the exact two-sided McNemar p-value at most ``alpha``.

    Returns -1 when no split of ``discordant`` pairs is significant.
    """
    critical = -1
    for smaller in range(discordant // 2 + 1):
        if 2.0 * binomial_cdf(smaller, discordant, 0.5) <= alpha:
            critical = smaller
        else:
            break
    return critical


def mcnemar_power(
    pairs: int,
    first_rate: float,
    second_rate: float,
    alpha: float = 0.05,
    both_rate: float | None = None,
) -> float:
    """Exact power of the two-sided McNemar test for two arms on the same items.

    Args:
        pairs: Declarations graded in both arms.
        first_rate: Error rate of the first arm.
        second_rate: Error rate of the second arm.
        alpha: Significance level.
        both_rate: Rate at which both arms err on the same declaration; by
            default errors are independent across arms.

    Returns:
        The probability that the test rejects equal error rates.
    """
    both = first_rate * second_rate if both_rate is None else both_rate
    discordant_rate = first_rate + second_rate - 2 * both
    if discordant_rate <= 0:
        return 0.0
    share = (first_rate - both) / discordant_rate
    mean = pairs * discordant_rate
    limit = min(pairs, int(mean + 12 * math.sqrt(mean + 1) + 20))
    power = 0.0
    for discordant in range(limit + 1):
        critical = _mcnemar_critical(discordant, alpha)
        if critical < 0:
            continue
        reject = (
            binomial_cdf(critical, discordant, share)
            + 1.0
            - binomial_cdf(discordant - critical - 1, discordant, share)
        )
        power += binomial_pmf(discordant, pairs, discordant_rate) * min(1.0, reject)
    return power


def mcnemar_sample_size(
    first_rate: float,
    second_rate: float,
    power: float = 0.8,
    alpha: float = 0.05,
    both_rate: float | None = None,
) -> int:
    """Smallest number of paired declarations giving the requested power.

    Power of an exact test is not quite monotone in the sample size; the
    search returns the first size found by doubling and bisection at which
    the power reaches the target. ``both_rate`` is as in ``mcnemar_power``.
    """
    high = 16
    while mcnemar_power(high, first_rate, second_rate, alpha, both_rate) < power:
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        if mcnemar_power(middle, first_rate, second_rate, alpha, both_rate) < power:
            low = middle
        else:
            high = middle
    return high
