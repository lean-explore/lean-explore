"""The figures DESIGN.md quotes, computed by the benchmark's own statistics."""

from collections.abc import Sequence
from typing import Any

from benchmarks.informalizer_v4.stats import (
    Look,
    hypergeometric_upper_count,
    lower_bound,
    mcnemar_power,
    mcnemar_sample_size,
    plan_outcomes,
    required_sample_size,
    upper_bound,
)
from benchmarks.informalizer_v4.tables import table
from benchmarks.informalizer_v4.tiers import (
    TiersConfig,
)

SIZES = (626, 700, 950, 2000, 29956, 32188, 57737)
RATES = (0.0, 0.00001, 0.00002, 0.00005, 0.0001, 0.0002)
COMPARISONS = ((0.0145, 0.001), (0.001, 0.0001), (0.0145, 0.0001), (0.005, 0.001))


def bounds_rows(confidence: float) -> list[dict[str, Any]]:
    """One-sided upper bounds for 0, 1 and 2 errors at each tier size."""
    return [
        {"n": n, **{f"e{k}": 100 * upper_bound(k, n, confidence) for k in range(3)}}
        for n in SIZES
    ]


def required_rows(target: float, confidence: float) -> list[dict[str, Any]]:
    """Declarations needed to show the target with 0 to 3 errors."""
    return [
        {"errors": k, "n": required_sample_size(target, k, confidence)}
        for k in range(4)
    ]


def plan_rows(looks: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    """Operating characteristics of the certification plan."""
    plan = [Look(n, accept) for n, accept in looks]
    single = Look(required_sample_size(0.0001, 0), 0)
    rows = []
    for rate in RATES:
        outcome = plan_outcomes(plan, rate)
        rows.append(
            {
                "rate_pct": 100 * rate,
                "certify": outcome.certify,
                "expected_n": outcome.expected_n,
                "single_stage": plan_outcomes([single], rate).certify,
            }
        )
    return rows


def mcnemar_rows(power: float = 0.8) -> list[dict[str, Any]]:
    """Paired declarations needed to detect each difference."""
    rows = []
    for first, second in COMPARISONS:
        rows.append(
            {
                "first_pct": 100 * first,
                "second_pct": 100 * second,
                "independent": mcnemar_sample_size(first, second, power),
                "nested": mcnemar_sample_size(first, second, power, both_rate=second),
                "power_700": mcnemar_power(700, first, second),
                "power_2000": mcnemar_power(2000, first, second),
            }
        )
    return rows


def futility_limit(target: float, confidence: float, errors: int = 1) -> int:
    """Largest sample in which ``errors`` wrong descriptions rule the target out.

    The exact lower bound falls as the sample grows, so a bisection finds the
    last sample size whose bound still exceeds the target.
    """
    low, high = errors, errors
    while lower_bound(errors, high, confidence) > target:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if lower_bound(errors, middle, confidence) > target:
            low = middle
        else:
            high = middle
    return low


BOUNDS_COLUMNS = (
    ("n", "n", ",d"),
    ("e0", "0 wrong", ".4f"),
    ("e1", "1 wrong", ".4f"),
    ("e2", "2 wrong", ".4f"),
)
PLAN_COLUMNS = (
    ("rate_pct", "true rate %", ".4f"),
    ("certify", "plan", ".3f"),
    ("expected_n", "expected n", ",.0f"),
    ("single_stage", "single stage", ".3f"),
)
MCNEMAR_COLUMNS = (
    ("first_pct", "rate A %", ".2f"),
    ("second_pct", "rate B %", ".2f"),
    ("independent", "independent", ",d"),
    ("nested", "nested", ",d"),
    ("power_700", "power at 700", ".3f"),
    ("power_2000", "power at 2,000", ".3f"),
)


def _tail(tiers: TiersConfig) -> list[str]:
    """Futility limits, the population bound and the file bound in words."""
    target, confidence = tiers.target_wrong_rate, tiers.confidence
    population = tiers.population_declarations
    limits = ", ".join(
        f"{k} wrong up to {futility_limit(target, confidence, k):,}" for k in (1, 2, 3)
    )
    worst = hypergeometric_upper_count(0, 30000, population, confidence)
    files = 100 * upper_bound(0, 26, confidence)
    return [
        f"The target is ruled out by {limits} graded declarations.",
        f"Zero wrong in 30,000 of {population:,}: at most {worst} wrong in the "
        "population.",
        f"Whole files, 26 files with no wrong description: up to {files:.2f}% of "
        "files may hold one.",
    ]


def render(tiers: TiersConfig) -> str:
    """All design figures as Markdown."""
    target, confidence = tiers.target_wrong_rate, tiers.confidence
    certification = tiers.tiers.get("certification")
    looks: tuple[tuple[int, int], ...] = ((32188, 0), (57737, 1))
    if certification and certification.looks:
        looks = certification.looks
    parts = [
        "Upper bounds (%, one-sided, exact) for 0, 1 and 2 wrong:",
        table(bounds_rows(confidence), BOUNDS_COLUMNS),
        "Declarations needed for the target:",
        table(
            required_rows(target, confidence),
            [("errors", "wrong allowed", "d"), ("n", "n", ",d")],
        ),
        "Certification plan, probability of certifying and expected n:",
        table(plan_rows(looks), PLAN_COLUMNS),
        "Paired declarations for 80% power (exact McNemar, two-sided, alpha 0.05):",
        table(mcnemar_rows(), MCNEMAR_COLUMNS),
        *_tail(tiers),
    ]
    return "\n\n".join(parts) + "\n"
