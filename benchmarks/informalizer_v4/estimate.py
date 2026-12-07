"""Cost of every arm at every tier, measured here and projected to Mathlib.

The measured estimate draws each tier's sample from the given databases and
counts its prompts as the dry run does. The projection takes the prompt
tokens per generated declaration and the requests per generated declaration
measured there, and applies them to the population's tier sizes: a files
tier generates its files' declarations; a declarations tier of ``n`` graded
declarations in groups of ``g`` generates about ``N(1 - (1 - n/N)^g)``
declarations, since each sampled declaration brings its whole request
group. That formula assumes full groups and so slightly overstates.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.config import (
    Arm,
    Prices,
)
from benchmarks.informalizer_v4.dry_run import (
    PromptCount,
    count_grading,
    estimate_sample,
    graded_by_arm,
    grading_estimate,
)
from benchmarks.informalizer_v4.population import CLASSES, COMMON_CLASSES, Frame
from benchmarks.informalizer_v4.sample import make_sample, sample_from_body
from benchmarks.informalizer_v4.tiers import (
    Tier,
    TiersConfig,
)

PER_MILLION = 1e6


@dataclass(frozen=True)
class Measured:
    """Figures of one input route and group size, per generated declaration."""

    prompt_tokens: float
    calls: float


def measured(
    counts: Mapping[tuple[str, int], PromptCount],
) -> dict[tuple[str, int], Measured]:
    """Per-declaration prompt tokens and requests of each input and group size."""
    return {
        key: Measured(c.prompt_tokens / c.declarations, c.calls / c.declarations)
        for key, c in counts.items()
        if c.declarations
    }


async def estimate_tiers(
    tiers: TiersConfig,
    frame: Frame,
    arms: Sequence[Arm],
    resources: Mapping[str, Any],
    counter: Callable[[str], int],
    scratch: Path,
) -> dict[str, Any]:
    """Estimate every tier on the given databases.

    Args:
        tiers: Tier definitions to draw samples from.
        frame: Sampling frame of the given databases.
        arms: Arms to estimate.
        resources: ``databases``, ``export``, ``grading``, ``prices`` and
            ``gold_packets``.
        counter: Token counter.
        scratch: Directory for working copies.

    Returns:
        Per tier: sample sizes, generation estimate per arm, grading
        estimate, and the measured per-declaration figures.
    """
    databases, prices = resources["databases"], resources["prices"]
    result = {}
    for name, tier in tiers.tiers.items():
        sample = sample_from_body(make_sample(tier, frame))
        generation, counts = await estimate_sample(
            sample, arms, databases, scratch / name, counter, prices
        )
        graded = graded_by_arm(sample, arms, databases, None)
        tokens = count_grading(
            graded,
            resources["export"],
            resources["grading"],
            counter,
            resources["gold_packets"],
        )
        result[name] = {
            "graded": len(sample.graded),
            "supplement": len(sample.supplement),
            "generation": generation,
            "grading": grading_estimate(tokens, resources["grading"], prices),
            "measured": measured(counts),
        }
    return result


def projected_graded(tier: Tier, tiers: TiersConfig) -> float:
    """Graded declarations of a tier on the population.

    The supplement is counted at its largest: every rare class and the
    route-differing declarations topped up from nothing.
    """
    if tier.design == "files":
        per_file = tiers.population_declarations / max(tiers.population_files, 1)
        return max(tier.size * per_file, tier.min_declarations)
    rare = len([c for c in CLASSES if c not in COMMON_CLASSES]) + 1
    return tier.size + tier.supplement_per_class * rare


def projected_generated(tier: Tier, tiers: TiersConfig, group_size: int) -> float:
    """Declarations generated to grade a tier on the population."""
    graded = projected_graded(tier, tiers)
    if tier.design == "files":
        return graded
    population = tiers.population_declarations
    return population * (1 - (1 - min(graded / population, 1.0)) ** group_size)


def project_arm(
    arm: Arm, tier: Tier, tiers: TiersConfig, figures: Measured, prices: Prices
) -> dict[str, Any]:
    """Projected generation tokens and dollars of one arm at one tier."""
    generated = projected_generated(tier, tiers, arm.model.group_size)
    assumed = arm.model.estimate
    calls = generated * figures.calls
    prompt = generated * figures.prompt_tokens + assumed.request_overhead_tokens * calls
    visible = generated * assumed.output_tokens_per_declaration
    reasoning = generated * assumed.reasoning_tokens_per_declaration
    price = prices.price(arm.model.price)
    dollars = {
        "input_usd": prompt * price.input / PER_MILLION,
        "visible_usd": visible * price.output / PER_MILLION,
        "reasoning_usd": reasoning * price.output / PER_MILLION,
    }
    return {
        "arm": arm.id,
        "calls": calls,
        "generated": generated,
        "graded": projected_graded(tier, tiers),
        "prompt_tokens": prompt,
        "visible_tokens": visible,
        "reasoning_tokens": reasoning,
        **dollars,
        "total_usd": sum(dollars.values()),
    }


def project_grading(
    tier: Tier, tiers: TiersConfig, arms: Sequence[Arm], basis: Mapping[str, Any]
) -> dict[str, Any]:
    """Projected grading dollars of a tier, scaled per graded item from ``basis``."""
    items = basis["items"]
    scale = projected_graded(tier, tiers) * len(arms) / items if items else 0.0
    return {
        stage: {key: value * scale for key, value in basis[stage].items()}
        for stage in ("first_pass", "reviewer", "total")
    } | {"items": projected_graded(tier, tiers) * len(arms)}


def project(
    tiers: TiersConfig,
    arms: Sequence[Arm],
    basis: Mapping[str, Any],
    prices: Prices,
) -> dict[str, Any]:
    """Project every tier of ``tiers`` from one measured tier.

    Args:
        tiers: Population tiers, such as ``tiers.json``.
        arms: Arms to project.
        basis: One tier's measured estimate from ``estimate_tiers``.
        prices: Prices file.

    Returns:
        Per tier: generation rows per arm and the grading estimate.
    """
    figures = basis["measured"]
    result = {}
    for name, tier in tiers.tiers.items():
        rows = [
            project_arm(
                arm, tier, tiers, figures[(arm.input, arm.model.group_size)], prices
            )
            for arm in arms
            if (arm.input, arm.model.group_size) in figures
        ]
        result[name] = {
            "generation": {row["arm"]: row for row in rows},
            "grading": project_grading(tier, tiers, arms, basis["grading"]),
        }
    return result
