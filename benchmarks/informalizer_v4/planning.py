"""The dry run: count and price every request of a run, and write its plan."""

import dataclasses
from typing import Any

from benchmarks.informalizer_v4.analyze import ESTIMATE_FILE, load_arm_summaries
from benchmarks.informalizer_v4.common import write_json
from benchmarks.informalizer_v4.dry_run import (
    GradingTokens,
    caps_for,
    count_grading,
    estimate_sample,
    graded_by_arm,
    grading_estimate,
    prices_used,
    reservations,
)
from benchmarks.informalizer_v4.gold import load_seeds
from benchmarks.informalizer_v4.grade import gold_packets
from benchmarks.informalizer_v4.plan import (
    CAP_HEADROOM,
    RefusedToSpend,
    build_plan,
    write_plan,
)
from benchmarks.informalizer_v4.reference import Export
from benchmarks.informalizer_v4.runner import (
    STAGES,
    Configs,
    Setup,
    counter_for,
    current_inputs,
    load_configs,
    reference,
)
from benchmarks.informalizer_v4.sample import Sample, load_sample
from benchmarks.informalizer_v4.tables import (
    CAP_COLUMNS,
    GENERATION_COLUMNS,
    GRADING_COLUMNS,
    PRICE_COLUMNS,
    cap_rows,
    grading_rows,
    table,
)
from benchmarks.informalizer_v4.tokens import TokenCounter

SYNCHRONOUS_NOTE = (
    "Each OpenRouter request is one synchronous chat completion at the listed "
    "per-token rates, since the pipeline has no batch route; plan-based usage "
    "is converted at the same rates."
)


def _grading_cost(
    setup: Setup,
    configs: Configs,
    sample: Sample,
    export: Export,
    counter: TokenCounter,
    gold: bool,
) -> tuple[GradingTokens, dict[str, Any]]:
    """Grading token counts and their price for every arm of the run."""
    extras = []
    if gold:
        records = gold_packets(load_seeds(), export, configs.grading)
        extras = [record["packet"] for record in records]
    graded = graded_by_arm(sample, configs.arms, setup.databases, setup.through)
    tokens = count_grading(graded, export, configs.grading, counter, extras)
    return tokens, grading_estimate(tokens, configs.grading, configs.prices)


def require_generated_arms(setup: Setup, configs: Configs) -> None:
    """Refuse a plan that leaves out an arm the run root already generated.

    ``grade`` grades every finished arm of the run root and needs each in the
    plan, so a new dry run in a run root that holds generated arms names
    them again beside the arms it adds.

    Raises:
        RefusedToSpend: If a generated arm is not among the selected arms.
    """
    selected = {arm.id for arm in configs.arms}
    left_out = sorted(set(load_arm_summaries(setup.root)) - selected)
    if left_out:
        raise RefusedToSpend(
            f"{setup.root} already holds generated arms {', '.join(left_out)}; "
            "name them in --arms beside the new arms, and give the databases "
            "they read"
        )


def _prices(configs: Configs) -> dict[str, Any]:
    """When the prices were checked, and the entry each account is charged."""
    prices = configs.prices
    return {
        "as_of": prices.as_of,
        "source": prices.source,
        "status": prices.status,
        "used": prices_used(configs.arms, configs.grading, prices),
    }


async def command_dry_run(
    setup: Setup, gold: bool = True, headroom: float = CAP_HEADROOM
) -> dict[str, Any]:
    """Count and price every request of the run; write the plan.

    Args:
        setup: Paths and options.
        gold: Whether grading includes the gold items.
        headroom: Factor on each estimate that sets its spending cap.

    Returns:
        The estimate, with the plan.
    """
    configs = load_configs(dataclasses.replace(setup, offline=False))
    require_generated_arms(setup, configs)
    sample, export = load_sample(setup.root), reference(setup)
    counter = counter_for(setup)
    generation, _ = await estimate_sample(
        sample,
        configs.arms,
        setup.databases,
        setup.root / "dry-run",
        counter,
        configs.prices,
        setup.through,
    )
    tokens, grading_cost = _grading_cost(setup, configs, sample, export, counter, gold)
    reserved = reservations(
        configs.arms, generation, configs.grading, tokens, configs.prices
    )
    estimates = {
        **generation,
        **{f"grading:{stage}": grading_cost[stage] for stage in STAGES},
    }
    caps = caps_for(estimates, reserved, headroom)
    inputs = current_inputs(setup, sample, export)
    plan = build_plan(inputs, configs.arms, configs.grading, caps, setup.through)
    write_plan(setup.root, plan)
    estimate = {
        "tokenizer": counter.name,
        "prices": _prices(configs),
        "generation": generation,
        "grading": grading_cost,
        "reservations": reserved,
        "plan": plan,
    }
    write_json(setup.root / ESTIMATE_FILE, estimate)
    return estimate


def render_estimate(estimate: dict[str, Any]) -> str:
    """The dry run's tables and the plan id."""
    plan, prices = estimate["plan"], estimate["prices"]
    return "\n\n".join(
        [
            f"Token counts: {estimate['tokenizer']}. Prices as of {prices['as_of']} "
            f"({prices['status']}): {prices['source']}",
            "Generation:",
            table(list(estimate["generation"].values()), GENERATION_COLUMNS),
            "Grading:",
            table(grading_rows(estimate["grading"]), GRADING_COLUMNS),
            f"Prices charged. {SYNCHRONOUS_NOTE}",
            table(prices.get("used", []), PRICE_COLUMNS),
            "Spending caps. Each request reserves the most it can cost (prompt "
            "bytes as tokens, plus its output cap at the output price); one whose "
            "reservation would pass its account's cap is not sent:",
            table(cap_rows(estimate), CAP_COLUMNS),
            f"Overall cap ${plan['overall_cap']:,.2f}. Plan id {plan['id']}.",
        ]
    )
