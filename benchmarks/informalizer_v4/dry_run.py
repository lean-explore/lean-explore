"""Dry run: count every prompt a run would send, and price it.

For each input route and group size, the input database is copied and
production's informalization step runs on the sample's targets with an
offline generator. It answers every request with canned descriptions and
counts the prompt's tokens, so the prompts are the ones a paid run sends,
built by the same code; only the answers are fake. Visible output and
reasoning tokens cannot be measured offline: they come from
``assumptions.json`` and are reported separately. Grading prompts are
rendered from the reference for every graded declaration.

Nothing here opens a network connection or reads a key.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.calls import reservation_for
from benchmarks.informalizer_v4.config import (
    Arm,
    GradingConfig,
    ModelSettings,
    Price,
    Prices,
)
from benchmarks.informalizer_v4.generate import (
    arm_targets,
    prepare_database,
    run_production,
)
from benchmarks.informalizer_v4.plan import CAP_HEADROOM, cap
from benchmarks.informalizer_v4.population import read_rows
from benchmarks.informalizer_v4.providers import FakeGenerator, requested_names
from benchmarks.informalizer_v4.reference import Export, build_packet
from benchmarks.informalizer_v4.sample import Sample
from benchmarks.informalizer_v4.verdicts import render, template

PER_MILLION = 1e6


class CountingGenerator:
    """Answer offline and count what each prompt would cost to send."""

    def __init__(self, counter: Callable[[str], int]) -> None:
        """Create the generator with a token counter."""
        self.counter = counter
        self.fake = FakeGenerator(counter)
        self.calls = 0
        self.prompt_tokens = 0
        self.declarations = 0
        self.largest_prompt = 0

    async def generate(self, prompt: str) -> str | None:
        """Count the prompt and answer it with canned descriptions."""
        tokens = self.counter(prompt)
        self.calls += 1
        self.prompt_tokens += tokens
        self.declarations += len(requested_names(prompt))
        self.largest_prompt = max(self.largest_prompt, tokens)
        return await self.fake.generate(prompt)


@dataclass(frozen=True)
class PromptCount:
    """The requests one input route and group size would send."""

    calls: int
    prompt_tokens: int
    declarations: int
    """Declarations asked for, counted once per request that names them."""

    largest_prompt: int
    targets: int
    graded: int


async def count_prompts(
    arm: Arm,
    sample: Sample,
    database: Path,
    scratch: Path,
    counter: Callable[[str], int],
    through: int | None = None,
) -> PromptCount:
    """Run production offline on an arm's targets and count its prompts."""
    targets, graded, _ = arm_targets(
        sample, read_rows(database), arm.model.group_size, through
    )
    work = scratch / f"{arm.input}-g{arm.model.group_size}" / "lean_explore.db"
    prepare_database(database, work, targets)
    generator = CountingGenerator(counter)
    await run_production(work, arm, generator)  # type: ignore[arg-type]
    return PromptCount(
        generator.calls,
        generator.prompt_tokens,
        generator.declarations,
        generator.largest_prompt,
        len(targets),
        len(graded),
    )


def _dollars(
    prompt: float, visible: float, reasoning: float, price: Price
) -> dict[str, float]:
    """Dollars of input, visible output and reasoning tokens."""
    split = {
        "input_usd": prompt * price.input / PER_MILLION,
        "visible_usd": visible * price.output / PER_MILLION,
        "reasoning_usd": reasoning * price.output / PER_MILLION,
    }
    return {**split, "total_usd": sum(split.values())}


def generation_estimate(arm: Arm, count: PromptCount, price: Price) -> dict[str, Any]:
    """Tokens and dollars of one arm, from counted prompts and assumed outputs."""
    assumed = arm.model.estimate
    prompt = count.prompt_tokens + assumed.request_overhead_tokens * count.calls
    visible = assumed.output_tokens_per_declaration * count.declarations
    reasoning = assumed.reasoning_tokens_per_declaration * count.declarations
    return {
        "arm": arm.id,
        "calls": count.calls,
        "generated": count.targets,
        "graded": count.graded,
        "prompt_tokens": prompt,
        "visible_tokens": visible,
        "reasoning_tokens": reasoning,
        **_dollars(prompt, visible, reasoning, price),
        "largest_prompt": count.largest_prompt,
    }


@dataclass(frozen=True)
class GradingTokens:
    """Counted grading prompt sizes for a set of graded declarations."""

    items: int
    first_prompt_tokens: int
    review_prompt_mean: float
    largest_prompt: int


def count_grading(
    graded: Iterable[str],
    export: Export,
    grading: GradingConfig,
    counter: Callable[[str], int],
    extras: Sequence[str] = (),
    description_tokens: int = 180,
) -> GradingTokens:
    """Count grading prompts for every graded (arm, declaration) pair.

    Args:
        graded: One name per graded description, repeated across arms; this
            assumes no two arms return the same text, which overstates.
        export: Grading reference.
        grading: Grading settings.
        counter: Token counter.
        extras: Packets of gold items, already rendered.
        description_tokens: Assumed tokens of one description.
    """
    first, review = template("first_pass"), template("review")
    names = Counter(name for name in graded if name in export.constants)
    sizes = {}
    for name in names:
        packet = build_packet(name, export, grading.packet).text
        sizes[name] = (
            counter(render(first, packet, "")),
            counter(render(review, packet, "")),
        )
    for index, packet in enumerate(extras):
        sizes[f"\x00gold{index}"] = (
            counter(render(first, packet, "")),
            counter(render(review, packet, "")),
        )
        names[f"\x00gold{index}"] += 1
    items = sum(names.values())
    if not items:
        return GradingTokens(0, 0, 0.0, 0)
    first_total = (
        sum(sizes[n][0] * c for n, c in names.items()) + items * description_tokens
    )
    review_total = (
        sum(sizes[n][1] * c for n, c in names.items()) + items * description_tokens
    )
    largest = max(max(pair) for pair in sizes.values()) + description_tokens
    return GradingTokens(items, first_total, review_total / items, largest)


def grading_estimate(
    tokens: GradingTokens, grading: GradingConfig, prices: Prices
) -> dict[str, Any]:
    """Tokens and dollars of both grading stages.

    The first pass grades every item once per vote. The reviewer sees the
    flagged share and the audited share of the rest, and escalated items
    get the remaining votes; both shares are assumptions until a pilot
    measures them.
    """
    first, reviewer = grading.first_pass, grading.reviewer
    first_calls = tokens.items * grading.first_pass_votes
    flag = grading.flag_rate_assumption
    reviewed = tokens.items * (flag + (1 - flag) * grading.audit_fraction)
    escalated = (
        reviewed * grading.escalation_rate_assumption * (grading.escalation_votes - 1)
    )
    review_calls = reviewed + escalated
    stages = {
        "first_pass": _stage(
            first,
            first_calls,
            tokens.first_prompt_tokens * grading.first_pass_votes,
            prices,
        ),
        "reviewer": _stage(
            reviewer, review_calls, review_calls * tokens.review_prompt_mean, prices
        ),
    }
    total = {
        key: sum(stage[key] for stage in stages.values())
        for key in stages["first_pass"]
    }
    return {**stages, "total": total, "items": tokens.items}


def _stage(
    settings: ModelSettings, calls: float, prompt: float, prices: Prices
) -> dict[str, float]:
    """Tokens and dollars of one grading stage."""
    visible = calls * settings.estimate.output_tokens_per_request
    reasoning = calls * settings.estimate.reasoning_tokens_per_request
    price = prices.price(settings.price)
    return {
        "calls": calls,
        "prompt_tokens": prompt,
        "visible_tokens": visible,
        "reasoning_tokens": reasoning,
        **_dollars(prompt, visible, reasoning, price),
    }


def prices_used(
    arms: Sequence[Arm], grading: GradingConfig, prices: Prices
) -> list[dict[str, Any]]:
    """The price entry and rates the estimate charges each account."""
    accounts = [(arm.id, arm.model) for arm in arms] + [
        ("grading:first_pass", grading.first_pass),
        ("grading:reviewer", grading.reviewer),
    ]
    rows = []
    for account, settings in accounts:
        price = prices.price(settings.price)
        rows.append(
            {
                "account": account,
                "provider": settings.provider,
                "effort": settings.reasoning_effort or "default",
                "price": settings.price,
                "input": price.input,
                "output": price.output,
            }
        )
    return rows


def caps_for(
    arms: Sequence[Arm],
    generation: Mapping[str, Mapping[str, Any]],
    grading: GradingConfig,
    grading_cost: Mapping[str, Any],
    tokens: GradingTokens,
    prices: Prices,
    headroom: float = CAP_HEADROOM,
) -> dict[str, float]:
    """Spending cap of every account the plan allows to spend."""
    caps = {}
    for arm in arms:
        row = generation[arm.id]
        worst = reservation_for(
            row["largest_prompt"], arm.model, prices.price(arm.model.price)
        )
        caps[arm.id] = cap(row["total_usd"], worst, arm.model.max_concurrent, headroom)
    for stage, settings in (
        ("first_pass", grading.first_pass),
        ("reviewer", grading.reviewer),
    ):
        worst = reservation_for(
            tokens.largest_prompt, settings, prices.price(settings.price)
        )
        caps[f"grading:{stage}"] = cap(
            grading_cost[stage]["total_usd"], worst, settings.max_concurrent, headroom
        )
    return caps


async def estimate_sample(
    sample: Sample,
    arms: Sequence[Arm],
    databases: Mapping[str, Path],
    scratch: Path,
    counter: Callable[[str], int],
    prices: Prices,
    through: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], PromptCount]]:
    """Count prompts once per input route and group size; estimate every arm.

    Prompts depend on the input and the group size only, not on the model or
    the effort, so arms that share both share one offline run.
    """
    for arm in arms:
        prices.price(arm.model.price)  # A missing price fails before counting.
    counts: dict[tuple[str, int], PromptCount] = {}
    generation = {}
    for arm in arms:
        key = (arm.input, arm.model.group_size)
        if key not in counts:
            counts[key] = await count_prompts(
                arm, sample, databases[arm.input], scratch, counter, through
            )
        price = prices.price(arm.model.price)
        generation[arm.id] = generation_estimate(arm, counts[key], price)
    return generation, counts


def graded_by_arm(
    sample: Sample,
    arms: Sequence[Arm],
    databases: Mapping[str, Path],
    through: int | None,
) -> list[str]:
    """One name per graded description across arms."""
    stored = {
        key: {row.name for row in read_rows(path)} for key, path in databases.items()
    }
    wanted = sample.all_graded(through)
    return [name for arm in arms for name in wanted if name in stored[arm.input]]
