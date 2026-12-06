"""The benchmark's commands, as functions the command line calls."""

import dataclasses
import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.analyze import (
    ESTIMATE_FILE,
    SETTINGS_FILE,
    analyze,
    load_arm_summaries,
)
from benchmarks.informalizer_v4.calls import JournaledGenerator, Pricing
from benchmarks.informalizer_v4.common import write_json
from benchmarks.informalizer_v4.config import (
    Arm,
    GradingConfig,
    Prices,
    TiersConfig,
    load_arms,
    load_assumptions,
    load_grading,
    load_prices,
    load_tiers,
)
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
from benchmarks.informalizer_v4.generate import (
    arm_directory,
    generate_arm,
    load_descriptions,
)
from benchmarks.informalizer_v4.gold import load_seeds
from benchmarks.informalizer_v4.grade import (
    collect_items,
    gold_packets,
    grade_items,
    grading_directory,
    write_grading,
)
from benchmarks.informalizer_v4.input_status import DEFAULT_PREFIXES, load_input_labels
from benchmarks.informalizer_v4.journal import (
    CallJournal,
    Ledger,
    SpendCapReached,
    run_lock,
)
from benchmarks.informalizer_v4.plan import (
    CAP_HEADROOM,
    CONFIG_FILES,
    build_plan,
    check_plan,
    config_digests,
    ensure_mode,
    require_confirmation,
    write_plan,
)
from benchmarks.informalizer_v4.population import (
    Frame,
    build_frame,
    database_digests,
    read_rows,
)
from benchmarks.informalizer_v4.providers import build_generator
from benchmarks.informalizer_v4.reference import Export, load_export
from benchmarks.informalizer_v4.sample import (
    Sample,
    freeze_sample,
    load_sample,
    make_sample,
)
from benchmarks.informalizer_v4.tables import (
    CAP_COLUMNS,
    GENERATION_COLUMNS,
    GRADING_COLUMNS,
    PRICE_COLUMNS,
    cap_rows,
    grading_rows,
    table,
)
from benchmarks.informalizer_v4.tokens import TokenCounter, load_counter
from benchmarks.informalizer_v4.verdicts import is_verdict

OFFLINE_PRICE = "fake"
STAGES = ("first_pass", "reviewer")

SYNCHRONOUS_NOTE = (
    "Each OpenRouter request is one synchronous chat completion at the listed "
    "per-token rates, since the pipeline has no batch route; plan-based usage "
    "is converted at the same rates."
)


@dataclass(frozen=True)
class Setup:
    """Paths and options shared by the commands."""

    config_directory: Path
    tiers_path: Path
    databases: dict[str, Path]
    reference: Path | None = None
    run_root: Path | None = None
    arm_ids: tuple[str, ...] = ()
    through: int | None = None
    tokenizer: str | None = None
    offline: bool = False
    """Send every request to the offline provider instead of the configured one."""

    route_column: str = "route"
    input_status: tuple[Path, ...] = ()
    """Ground-truth findings on the parser route's inputs, files or folders."""

    input_prefixes: tuple[str, ...] = DEFAULT_PREFIXES

    @property
    def root(self) -> Path:
        """The run root, which most commands require."""
        if self.run_root is None:
            raise ValueError("this command needs --run-root")
        return self.run_root


@dataclass(frozen=True)
class Configs:
    """Every configuration file, loaded."""

    arms: list[Arm]
    grading: GradingConfig
    prices: Prices
    tiers: TiersConfig


def load_configs(setup: Setup) -> Configs:
    """Load the configuration; keep arms whose input database is given.

    Raises:
        SystemExit: If a configuration file is missing.
    """
    directory = setup.config_directory
    missing = [
        name
        for name in CONFIG_FILES
        if name != "tiers.json" and not (directory / name).is_file()
    ]
    if missing:
        raise SystemExit(
            f"{directory} lacks {', '.join(missing)}; the README's configuration "
            "table says what each file holds"
        )
    assumptions = load_assumptions(directory / "assumptions.json")
    arms = load_arms(directory / "arms.json", assumptions, list(setup.arm_ids) or None)
    arms = [arm for arm in arms if arm.input in setup.databases or not setup.databases]
    grading = load_grading(directory / "grading.json", assumptions)
    if setup.offline:
        arms = [offline_arm(arm) for arm in arms]
        grading = dataclasses.replace(
            grading,
            first_pass=_offline(grading.first_pass),
            reviewer=_offline(grading.reviewer),
        )
    return Configs(
        arms,
        grading,
        load_prices(directory / "prices.json"),
        load_tiers(setup.tiers_path),
    )


def _offline(settings: Any) -> Any:
    """Settings that send to the offline provider at no cost."""
    return dataclasses.replace(settings, provider="fake", price=OFFLINE_PRICE)


def offline_arm(arm: Arm) -> Arm:
    """The same arm, answered offline."""
    return dataclasses.replace(arm, model=_offline(arm.model))


def reference(setup: Setup) -> Export:
    """The grading reference."""
    if setup.reference is None:
        raise ValueError("this command needs --reference")
    return load_export(setup.reference)


def build_sampling_frame(setup: Setup, export: Export) -> Frame:
    """The frame: declarations stored in both V4 inputs and in the reference."""
    rows = {
        key: read_rows(path, setup.route_column)
        for key, path in setup.databases.items()
    }
    frame_inputs = [key for key in ("parser", "exact") if key in rows]
    labels = None
    if setup.input_status:
        labels = load_input_labels(setup.input_status, setup.input_prefixes)
    frame = build_frame(rows, frame_inputs or sorted(rows), export.kinds(), labels)
    frame.databases = database_digests(setup.databases)
    return frame


def command_sample(setup: Setup, tier_name: str) -> dict[str, Any]:
    """Draw a tier's sample and freeze it in the run root."""
    configs = load_configs(setup)
    frame = build_sampling_frame(setup, reference(setup))
    body = make_sample(configs.tiers.tiers[tier_name], frame)
    digest = freeze_sample(setup.root, body)
    return {
        "tier": tier_name,
        "sha256": digest,
        "frame": len(frame.members),
        "frame_by_input_label": frame.input_counts(),
        "excluded": frame.excluded,
        "graded": len(body["graded"]),
        "supplement": len(body["supplement"]),
        "files": len(body["files"]),
    }


def current_inputs(setup: Setup, sample: Sample, export: Export) -> dict[str, Any]:
    """Digests of everything a plan covers."""
    return {
        "sample_sha256": sample.sha256,
        "configs": config_digests(setup.config_directory, setup.tiers_path),
        "databases": database_digests(setup.databases),
        "reference_sha256": export.sha256,
    }


def counter_for(setup: Setup) -> TokenCounter:
    """The token counter, loaded offline."""
    return load_counter(setup.tokenizer)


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
    prices = configs.prices
    estimate = {
        "tokenizer": counter.name,
        "prices": {
            "as_of": prices.as_of,
            "source": prices.source,
            "status": prices.status,
            "used": prices_used(configs.arms, configs.grading, prices),
        },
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


def offline_ledger(accounts: list[str]) -> Ledger:
    """A ledger without limits, for offline runs."""
    return Ledger(dict.fromkeys(accounts, math.inf), math.inf)


def paid_ledger(setup: Setup, arm_ids: list[str], configs: Configs) -> Ledger:
    """The ledger of a paid command, after every guard has passed.

    Raises:
        RefusedToSpend: If the plan, the prices or the confirmation fail.
    """
    sample, export = load_sample(setup.root), reference(setup)
    plan = check_plan(
        setup.root, current_inputs(setup, sample, export), arm_ids, setup.through
    )
    require_confirmation(plan, configs.prices)
    ensure_mode(setup.root, "paid")
    ledger = Ledger(plan["caps"], plan["overall_cap"])
    journals = [
        (arm, CallJournal(arm_directory(setup.root, arm))) for arm in plan["arms"]
    ]
    journals += [
        (f"grading:{stage}", CallJournal(grading_directory(setup.root) / stage))
        for stage in ("first_pass", "reviewer")
    ]
    ledger.load(journals)
    return ledger


def ledger_for(setup: Setup, configs: Configs, arm_ids: list[str]) -> Ledger:
    """The ledger of a generation or grading command."""
    if setup.offline:
        ensure_mode(setup.root, "offline")
        return offline_ledger([*arm_ids, "grading:first_pass", "grading:reviewer"])
    return paid_ledger(setup, arm_ids, configs)


async def command_generate(setup: Setup) -> list[dict[str, Any]]:
    """Generate every selected arm; an arm stopped by its cap leaves the rest.

    The run lock is taken before the ledger sums the journals, so no other
    process can add a call that the ledger would not see.
    """
    configs = load_configs(setup)
    sample, counter = load_sample(setup.root), counter_for(setup)
    summaries = []
    with run_lock(setup.root):
        ledger = ledger_for(setup, configs, [arm.id for arm in configs.arms])
        for arm in configs.arms:
            build = functools.partial(build_generator, arm.model, counter)
            try:
                summary = await generate_arm(
                    arm,
                    sample,
                    setup.databases[arm.input],
                    setup.root,
                    ledger,
                    configs.prices,
                    build,
                    setup.through,
                )
            except SpendCapReached as stop:
                summary = {"arm": arm.id, "stopped_by": repr(stop)}
            summaries.append(summary)
    return summaries


def grading_settings(grading: GradingConfig) -> dict[str, Any]:
    """What the analysis and the audit need to know about the grading."""
    stages = {
        stage: {
            "provider": s.provider,
            "model": s.model,
            "price": s.price,
            "reasoning_effort": s.reasoning_effort,
        }
        for stage, s in (
            ("first_pass", grading.first_pass),
            ("reviewer", grading.reviewer),
        )
    }
    return {
        "stages": stages,
        "first_pass_votes": grading.first_pass_votes,
        "escalation_votes": grading.escalation_votes,
        "audit_fraction": grading.audit_fraction,
        "audit_seed": grading.audit_seed,
        "packet": dataclasses.asdict(grading.packet),
    }


def _stage_generator(
    setup: Setup, configs: Configs, stage: str, ledger: Ledger, counter: TokenCounter
) -> JournaledGenerator:
    """The journaled generator of one grading stage."""
    settings = getattr(configs.grading, stage)
    return JournaledGenerator(
        build_generator(settings, counter, grading=True),
        CallJournal(grading_directory(setup.root) / stage),
        ledger,
        f"grading:{stage}",
        Pricing(configs.prices.price(settings.price), settings),
        valid=is_verdict,
    )


async def command_grade(setup: Setup, gold: bool = True) -> dict[str, Any]:
    """Grade every arm's descriptions, with the gold items mixed in.

    Everything that reads or writes the run root happens under the run lock,
    the ledger's sum of the journals included.
    """
    configs = load_configs(setup)
    export, counter = reference(setup), counter_for(setup)
    records = gold_packets(load_seeds(), export, configs.grading) if gold else []
    with run_lock(setup.root):
        summaries = load_arm_summaries(setup.root)
        descriptions = {arm: load_descriptions(setup.root, arm) for arm in summaries}
        items, assignments = collect_items(
            descriptions, export, configs.grading, records
        )
        ledger = ledger_for(setup, configs, list(summaries))
        write_json(
            grading_directory(setup.root) / SETTINGS_FILE,
            grading_settings(configs.grading),
        )
        first = _stage_generator(setup, configs, "first_pass", ledger, counter)
        reviewer = _stage_generator(setup, configs, "reviewer", ledger, counter)
        try:
            outcomes = await grade_items(items, configs.grading, first, reviewer)
        finally:
            await first.close()
            await reviewer.close()
        return write_grading(setup.root, items, assignments, outcomes)


def command_analyze(setup: Setup) -> dict[str, Any]:
    """Compute the analysis from the run's files."""
    configs = load_configs(setup)
    return analyze(setup.root, load_sample(setup.root), configs.prices, configs.tiers)


def jsonable(value: Any) -> Any:
    """Turn tuple keys and dataclasses into JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {
            ("-g".join(map(str, k)) if isinstance(k, tuple) else k): jsonable(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value


def dump(value: Any) -> str:
    """Pretty JSON of any result."""
    return json.dumps(jsonable(value), indent=1, ensure_ascii=False)
