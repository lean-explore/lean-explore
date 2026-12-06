"""The benchmark's commands, as functions the command line calls."""

import dataclasses
import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.analyze import (
    SETTINGS_FILE,
    analyze,
    incomplete_arms,
    load_arm_summaries,
)
from benchmarks.informalizer_v4.calls import JournaledGenerator, Pricing
from benchmarks.informalizer_v4.common import read_json, write_json
from benchmarks.informalizer_v4.config import (
    Arm,
    GradingConfig,
    Prices,
    load_arms,
    load_assumptions,
    load_grading,
    load_prices,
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
    CONFIG_FILES,
    PLAN_FILE,
    SpendApproval,
    check_plan,
    config_digests,
    ensure_mode,
    require_confirmation,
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
    SAMPLE_FILE,
    Sample,
    freeze_sample,
    load_sample,
    make_sample,
)
from benchmarks.informalizer_v4.tiers import (
    TiersConfig,
    load_tiers,
)
from benchmarks.informalizer_v4.tokens import TokenCounter, load_counter
from benchmarks.informalizer_v4.verdicts import is_verdict

OFFLINE_PRICE = "fake"
STAGES = ("first_pass", "reviewer")


@dataclass(frozen=True)
class Setup:
    """Paths and options shared by the commands."""

    config_directory: Path
    tiers_path: Path
    databases: dict[str, Path]
    reference: Path | None = None
    run_root: Path | None = None
    arm_ids: tuple[str, ...] = ()
    """Arms named with ``--arms``; ``("all",)`` names every arm."""

    arm_default: str = "every"
    """Arms to run when none are named: ``every`` arm, the sample ``tier``'s
    default list, or the ``plan``'s arms (the tier's list without a plan)."""

    through: int | None = None
    tokenizer: str | None = None
    offline: bool = False
    """Send every request to the offline provider instead of the configured one."""

    route_column: str = "route"
    input_status: tuple[Path, ...] = ()
    """Ground-truth findings on the parser route's inputs, files or folders."""

    input_prefixes: tuple[str, ...] = DEFAULT_PREFIXES
    assumptions_path: Path | None = None
    """Token assumptions to use instead of the configuration's."""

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


ALL_ARMS = "all"


def selected_arm_ids(setup: Setup, tiers: TiersConfig) -> list[str] | None:
    """Arms a command works on, in launch order; None means every arm.

    ``--arms all`` names every arm and ``--arms a,b`` those arms. Without
    ``--arms`` the command's default applies: the plan's arms for
    ``generate`` and ``grade``, the sample tier's list from ``tiers.json``
    for ``dry-run`` and for a command without a plan, every arm otherwise.
    """
    named = list(setup.arm_ids)
    if named:
        return None if named == [ALL_ARMS] else named
    root = setup.run_root
    if setup.arm_default == "every" or root is None:
        return None
    if setup.arm_default == "plan" and (root / PLAN_FILE).exists():
        return list(read_json(root / PLAN_FILE)["arms"])
    if not (root / SAMPLE_FILE).exists():
        return None
    tier = tiers.tiers.get(read_json(root / SAMPLE_FILE)["tier"])
    return list(tier.arms) if tier and tier.arms else None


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
    tiers = load_tiers(setup.tiers_path)
    assumptions = load_assumptions(
        setup.assumptions_path or directory / "assumptions.json"
    )
    selected = selected_arm_ids(setup, tiers)
    arms = load_arms(directory / "arms.json", assumptions, selected)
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
        tiers,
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


def offline_ledger(accounts: list[str]) -> Ledger:
    """A ledger without limits, for offline runs."""
    return Ledger(dict.fromkeys(accounts, math.inf), math.inf)


def paid_ledger(
    setup: Setup, arm_ids: list[str], configs: Configs
) -> tuple[Ledger, SpendApproval]:
    """The ledger of a paid command and its approval, after every guard passes.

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
    return ledger, SpendApproval(plan["id"], dict(plan["caps"]))


def ledger_for(
    setup: Setup, configs: Configs, arm_ids: list[str]
) -> tuple[Ledger, SpendApproval | None]:
    """The ledger of a generation or grading command, and its approval to spend.

    An offline run gets a ledger without limits and no approval, so it can
    build only the offline provider.
    """
    if setup.offline:
        ensure_mode(setup.root, "offline")
        accounts = [*arm_ids, "grading:first_pass", "grading:reviewer"]
        return offline_ledger(accounts), None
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
        ledger, approval = ledger_for(setup, configs, [arm.id for arm in configs.arms])
        for arm in configs.arms:
            build = functools.partial(
                build_generator, arm.model, counter, arm.id, approval
            )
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
    setup: Setup,
    configs: Configs,
    stage: str,
    spending: tuple[Ledger, SpendApproval | None],
    counter: TokenCounter,
) -> JournaledGenerator:
    """The journaled generator of one grading stage."""
    settings = getattr(configs.grading, stage)
    ledger, approval = spending
    account = f"grading:{stage}"
    return JournaledGenerator(
        build_generator(settings, counter, account, approval, grading=True),
        CallJournal(grading_directory(setup.root) / stage),
        ledger,
        account,
        Pricing(configs.prices.price(settings.price), settings),
        valid=is_verdict,
    )


async def command_grade(setup: Setup, gold: bool = True) -> dict[str, Any]:
    """Grade the descriptions of every finished arm, with the gold items mixed in.

    An arm whose generation stopped is not graded; the result names it under
    ``skipped_incomplete_arms``. Everything that reads or writes the run root
    happens under the run lock, the ledger's sum of the journals included.
    """
    configs = load_configs(setup)
    export, counter = reference(setup), counter_for(setup)
    records = gold_packets(load_seeds(), export, configs.grading) if gold else []
    with run_lock(setup.root):
        summaries = load_arm_summaries(setup.root)
        stopped = incomplete_arms(summaries)
        descriptions = {
            arm: load_descriptions(setup.root, arm)
            for arm in summaries
            if arm not in stopped
        }
        items, assignments = collect_items(
            descriptions, export, configs.grading, records
        )
        spending = ledger_for(setup, configs, list(summaries))
        write_json(
            grading_directory(setup.root) / SETTINGS_FILE,
            grading_settings(configs.grading),
        )
        first = _stage_generator(setup, configs, "first_pass", spending, counter)
        reviewer = _stage_generator(setup, configs, "reviewer", spending, counter)
        try:
            outcomes = await grade_items(items, configs.grading, first, reviewer)
        finally:
            await first.close()
            await reviewer.close()
        result = write_grading(setup.root, items, assignments, outcomes)
    return {**result, "skipped_incomplete_arms": stopped}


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
