"""Command line of the informalizer benchmark; see README.md for the runbook."""

import argparse
import asyncio
import dataclasses
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4 import design_numbers, fixture, review_sheet
from benchmarks.informalizer_v4.audit import run_audit
from benchmarks.informalizer_v4.common import write_json
from benchmarks.informalizer_v4.config import CONFIG_DIRECTORY, load_assumptions
from benchmarks.informalizer_v4.estimate import estimate_tiers, project
from benchmarks.informalizer_v4.gold import load_seeds
from benchmarks.informalizer_v4.grade import gold_packets
from benchmarks.informalizer_v4.input_status import DEFAULT_PREFIXES
from benchmarks.informalizer_v4.measurements import (
    MEASURED_COLUMNS,
    MEASURED_FILE,
    apply_measurements,
    measure_run,
    measured_rows,
)
from benchmarks.informalizer_v4.plan import CAP_HEADROOM, RefusedToSpend
from benchmarks.informalizer_v4.planning import command_dry_run, render_estimate
from benchmarks.informalizer_v4.report import write_report
from benchmarks.informalizer_v4.runner import (
    Setup,
    build_sampling_frame,
    command_analyze,
    command_generate,
    command_grade,
    command_sample,
    counter_for,
    dump,
    jsonable,
    load_configs,
    reference,
)
from benchmarks.informalizer_v4.tables import (
    GENERATION_COLUMNS,
    GRADING_COLUMNS,
    grading_rows,
    table,
)
from benchmarks.informalizer_v4.tiers import (
    load_tiers,
)
from lean_explore.util.text_generation import ProviderConfigurationError


def _databases(values: Sequence[str]) -> dict[str, Path]:
    """Parse ``--db input=path`` arguments."""
    databases = {}
    for value in values:
        key, _, path = value.partition("=")
        if not path:
            raise argparse.ArgumentTypeError(f"--db takes input=path, not {value!r}")
        databases[key] = Path(path).expanduser()
    return databases


def setup_from(args: argparse.Namespace, arm_default: str = "every") -> Setup:
    """Shared settings from the parsed arguments; see ``Setup.arm_default``."""
    return Setup(
        config_directory=args.config_dir,
        tiers_path=args.tiers,
        databases=_databases(args.db),
        reference=args.reference,
        run_root=args.run_root,
        arm_ids=tuple(a for a in (args.arms or "").split(",") if a),
        arm_default=arm_default,
        through=args.through,
        tokenizer=args.tokenizer,
        offline=args.provider_override == "fake",
        route_column=args.route_column,
        input_status=tuple(path.expanduser() for path in args.input_status),
        input_prefixes=tuple(args.input_prefix or DEFAULT_PREFIXES),
    )


def _measured(setup: Setup, args: argparse.Namespace) -> tuple[Setup, str]:
    """Write a finished run's recorded tokens over the assumptions; use them."""
    before = load_assumptions(setup.config_directory / "assumptions.json")
    figures = measure_run(args.measured_from.expanduser(), counter_for(setup))
    path = (args.write_assumptions or args.out / MEASURED_FILE).expanduser()
    write_json(path, apply_measurements(before, figures))
    skipped = figures["skipped_incomplete_arms"]
    left_out = f" Incomplete arms left out: {', '.join(skipped)}." if skipped else ""
    note = "\n\n".join(
        [
            f"Assumptions measured from {args.measured_from}, written to {path}."
            f"{left_out}",
            table(measured_rows(before, figures), MEASURED_COLUMNS),
        ]
    )
    return dataclasses.replace(setup, assumptions_path=path), note


def _estimate(args: argparse.Namespace) -> str:
    """Estimate every tier on the given databases and project to the population."""
    setup, measured_note = setup_from(args), ""
    if args.measured_from:
        setup, measured_note = _measured(setup, args)
    configs = load_configs(dataclasses.replace(setup, offline=False))
    export, counter = reference(setup), counter_for(setup)
    gold = [] if args.no_gold else gold_packets(load_seeds(), export, configs.grading)
    resources = {
        "databases": setup.databases,
        "export": export,
        "grading": configs.grading,
        "prices": configs.prices,
        "gold_packets": [record["packet"] for record in gold],
    }
    frame = build_sampling_frame(setup, export)
    scratch = args.out / "scratch"
    measured = asyncio.run(
        estimate_tiers(configs.tiers, frame, configs.arms, resources, counter, scratch)
    )
    basis = max(
        measured.values(),
        key=lambda t: sum(r["generated"] for r in t["generation"].values()),
    )
    population = load_tiers(args.project_tiers)
    projection = project(population, configs.arms, basis, configs.prices)
    result = {"measured": measured, "projection": projection}
    write_json(args.out / "estimate-tiers.json", jsonable(result))
    prices = configs.prices
    heading = (
        f"Token counts: {counter.name}. Prices as of {prices.as_of} ({prices.status}). "
        f"Grading {'leaves out' if args.no_gold else 'includes'} the gold items."
    )
    if measured_note:
        heading = f"{heading}\n\n{measured_note}"
    return _render_tiers(heading, measured, projection)


def _render_tiers(
    heading: str, measured: dict[str, Any], projection: dict[str, Any]
) -> str:
    """Generation and grading tables of every measured and projected tier."""
    parts = [heading]
    for title, tiers in (
        ("Measured on the given databases", measured),
        ("Projected to the population", projection),
    ):
        for name, tier in tiers.items():
            parts += [
                f"## {title}: {name}",
                "Generation:",
                table(list(tier["generation"].values()), GENERATION_COLUMNS),
                "Grading, all arms:",
                table(grading_rows(tier["grading"]), GRADING_COLUMNS),
            ]
    return "\n\n".join(parts)


def _fixture(args: argparse.Namespace) -> str:
    if args.mathlib is None:
        raise SystemExit("fixture needs --mathlib, a Mathlib checkout")
    modules = args.modules.split(",") if args.modules else fixture.DEFAULT_MODULES
    paths = fixture.build_fixture(
        args.mathlib.expanduser(), args.out.expanduser(), modules
    )
    return dump({role: str(path) for role, path in paths.items()})


def _review_export(args: argparse.Namespace) -> str:
    setup = setup_from(args)
    configs = load_configs(setup)
    folder = review_sheet.export_sheet(
        setup.root,
        reference(setup),
        configs.grading.packet,
        args.faithful_sample,
        args.seed,
    )
    return (
        f"Sheet written to {folder}; the key is {setup.root / review_sheet.KEY_FILE}."
    )


class AuditFailed(RuntimeError):
    """A recomputed result differs from the stored one."""


def _audit(args: argparse.Namespace) -> str:
    setup = setup_from(args)
    configs = load_configs(setup)
    export = reference(setup) if setup.reference else None
    result = run_audit(
        setup.root,
        configs.prices,
        configs.tiers,
        setup.databases or None,
        export,
    )
    if not result["ok"]:
        raise AuditFailed(dump(result))
    return dump(result)


COMMANDS: dict[str, Callable[[argparse.Namespace], Any]] = {
    "fixture": _fixture,
    "sample": lambda a: dump(command_sample(setup_from(a), a.tier)),
    "dry-run": lambda a: render_estimate(
        asyncio.run(
            command_dry_run(setup_from(a, "tier"), not a.no_gold, a.cap_headroom)
        )
    ),
    "estimate": _estimate,
    "generate": lambda a: dump(asyncio.run(command_generate(setup_from(a, "plan")))),
    "grade": lambda a: dump(
        asyncio.run(command_grade(setup_from(a, "plan"), not a.no_gold))
    ),
    "review-export": _review_export,
    "review-fold": lambda a: dump(review_sheet.fold_back(setup_from(a).root, a.marks)),
    "analyze": lambda a: dump(
        {k: v for k, v in command_analyze(setup_from(a)).items() if k != "arms"}
    ),
    "report": lambda a: f"Report written to {write_report(setup_from(a).root)}.",
    "audit": _audit,
    "stats": lambda a: design_numbers.render(load_tiers(a.tiers)),
    "seeds": lambda a: dump({"seeds": len(load_seeds())}),
}


def parser() -> argparse.ArgumentParser:
    """The argument parser."""
    main = argparse.ArgumentParser(
        prog="python -m benchmarks.informalizer_v4", description=__doc__
    )
    main.add_argument("command", choices=sorted(COMMANDS))
    _run_arguments(main)
    _other_arguments(main)
    return main


def _run_arguments(main: argparse.ArgumentParser) -> None:
    """Arguments that say which run, inputs and configuration to use."""
    main.add_argument("--config-dir", type=Path, default=CONFIG_DIRECTORY)
    main.add_argument("--tiers", type=Path, default=CONFIG_DIRECTORY / "tiers.json")
    main.add_argument(
        "--project-tiers",
        type=Path,
        default=CONFIG_DIRECTORY / "tiers.json",
        help="population tiers for the estimate's projection",
    )
    main.add_argument(
        "--db", action="append", default=[], help="input=path; parser, exact, main"
    )
    main.add_argument("--reference", type=Path, help="exact export, JSON Lines")
    main.add_argument("--run-root", type=Path)
    main.add_argument(
        "--arms",
        help="comma-separated arm identifiers, or all; by default dry-run takes "
        "the sample tier's arms from tiers.json, generate and grade the plan's "
        "arms, and the other commands every arm",
    )
    main.add_argument(
        "--through", type=int, help="graded prefix of the sample to cover"
    )
    main.add_argument("--tier", default="pilot")
    main.add_argument(
        "--input-status",
        type=Path,
        action="append",
        default=[],
        help="ground-truth findings on the parser route's inputs, a JSON Lines "
        "file or a folder of them; repeatable",
    )
    main.add_argument(
        "--input-prefix",
        action="append",
        help="module prefix the input comparison covered; default Mathlib",
    )
    main.add_argument("--route-column", default="route")


def _other_arguments(main: argparse.ArgumentParser) -> None:
    """Arguments of single commands."""
    main.add_argument("--tokenizer", default="Qwen/Qwen3-Embedding-0.6B")
    main.add_argument(
        "--provider-override",
        choices=["fake"],
        help="answer every request offline; for fixture runs and tests",
    )
    main.add_argument("--no-gold", action="store_true", help="leave the gold items out")
    main.add_argument(
        "--cap-headroom",
        type=float,
        default=CAP_HEADROOM,
        help="dry run: each cap is this factor times its estimate, plus "
        "room for the concurrent calls' reservations",
    )
    main.add_argument("--out", type=Path, default=Path("informalizer-estimate"))
    main.add_argument(
        "--measured-from",
        type=Path,
        help="estimate: a finished run root whose journals replace the token "
        "assumptions",
    )
    main.add_argument(
        "--write-assumptions",
        type=Path,
        help="estimate: where to write the measured assumptions; default "
        f"OUT/{MEASURED_FILE}",
    )
    main.add_argument("--mathlib", type=Path, help="Mathlib checkout for the fixture")
    main.add_argument("--modules", help="comma-separated modules for the fixture")
    main.add_argument("--marks", type=Path, help="filled-in marks.csv")
    main.add_argument("--faithful-sample", type=int, default=100)
    main.add_argument("--seed", type=int, default=11)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit status."""
    args = parser().parse_args(argv)
    try:
        print(COMMANDS[args.command](args))
    except (RefusedToSpend, ProviderConfigurationError) as stop:
        print(f"Stopped: {stop}", file=sys.stderr)
        return 2
    except AuditFailed as failure:
        print(failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
