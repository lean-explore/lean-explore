"""The plan a dry run writes, and the checks that guard every paid call.

A paid command runs only when all of these hold:

1. ``prices.json`` is marked ``"status": "confirmed"`` by the owner.
2. ``plan.json`` in the run root was written by a dry run over exactly the
   current sample, configuration files, prices, input databases and grading
   reference; any change to them needs a new dry run and a new plan id.
3. The environment variable ``INFORMALIZER_BENCH_CONFIRM`` equals the plan
   id that the dry run printed.

The plan also fixes the spending caps: each arm and grading stage may spend
its estimate times a headroom factor (``CAP_HEADROOM`` unless the dry run is
given another), plus room for the worst-case reservations of its concurrent
calls. The caps are part of the plan id, so raising one needs a new dry run
and a new confirmation. Offline runs (the ``fake`` provider) need none of
this and never share a run root with a paid run.
"""

import dataclasses
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.common import (
    read_json,
    sha256_file,
    sha256_json,
    write_json,
)
from benchmarks.informalizer_v4.config import Arm, GradingConfig, Prices

PLAN_FILE = "plan.json"
MODE_FILE = "run_mode.json"
CONFIRM_VARIABLE = "INFORMALIZER_BENCH_CONFIRM"
CAP_HEADROOM = 1.5
CONFIG_FILES = (
    "arms.json",
    "grading.json",
    "assumptions.json",
    "prices.json",
    "tiers.json",
)
CHECKED = ("sample_sha256", "configs", "databases", "reference_sha256")


class RefusedToSpend(RuntimeError):
    """A paid command was started without a valid plan and confirmation."""


def config_digests(config_directory: Path, tiers_path: Path) -> dict[str, str]:
    """SHA-256 of every configuration file a run depends on."""
    digests = {
        name: sha256_file(config_directory / name)
        for name in CONFIG_FILES
        if name != "tiers.json"
    }
    digests["tiers.json"] = sha256_file(tiers_path)
    return digests


def cap(
    estimate_usd: float,
    reservation_usd: float,
    concurrency: int,
    headroom: float = CAP_HEADROOM,
) -> float:
    """Spending cap of one account, rounded up to the cent."""
    return (
        math.ceil(100 * (headroom * estimate_usd + concurrency * reservation_usd)) / 100
    )


def build_plan(
    inputs: Mapping[str, Any],
    arms: Sequence[Arm],
    grading: GradingConfig,
    caps: Mapping[str, float],
    through: int | None,
) -> dict[str, Any]:
    """Assemble the plan and its identifier.

    Args:
        inputs: ``sample_sha256``, ``configs``, ``databases`` and
            ``reference_sha256`` of the current run.
        arms: The arms the plan covers.
        grading: Grading settings.
        caps: Cap of every account, by account name.
        through: Graded prefix the plan covers; None for the whole sample.

    Returns:
        The plan, with ``id`` set to a digest of everything else.
    """
    body = {
        **{key: inputs[key] for key in CHECKED},
        "through": through,
        "arms": {arm.id: dataclasses.asdict(arm.model) for arm in arms},
        "grading": {
            "first_pass": dataclasses.asdict(grading.first_pass),
            "reviewer": dataclasses.asdict(grading.reviewer),
        },
        "caps": dict(sorted(caps.items())),
        "overall_cap": math.ceil(100 * sum(caps.values())) / 100,
    }
    return {**body, "id": sha256_json(body)[:16]}


def write_plan(run_root: Path, plan: Mapping[str, Any]) -> None:
    """Write the plan into the run root."""
    write_json(run_root / PLAN_FILE, plan)


def check_plan(
    run_root: Path,
    inputs: Mapping[str, Any],
    arm_ids: Sequence[str],
    through: int | None,
) -> dict[str, Any]:
    """Return the run's plan if the current inputs are the ones it covers.

    Raises:
        RefusedToSpend: If there is no plan, an input changed since the dry
            run, an arm is not in the plan, or more is asked for than the
            plan covers.
    """
    path = run_root / PLAN_FILE
    if not path.exists():
        raise RefusedToSpend(f"{path} is missing: run the dry run first")
    plan = read_json(path)
    for key in CHECKED:
        if plan[key] != inputs[key]:
            raise RefusedToSpend(f"{key} changed since the dry run: run it again")
    unknown = sorted(set(arm_ids) - set(plan["arms"]))
    if unknown:
        raise RefusedToSpend(f"arms not in the plan: {unknown}")
    covered = plan["through"]
    if covered is not None and (through is None or through > covered):
        raise RefusedToSpend(
            f"the plan covers the first {covered} graded declarations only"
        )
    return dict(plan)


def require_confirmation(plan: Mapping[str, Any], prices: Prices) -> None:
    """Refuse to spend unless prices are confirmed and the plan id is set.

    Raises:
        RefusedToSpend: If either condition fails.
    """
    if not prices.confirmed:
        raise RefusedToSpend(
            "prices.json is not confirmed: check every price against the provider, "
            'set "status": "confirmed", and run the dry run again'
        )
    if os.environ.get(CONFIRM_VARIABLE) != plan["id"]:
        raise RefusedToSpend(
            f"set {CONFIRM_VARIABLE}={plan['id']} to approve the plan the dry run "
            "printed; nothing was sent"
        )


def ensure_mode(run_root: Path, mode: str) -> None:
    """Keep offline and paid runs in separate run roots.

    Journaled answers are replayed on resume, so a paid run in a run root
    that holds offline answers would reuse them.

    Raises:
        RefusedToSpend: If the run root was used in the other mode.
    """
    path = run_root / MODE_FILE
    if path.exists():
        recorded = read_json(path)["mode"]
        if recorded != mode:
            raise RefusedToSpend(
                f"{run_root} holds a {recorded} run; use another run root"
            )
        return
    write_json(path, {"mode": mode})
