"""Per-arm results with exact intervals, paired comparisons, strata and costs.

Everything here is computed from the files a run leaves: the frozen sample,
each arm's generation summary and journal, the grading assignments and
outcomes, and the grading journals. Nothing sends a request, so the audit
recomputes the same figures offline.

A declaration's verdict is the grader's final verdict, or ``undescribed``
when the arm returned no description. An undescribed declaration always
counts as an error. An unresolved item is bounded both ways: certification
counts it as wrong and futility as faithful (see ``error_counts``).
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.breakdowns import (
    class_breakdown,
    error_counts,
    file_breakdown,
    input_breakdown,
    strata_breakdown,
    weighted_estimate,
    weighted_status,
)
from benchmarks.informalizer_v4.common import read_json, read_jsonl, write_json
from benchmarks.informalizer_v4.compare import (
    FACTORS,
    comparisons,
    interaction_tests,
    interactions_by_input,
    route_pairs_by_input,
)
from benchmarks.informalizer_v4.config import (
    Prices,
)
from benchmarks.informalizer_v4.costs import (
    Usage,
    frontier,
    journal_usage,
    per_thousand,
)
from benchmarks.informalizer_v4.generate import SUMMARY_FILE, arm_directory
from benchmarks.informalizer_v4.gold import gold_report
from benchmarks.informalizer_v4.grade import (
    ASSIGNMENTS_FILE,
    OUTCOMES_FILE,
    grading_directory,
)
from benchmarks.informalizer_v4.journal import CallJournal
from benchmarks.informalizer_v4.misses import (
    adjusted_upper,
    audit_summary,
    unflagged_counts,
)
from benchmarks.informalizer_v4.sample import Sample
from benchmarks.informalizer_v4.stats import clopper_pearson, lower_bound, upper_bound
from benchmarks.informalizer_v4.tiers import (
    TiersConfig,
)

ANALYSIS_FILE = "analysis.json"
ESTIMATE_FILE = "estimate.json"
"""The dry run's estimate, in the run root."""

SETTINGS_FILE = "settings.json"
"""Grading settings of the run, in the grading directory."""


@dataclass(frozen=True)
class Context:
    """What every per-arm computation needs."""

    run_root: Path
    sample: Sample
    tiers: TiersConfig
    prices: Prices
    audit: dict[str, Any]
    estimate: dict[str, Any]
    """The dry run's generation estimate by arm, when the run has one."""


def load_arm_summaries(run_root: Path) -> dict[str, dict[str, Any]]:
    """Generation summaries of every arm in the run, by arm identifier."""
    summaries = {}
    for path in sorted((run_root / "generation").glob(f"*/{SUMMARY_FILE}")):
        summary = read_json(path)
        summaries[summary["arm"]] = summary
    return summaries


def load_grading(
    run_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Grading assignments and outcomes, by item."""
    directory = grading_directory(run_root)
    if not (directory / ASSIGNMENTS_FILE).exists():
        return [], {}
    assignments = list(read_jsonl(directory / ASSIGNMENTS_FILE))
    outcomes = {row["item"]: row for row in read_jsonl(directory / OUTCOMES_FILE)}
    return assignments, outcomes


def verdict_table(
    assignments: Sequence[Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    """Final verdict of every (arm, declaration), gold items left out."""
    table: dict[str, dict[str, str]] = defaultdict(dict)
    for row in assignments:
        if row.get("gold"):
            continue
        if row["item"] is None:
            verdict = str(row["status"]).replace(" ", "_")
        else:
            verdict = str(outcomes.get(row["item"], {}).get("final", "unresolved"))
        table[row["arm"]][row["name"]] = verdict
    return dict(table)


def rate_summary(verdicts: Sequence[str], confidence: float) -> dict[str, Any]:
    """Counts, rates and exact intervals of one arm's verdicts."""
    counts = Counter(verdicts)
    judged = len(verdicts) - counts["no_reference"]
    errors = error_counts(verdicts)
    if not judged:
        return {"n": 0, "counts": dict(counts), **errors}
    wrong = counts["wrong"]
    not_faithful = wrong + counts["incomplete"]
    return {
        "n": judged,
        "counts": dict(sorted(counts.items())),
        **errors,
        "wrong_rate": wrong / judged,
        "wrong_interval": list(clopper_pearson(wrong, judged)),
        "wrong_upper": upper_bound(wrong, judged, confidence),
        "error_upper_if_unresolved_faithful": upper_bound(
            errors["errors_low"], judged, confidence
        ),
        "error_upper": upper_bound(errors["errors_high"], judged, confidence),
        "not_faithful_rate": not_faithful / judged,
        "not_faithful_interval": list(clopper_pearson(not_faithful, judged)),
    }


def stopping_status(
    errors_low: int, errors_high: int, n: int, sample: Sample, tiers: TiersConfig
) -> str:
    """Where an arm stands under the tier's stopping rule.

    ``errors_low`` counts unresolved items as faithful and ``errors_high`` as
    wrong; undescribed declarations are errors in both. Futility applies to
    every tier: once ``futility_minimum`` declarations are graded, an exact
    lower bound on ``errors_low`` above the target rules the arm out. A tier
    with looks certifies at the first look whose acceptance number
    ``errors_high`` does not exceed; a tier without looks is within target
    when the exact upper bound on ``errors_high`` is.
    """
    target, confidence = tiers.target_wrong_rate, tiers.confidence
    if n >= tiers.futility_minimum and lower_bound(errors_low, n, confidence) > target:
        return "futile: the target is ruled out"
    if not sample.looks:
        if n and upper_bound(errors_high, n, confidence) <= target:
            return "within target"
        return "not ruled out" if n else "no data"
    final = sample.looks[-1][1]
    if errors_low > final:
        return "cannot certify"
    for size, accept in sample.looks:
        if n >= size and errors_high <= accept:
            return f"certified at {size}"
    if errors_high > final:
        return "undecided: the unresolved items decide it"
    return "continue"


def arm_cost(
    run_root: Path, summary: Mapping[str, Any], prices: Prices, population: int
) -> dict[str, Any]:
    """Recorded spending of one arm, per 1,000 descriptions and for the population."""
    price = prices.price(summary["price"])
    usage = journal_usage(CallJournal(arm_directory(run_root, summary["arm"])), price)
    generated = int(summary.get("described_targets") or 0)
    cost = per_thousand(usage.cost_usd, generated)
    return {
        **usage.as_dict(),
        "generated": generated,
        "cost_per_1000_generated": cost,
        "projected_population_usd": None if cost is None else cost * population / 1000,
        "visible_tokens_per_declaration": usage.visible_tokens / generated
        if generated
        else None,
        "reasoning_tokens_per_declaration": usage.reasoning_tokens / generated
        if generated
        else None,
        "prompt_tokens_per_call": usage.prompt_tokens / usage.calls
        if usage.calls
        else None,
    }


def grading_cost(run_root: Path, prices: Prices) -> dict[str, Any]:
    """Recorded spending of each grading stage and in total."""
    path = grading_directory(run_root) / SETTINGS_FILE
    if not path.exists():
        return {}
    result: dict[str, Any] = {}
    total = Usage()
    for stage, info in read_json(path)["stages"].items():
        journal = CallJournal(grading_directory(run_root) / stage)
        usage = journal_usage(journal, prices.price(info["price"]))
        result[stage] = {**usage.as_dict(), "model": info.get("model")}
        total.add(usage)
    result["total"] = total.as_dict()
    return result


def _arm_status(
    rates: Mapping[str, Any],
    by_input: Mapping[str, Mapping[str, Any]],
    weighted: Mapping[str, Any] | None,
    context: Context,
) -> str:
    """Stopping status, judged on the weighted rate when the tier fixed labels."""
    if weighted is None:
        return stopping_status(
            rates["errors_low"],
            rates["errors_high"],
            rates["n"],
            context.sample,
            context.tiers,
        )
    return weighted_status(by_input, weighted, context.tiers)


def arm_result(
    context: Context,
    summary: Mapping[str, Any],
    verdicts: Mapping[str, str],
    unflagged: tuple[int, int],
) -> dict[str, Any]:
    """Everything reported about one arm."""
    sample, confidence = context.sample, context.tiers.confidence
    main_names = set(sample.graded)
    main = {name: v for name, v in verdicts.items() if name in main_names}
    rates = rate_summary(list(main.values()), confidence)
    by_input = input_breakdown(main, sample, confidence)
    weighted = weighted_estimate(by_input, sample, confidence)
    cost = arm_cost(
        context.run_root, summary, context.prices, context.tiers.population_declarations
    )
    estimated = context.estimate.get(summary["arm"], {}).get("prompt_tokens")
    wrong = rates.get("counts", {}).get("wrong", 0)
    return {
        "recorded_to_estimated_prompt_tokens": cost["prompt_tokens"] / estimated
        if estimated
        else None,
        "factors": {factor: summary[factor] for factor in FACTORS},
        "provider": summary["provider"],
        "model": summary["model"],
        "main": rates,
        "weighted": weighted,
        "status": _arm_status(rates, by_input, weighted, context),
        "adjusted_wrong_upper": adjusted_upper(
            wrong, rates["n"], unflagged, context.audit, confidence
        ),
        "inputs": by_input,
        "strata": strata_breakdown(main, sample.strata),
        "classes": class_breakdown(verdicts, sample, confidence),
        "files": file_breakdown(
            main, sample.modules, confidence, bootstrap=sample.design == "files"
        ),
        "cost": cost,
        "generation": {
            k: summary[k] for k in ("targets", "calls", "failed_calls", "stopped_by")
        },
    }


def measured_assumptions(arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Token figures measured per (model, effort), to replace assumptions.json."""
    measured: dict[str, dict[str, Any]] = defaultdict(dict)
    for result in arms.values():
        factors, cost = result["factors"], result["cost"]
        if cost["generated"]:
            measured[factors["model_key"]][factors["effort"]] = {
                "visible_tokens_per_declaration": cost[
                    "visible_tokens_per_declaration"
                ],
                "reasoning_tokens_per_declaration": cost[
                    "reasoning_tokens_per_declaration"
                ],
                "prompt_tokens_per_call": cost["prompt_tokens_per_call"],
            }
    return dict(measured)


def _frontier_points(arms: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Each arm's wrong rate, weighted when the tier fixed labels, and cost."""
    points = []
    for arm, result in arms.items():
        weighted = result.get("weighted") or {}
        rate = weighted.get("rate")
        if rate is None:
            rate = result["main"].get("wrong_rate", 1.0)
        cost = result["cost"]["cost_per_1000_generated"]
        points.append({"arm": arm, "wrong_rate": rate, "cost_per_1000": cost})
    return points


def _paired(
    table: Mapping[str, Mapping[str, str]],
    summaries: Mapping[str, Mapping[str, Any]],
    sample: Sample,
) -> dict[str, Any]:
    """Paired arm comparisons and the reasoning-by-input interaction."""
    modules = sample.modules if sample.design == "files" else None
    return {
        "pairs": comparisons(table, summaries, sample),
        "interactions": interaction_tests(table, summaries, modules),
        "interactions_by_input": interactions_by_input(table, summaries, sample),
        "route_pairs_by_input": route_pairs_by_input(table, summaries, sample),
    }


INCOMPLETE_FIELDS = ("stopped_by", "targets", "described_targets", "graded")


def incomplete_arms(
    summaries: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Arms whose generation stopped before it finished, and how far each got.

    A cap, a refused request or a provider mismatch stops an arm part way
    through its targets. Its descriptions cover the files or groups sent
    first, which are not a random sample, so such an arm is left out of
    grading and of every rate and comparison until a resumed run finishes it.
    """
    return {
        arm: {field: summary.get(field) for field in INCOMPLETE_FIELDS}
        for arm, summary in sorted(summaries.items())
        if summary.get("stopped_by")
    }


def _heading(sample: Sample, tiers: TiersConfig, prices: Prices) -> dict[str, Any]:
    """The sample, target and prices the analysis is computed for."""
    return {
        "sample": {
            "tier": sample.tier,
            "design": sample.design,
            "sha256": sample.sha256,
        },
        "target_wrong_rate": tiers.target_wrong_rate,
        "confidence": tiers.confidence,
        "prices": {
            "as_of": prices.as_of,
            "status": prices.status,
            "sha256": prices.sha256,
        },
    }


def analyze(
    run_root: Path,
    sample: Sample,
    prices: Prices,
    tiers: TiersConfig,
    write: bool = True,
) -> dict[str, Any]:
    """Compute the run's analysis, and write it unless ``write`` is false.

    Arms whose generation stopped are listed under ``incomplete_arms`` and
    left out of everything else (see ``incomplete_arms``).
    """
    every = load_arm_summaries(run_root)
    stopped = incomplete_arms(every)
    summaries = {arm: s for arm, s in every.items() if arm not in stopped}
    assignments, outcomes = load_grading(run_root)
    table = verdict_table(assignments, outcomes)
    table = {arm: verdicts for arm, verdicts in table.items() if arm in summaries}
    gold_items = {row["item"] for row in assignments if row.get("gold")}
    audit = audit_summary(outcomes, gold_items, tiers.confidence)
    estimate_path = run_root / ESTIMATE_FILE
    estimate = read_json(estimate_path)["generation"] if estimate_path.exists() else {}
    context = Context(run_root, sample, tiers, prices, audit, estimate)
    unflagged = unflagged_counts(assignments, outcomes, set(sample.graded))
    arms = {
        arm: arm_result(
            context, summary, table.get(arm, {}), unflagged.get(arm, (0, 0))
        )
        for arm, summary in sorted(summaries.items())
    }
    analysis = {
        **_heading(sample, tiers, prices),
        "arms": arms,
        "incomplete_arms": stopped,
        "frontier": frontier(_frontier_points(arms)),
        **_paired(table, summaries, sample),
        "grading_cost": grading_cost(run_root, prices),
        "audit": audit,
        "gold": gold_report(assignments, outcomes),
        "measured_assumptions": measured_assumptions(arms),
    }
    if write:
        write_json(run_root / ANALYSIS_FILE, analysis)
    return analysis
