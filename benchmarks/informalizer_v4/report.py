"""A one-page Markdown report written from ``analysis.json``."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.analyze import ANALYSIS_FILE
from benchmarks.informalizer_v4.common import atomic_write_text, read_json
from benchmarks.informalizer_v4.review_sheet import FOLD_FILE
from benchmarks.informalizer_v4.tables import table

REPORT_FILE = "report.md"

ARM_COLUMNS = (
    ("arm", "arm", ""),
    ("n", "graded", ",d"),
    ("wrong", "wrong", "d"),
    ("incomplete", "incomplete", "d"),
    ("other", "unresolved or undescribed", "d"),
    ("wrong_pct", "wrong %", ".3f"),
    ("upper_pct", "95% upper %", ".3f"),
    ("file_upper_pct", "file-bootstrap upper %", ".3f"),
    ("weighted_pct", "weighted wrong %", ".3f"),
    ("weighted_upper_pct", "weighted upper %", ".3f"),
    ("error_upper_pct", "error upper %", ".3f"),
    ("adjusted_pct", "upper with misses %", ".3f"),
    ("status", "status", ""),
    ("per_1000", "$ per 1,000", ",.3f"),
    ("reasoning_pct", "reasoning % of $", ".0f"),
    ("projected", "$ for Mathlib", ",.0f"),
)

INPUT_LABELS = ("wrong", "additions", "exact")
INPUT_COLUMNS = (
    ("arm", "arm", ""),
    *(
        column
        for label in INPUT_LABELS
        for column in (
            (f"{label}_n", f"{label} input: graded", ",d"),
            (f"{label}_wrong", "wrong", "d"),
            (f"{label}_pct", "wrong %", ".3f"),
            (f"{label}_upper", "95% upper %", ".3f"),
        )
    ),
)

PERCENT = 100.0


def _pct(value: float | None) -> float | None:
    """A rate as a percentage, keeping None."""
    return None if value is None else PERCENT * value


def arm_row(arm: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """One row of the arm table."""
    main, cost = result["main"], result["cost"]
    counts = main.get("counts", {})
    weighted = result.get("weighted") or {}
    return {
        "arm": arm,
        "n": main["n"],
        "wrong": counts.get("wrong", 0),
        "incomplete": counts.get("incomplete", 0),
        "other": counts.get("unresolved", 0) + counts.get("undescribed", 0),
        "wrong_pct": _pct(main.get("wrong_rate")),
        "upper_pct": _pct(main.get("wrong_upper")),
        "file_upper_pct": _pct(result["files"].get("wrong_upper_file_bootstrap")),
        "weighted_pct": _pct(weighted.get("rate")),
        "weighted_upper_pct": _pct(weighted.get("wrong_upper")),
        "error_upper_pct": _pct(
            weighted.get("error_upper") if weighted else main.get("error_upper")
        ),
        "adjusted_pct": _pct(result.get("adjusted_wrong_upper")),
        "status": result["status"],
        "per_1000": cost["cost_per_1000_generated"],
        "reasoning_pct": PERCENT * cost["reasoning_share"],
        "projected": cost["projected_population_usd"],
    }


def input_row(arm: str, result: Mapping[str, Any]) -> dict[str, Any] | None:
    """One row of the input-label table, or None without labels."""
    inputs = result.get("inputs") or {}
    if not inputs:
        return None
    row: dict[str, Any] = {"arm": arm}
    for status in INPUT_LABELS:
        found = inputs.get(status, {})
        row[f"{status}_n"] = found.get("n")
        row[f"{status}_wrong"] = found.get("wrong")
        row[f"{status}_pct"] = _pct(found.get("wrong_rate"))
        row[f"{status}_upper"] = _pct(found.get("wrong_upper"))
    return row


def _interaction_line(test: Mapping[str, Any]) -> str:
    """One interaction test in words."""
    wrong = test["wrong"]
    return (
        f"- {test['model']} at {test['effort']}, groups of {test['group_size']}, "
        f"{test['declarations']} declarations: wrong with parser inputs "
        f"{wrong['parser_off']} off, {wrong['parser_on']} on; with exact inputs "
        f"{wrong['exact_off']} off, {wrong['exact_on']} on. Reasoning helped "
        f"more on parser inputs for {test['reasoning_helps_more_on_parser']} "
        f"declarations and more on exact inputs for "
        f"{test['reasoning_helps_more_on_exact']} (exact two-sided p = "
        f"{test['p_value']:.3g})."
    )


def _interactions(analysis: Mapping[str, Any]) -> list[str]:
    """Lines on the reasoning-by-input interaction, overall and by label."""
    lines = [_interaction_line(test) for test in analysis["interactions"]]
    if not lines:
        return ["- No model has all four arms in this run."]
    for status, tests in analysis.get("interactions_by_input", {}).items():
        if tests:
            lines += ["", f"Declarations whose parser-route input is {status}:", ""]
            lines += [_interaction_line(test) for test in tests]
    return lines


def _inputs(analysis: Mapping[str, Any]) -> list[str]:
    """The wrong rate by parser-route input label, per arm."""
    rows = [input_row(arm, result) for arm, result in analysis["arms"].items()]
    found = [row for row in rows if row]
    if not found:
        return ["No input labels were given for this sample."]
    return [
        table(found, INPUT_COLUMNS),
        "",
        "A wrong input is a parser-route statement context whose assumptions "
        "differ from Lean's; an additions input lacks binders Lean adds; an exact "
        "input matches. Each label's rate is over that label's graded "
        "declarations, with exact 95% bounds.",
        *_route_pairs(analysis),
    ]


def _route_pairs(analysis: Mapping[str, Any]) -> list[str]:
    """Each parser-route arm against its exact-route twin, within each label."""
    lines = []
    for status, pairs in analysis.get("route_pairs_by_input", {}).items():
        if pairs:
            lines += ["", f"Route twins on {status} inputs (exact McNemar):", ""]
        for pair in pairs:
            lines.append(
                f"- `{pair['first']}` against `{pair['second']}`: "
                f"{pair['pairs']} declarations, wrong only in the first "
                f"{pair['only_first']}, only in the second {pair['only_second']}, "
                f"in both {pair['both']} (p = {pair['p_value']:.3g})."
            )
    return lines


def _graders(analysis: Mapping[str, Any], fold: Mapping[str, Any] | None) -> list[str]:
    """Lines on grader quality: gold recall, audit misses, human agreement."""
    lines = []
    gold = analysis["gold"].get("wrong:all")
    if gold and gold["items"]:
        lines.append(
            f"- Gold items: {gold['final_not_faithful']} of {gold['items']} seeded "
            f"errors ended wrong or incomplete; the first pass flagged "
            f"{gold['first_pass_flagged']}."
        )
    twins = analysis["gold"].get("faithful")
    if twins and twins["items"]:
        lines.append(
            f"- Faithful twins judged not faithful: {twins['final_not_faithful']} "
            f"of {twins['items']}."
        )
    audit = analysis["audit"]
    lines.append(
        f"- Random audit of unflagged descriptions: {audit['wrong_found']} wrong and "
        f"{audit['not_faithful_found']} not faithful among {audit['audited']} audited."
    )
    if fold:
        precision, missed = fold["wrong_precision"], fold["faithful_miss_rate"]
        lines.append(
            f"- Human review: {precision['count']} of {precision['of']} wrong "
            f"verdicts confirmed; {missed['count']} wrong among {missed['of']} "
            "sampled faithful verdicts."
        )
    return lines


def _incomplete(analysis: Mapping[str, Any]) -> list[str]:
    """Lines naming the arms left out because their generation stopped."""
    stopped = analysis.get("incomplete_arms") or {}
    if not stopped:
        return []
    lines = [
        "## Incomplete arms",
        "",
        "Generation of these arms stopped before it finished, so they are not "
        "graded and are left out of every table and test in this report. Resume "
        "them with a new dry run and confirmation, then grade and analyze again.",
        "",
    ]
    for arm, info in stopped.items():
        lines.append(
            f"- `{arm}`: {info.get('described_targets')} of {info.get('targets')} "
            f"targets described; stopped by {info.get('stopped_by')}"
        )
    return [*lines, ""]


def _costs(analysis: Mapping[str, Any]) -> list[str]:
    """Lines on grading cost."""
    total = analysis["grading_cost"].get("total")
    if not total:
        return []
    return [
        f"Grading cost ${total['cost_usd']:,.2f} in {total['calls']:,} calls, "
        f"{100 * total['reasoning_share']:.0f}% of it reasoning."
    ]


def _heading(analysis: Mapping[str, Any]) -> list[str]:
    """Title and the line naming the sample, target and prices."""
    sample, prices = analysis["sample"], analysis["prices"]
    target = PERCENT * analysis["target_wrong_rate"]
    confidence = PERCENT * analysis["confidence"]
    return [
        f"# Informalizer benchmark: {sample['tier']} tier",
        "",
        f"Sample `{sample['sha256'][:16]}` ({sample['design']} design). Target: at "
        f"most {target:.3f}% wrong at {confidence:.0f}% confidence. Prices as of "
        f"{prices['as_of']} ({prices['status']}).",
    ]


def render_report(
    analysis: Mapping[str, Any], fold: Mapping[str, Any] | None = None
) -> str:
    """The report text."""
    rows = [arm_row(arm, result) for arm, result in analysis["arms"].items()]
    frontier = ", ".join(f"`{arm}`" for arm in analysis["frontier"]) or "none"
    lines = [
        *_heading(analysis),
        "",
        *_incomplete(analysis),
        table(rows, ARM_COLUMNS),
        "",
        "Upper bounds are exact one-sided Clopper-Pearson bounds on the wrong "
        "rate, which treat declarations as independent. For a sample of whole "
        "files, the file-bootstrap bound resamples files and so allows for "
        "errors that cluster within a file; it is not exact, it is 0 when no "
        "error was seen, and it is unreliable with few files, so it sits beside "
        "the exact bound rather than replacing it. Weighted figures appear when "
        "the tier fixed the number of "
        "declarations per input label. The error upper bound, weighted when "
        "the tier fixed labels, counts wrong, undescribed and unresolved "
        "items as errors and is what the status certifies against; futility "
        "counts unresolved items as faithful. Dollar figures are per 1,000 "
        "generated descriptions, at list prices for subscription-plan usage.",
        "",
        "## Wrong inputs and wrong descriptions",
        "",
        *_inputs(analysis),
        "",
        "## Cost and accuracy",
        "",
        f"Arms no other arm beats on both wrong rate and cost: {frontier}",
        "",
        "## Does reasoning matter less with exact inputs?",
        "",
        *_interactions(analysis),
        "",
        "## Graders",
        "",
        *_graders(analysis, fold),
        "",
        *_costs(analysis),
    ]
    return "\n".join(lines).rstrip() + "\n"


def write_report(run_root: Path) -> Path:
    """Write the report from the run's analysis."""
    analysis = read_json(run_root / ANALYSIS_FILE)
    fold_path = run_root / FOLD_FILE
    fold = read_json(fold_path) if fold_path.exists() else None
    path = run_root / REPORT_FILE
    atomic_write_text(path, render_report(analysis, fold))
    return path
