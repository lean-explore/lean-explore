"""Tokens a finished run recorded, written over the estimate's assumptions.

The dry run and the estimate price output a model has not produced yet from
``assumptions.json``. After a run, its journals hold what every request used.
``measure_run`` sums them by model and effort and by grading stage, and
``apply_measurements`` puts the figures in place of the assumed ones, so
the next estimate or dry run prices screening and certification from what
the pilot recorded.

Per declaration means per declaration an arm generated, retries included,
which is the count the estimate multiplies. The request overhead is the
provider's prompt tokens per request less the same prompts counted with the
estimate's tokenizer: for Codex it is the tool's own context, for OpenRouter
any undercount by the tokenizer. It is never set below zero. Arms stopped
before they finished are left out.
"""

import copy
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from benchmarks.informalizer_v4.analyze import load_arm_summaries, load_grading
from benchmarks.informalizer_v4.generate import arm_directory
from benchmarks.informalizer_v4.grade import grading_directory
from benchmarks.informalizer_v4.journal import CallJournal
from benchmarks.informalizer_v4.tables import Column

MEASURED_FILE = "assumptions-measured.json"
STAGES = ("first_pass", "reviewer")
TOKEN_FIELDS = (
    "calls",
    "prompt_tokens",
    "counted_prompt_tokens",
    "visible_tokens",
    "reasoning_tokens",
)
MEASURED_NOTE = (
    "Figures named in measured.replaced come from a finished run's journals "
    "(estimate --measured-from); every other figure is an assumption."
)
MEASURED_COLUMNS: tuple[Column, ...] = (
    ("model", "model", ""),
    ("effort", "effort", ""),
    ("arms", "arms", "d"),
    ("declarations", "declarations", ",d"),
    ("calls", "requests", ",d"),
    ("visible", "visible tok/decl", ",.0f"),
    ("reasoning", "reasoning tok/decl", ",.0f"),
    ("assumed", "assumed reasoning tok/decl", ",.0f"),
    ("overhead", "prompt overhead tok/request", ",.0f"),
)


def journal_tokens(
    journal: CallJournal, counter: Callable[[str], int]
) -> dict[str, int]:
    """Tokens of a journal's answered requests, and their prompts counted here."""
    totals = dict.fromkeys(TOKEN_FIELDS, 0)
    for start, finish in journal.calls():
        usage = (finish or {}).get("usage") or {}
        if not usage.get("prompt_tokens"):
            continue
        completion = int(usage.get("completion_tokens") or 0)
        reasoning = int(usage.get("reasoning_tokens") or 0)
        prompt = journal.prompt(start["prompt_sha256"])
        totals["calls"] += 1
        totals["prompt_tokens"] += int(usage["prompt_tokens"])
        totals["counted_prompt_tokens"] += counter(prompt)
        totals["visible_tokens"] += max(0, completion - reasoning)
        totals["reasoning_tokens"] += reasoning
    return totals


def _add(into: dict[str, int], more: Mapping[str, int]) -> None:
    """Add counts into a running total."""
    for key, value in more.items():
        into[key] = into.get(key, 0) + value


def grading_figures(run_root: Path, counter: Callable[[str], int]) -> dict[str, Any]:
    """Tokens of each grading stage, and the flag and escalation rates."""
    directory = grading_directory(run_root)
    stages = {
        stage: journal_tokens(CallJournal(directory / stage), counter)
        for stage in STAGES
        if (directory / stage).is_dir()
    }
    _, outcomes = load_grading(run_root)
    items = list(outcomes.values())
    reviewed = [outcome for outcome in items if outcome["review"]]
    rates = {}
    if items:
        rates["flag_rate"] = sum(bool(o["flagged"]) for o in items) / len(items)
    if reviewed:
        escalated = sum(len(o["review"]) > 1 for o in reviewed)
        rates["escalation_rate"] = escalated / len(reviewed)
    return {"stages": stages, "items": len(items), "reviewed": len(reviewed), **rates}


def measure_run(run_root: Path, counter: Callable[[str], int]) -> dict[str, Any]:
    """Recorded tokens by model and effort, by grading stage, and grading rates."""
    generation: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    skipped = []
    for arm, summary in load_arm_summaries(run_root).items():
        if summary.get("stopped_by"):
            skipped.append(arm)
            continue
        figures = generation[summary["model_key"]].setdefault(summary["effort"], {})
        _add(figures, {"arms": 1, "declarations": int(summary["targets"])})
        journal = CallJournal(arm_directory(run_root, arm))
        _add(figures, journal_tokens(journal, counter))
    return {
        "generation": dict(generation),
        "grading": grading_figures(run_root, counter),
        "skipped_incomplete_arms": skipped,
    }


def _per(total: float, count: int) -> int:
    """Rounded figure per unit; zero without units."""
    return round(total / count) if count else 0


def _overhead(figures: Mapping[str, int]) -> float | None:
    """Recorded less counted prompt tokens per request, unclamped."""
    if not figures.get("calls"):
        return None
    extra = figures["prompt_tokens"] - figures["counted_prompt_tokens"]
    return extra / figures["calls"]


def _generation(
    entry: dict[str, Any], key: str, efforts: Mapping[str, Any]
) -> list[str]:
    """Write one model's measured figures over its assumptions."""
    replaced: list[str] = []
    totals: dict[str, int] = {}
    for effort, figures in efforts.items():
        if not figures.get("calls") or not figures["declarations"]:
            continue
        _add(totals, figures)
        reasoning = _per(figures["reasoning_tokens"], figures["declarations"])
        entry["reasoning_tokens_per_declaration"][effort] = reasoning
        replaced.append(f"{key} reasoning at {effort}")
    if totals:
        visible = _per(totals["visible_tokens"], totals["declarations"])
        entry["output_tokens_per_declaration"] = visible
        entry["request_overhead_tokens"] = max(0, round(_overhead(totals) or 0))
        replaced += [f"{key} output", f"{key} request overhead"]
    return replaced


def _grading(entry: dict[str, Any], measured: Mapping[str, Any]) -> list[str]:
    """Write the measured grading figures over their assumptions."""
    replaced = []
    for stage, tokens in measured["stages"].items():
        if tokens["calls"]:
            entry[stage] = {
                **entry[stage],
                "output_tokens_per_request": _per(
                    tokens["visible_tokens"], tokens["calls"]
                ),
                "reasoning_tokens_per_request": _per(
                    tokens["reasoning_tokens"], tokens["calls"]
                ),
            }
            replaced.append(f"grading {stage}")
    for rate in ("flag_rate", "escalation_rate"):
        if rate in measured:
            entry[rate] = round(measured[rate], 4)
            replaced.append(f"grading {rate}")
    return replaced


def apply_measurements(
    assumptions: Mapping[str, Any], figures: Mapping[str, Any]
) -> dict[str, Any]:
    """The assumptions with every figure the run measured written over them.

    Raises:
        ValueError: If the run used a model the assumptions do not list.
    """
    updated = copy.deepcopy(dict(assumptions))
    replaced = []
    for key, efforts in figures["generation"].items():
        if key not in updated["generation"]:
            raise ValueError(f"assumptions.json has no entry for {key}")
        replaced += _generation(updated["generation"][key], key, efforts)
    replaced += _grading(updated["grading"], figures["grading"])
    updated["_comment"] = f"{MEASURED_NOTE} {assumptions.get('_comment', '')}".strip()
    updated["measured"] = {"replaced": replaced, "figures": figures}
    return updated


def measured_rows(
    assumptions: Mapping[str, Any], figures: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """One row per model and effort: recorded figures beside the assumed ones."""
    rows = []
    for key, efforts in figures["generation"].items():
        assumed = assumptions["generation"].get(key, {})
        for effort, measured in efforts.items():
            declarations = measured["declarations"]
            rows.append(
                {
                    "model": key,
                    "effort": effort,
                    "arms": measured["arms"],
                    "declarations": declarations,
                    "calls": measured.get("calls", 0),
                    "visible": _per(measured.get("visible_tokens", 0), declarations),
                    "reasoning": _per(
                        measured.get("reasoning_tokens", 0), declarations
                    ),
                    "assumed": assumed.get("reasoning_tokens_per_declaration", {}).get(
                        effort
                    ),
                    "overhead": _overhead(measured),
                }
            )
    return rows
