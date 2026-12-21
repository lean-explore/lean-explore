"""Write the funnel, the volume and cost estimates, the registry and the summary.

Output files, all in one directory, each replaced in one step:

- ``registry.json``: packages selected by a verdict on their current commit,
  within the cost limits, and the previous entries of packages whose
  repository has no current result.
- ``held.json``: newly selected packages too large to enter without review.
- ``candidates.json``: every repository that passed the cheap filters, with its
  verdict when there is one.
- ``summary.md``: the funnel, the estimates and the largest candidates.
- ``report.json``: the funnel and the estimates as data.
- ``prompts/prompts.jsonl``: the full requests of a sample of candidates.

``registry.json`` and ``held.json`` are left as they are when the run is
degraded: too many repositories without a probe or a parse, too many failed
fetches, or too many packages of the previous registry gone.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from lean_explore.extract.discovery import json_values
from lean_explore.extract.discovery.classify import (
    CostEstimate,
    build_prompts,
    estimate_cost,
    write_prompt_sample,
)
from lean_explore.extract.discovery.report.limits import (
    Selection,
    carry_over,
    degradation,
    select,
)
from lean_explore.extract.discovery.report.registry import (
    PublishedEntry,
    read_registry,
    summary_table,
    write_registry,
)
from lean_explore.extract.discovery.selection import (
    DeclarationVolume,
    Funnel,
    FunnelRow,
    days_since,
    declaration_volume,
    evaluate,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import DiscoveryStore, write_text_atomic

logger = logging.getLogger(__name__)

SUMMARY_ROWS = 150
_CARRIED_SINCE_KEY = "carried_since"


@dataclass(frozen=True)
class RegistryOutcome:
    """What a report did to the registry.

    Attributes:
        written: Whether ``registry.json`` was replaced.
        problems: Why the run is degraded; empty when it is not.
        selected: Packages selected by a current verdict.
        carried_over: Days each carried package has had no current result.
        held: Packages held for review.
    """

    written: bool
    problems: list[str]
    selected: int
    carried_over: dict[str, int]
    held: int


@dataclass(frozen=True)
class Report:
    """The content of ``report.json``."""

    funnel: list[FunnelRow]
    volume: DeclarationVolume
    cost: CostEstimate
    registry: RegistryOutcome

    def to_json(self) -> str:
        """Render the report as indented JSON."""
        return json.dumps(asdict(self), indent=2)


def _carried_days(
    store: DiscoveryStore, carried: Sequence[PublishedEntry], today: date
) -> dict[str, int]:
    """Return for how many days each carried entry has had no current result.

    The date on which an entry was first carried over is kept in the cache, not
    in the entry, which stays as it was. It is forgotten once the package has a
    current result again.
    """
    known = json_values.fields(json.loads(store.get_state(_CARRIED_SINCE_KEY) or "{}"))
    since = {
        entry["name"]: json_values.text(known.get(entry["name"], today.isoformat()))
        for entry in carried
    }
    store.set_state(_CARRIED_SINCE_KEY, json.dumps(since))
    days = {name: days_since(day, today) or 0 for name, day in since.items()}
    return dict(sorted(days.items(), key=lambda item: (-item[1], item[0])))


def _registry_lines(selection: Selection, outcome: RegistryOutcome) -> list[str]:
    """Say what happened to the registry in the Markdown summary."""
    declarations = sum(
        min(entry["declarations"], entry["max_declarations"])
        for entry in selection.registry
    )
    lines = [
        "## Registry",
        "",
        f"Selected packages: {outcome.selected}, with at most "
        f"{declarations:,} declarations after the cap. Held for review: "
        f"{outcome.held}.",
        "",
    ]
    if outcome.carried_over:
        lines += [
            f"Carried over from the previous registry: {len(outcome.carried_over)}, "
            "because their repositories have no current result. Longest first:",
            "",
        ]
        lines += [
            f"- {name}: {days} days"
            for name, days in list(outcome.carried_over.items())[:SUMMARY_ROWS]
        ]
        lines.append("")
    if outcome.problems:
        lines += ["The registry was NOT replaced:", ""]
        lines += [f"- {problem}" for problem in outcome.problems]
        lines.append("")
    return lines


def _summary(funnel: Funnel, report: Report, selection: Selection) -> str:
    """Compose the Markdown summary."""
    volume, cost = report.volume, report.cost
    return "\n".join(
        [
            "# Repository discovery",
            "",
            *_registry_lines(selection, report.registry),
            "## Funnel",
            "",
            "```",
            funnel.render(),
            "```",
            "",
            "## Estimates",
            "",
            f"Candidates after the cheap filters: {volume.repositories}.",
            "",
            f"Declarations to index: {volume.declarations:,} "
            f"({volume.authored:,} written in source); with a cap of "
            f"{volume.cap:,} per repository: {volume.declarations_capped:,} "
            f"({volume.over_cap} repositories over the cap).",
            "",
            f"Classification: {cost.requests} requests, about "
            f"{cost.user_tokens + cost.system_tokens * cost.requests:,} "
            f"input and {cost.output_tokens:,} output tokens; "
            f"${cost.dollars:.2f}.",
            "",
            f"## Largest candidates (top {SUMMARY_ROWS})",
            "",
            summary_table(selection.entries, SUMMARY_ROWS),
        ]
    )


def _write_registries(
    selection: Selection,
    output_directory: Path,
    problems: list[str],
    allow_degraded: bool,
) -> bool:
    """Replace the registry files unless the run is degraded.

    ``registry.json`` and ``held.json`` are kept when there are problems and
    degraded runs are not allowed. ``candidates.json`` is always written.

    Returns:
        Whether ``registry.json`` and ``held.json`` were replaced.
    """
    written = allow_degraded or not problems
    if written:
        write_registry(selection.published, output_directory / "registry.json")
        write_registry(selection.held, output_directory / "held.json")
    else:
        logger.error("Keeping the previous registry: %s", "; ".join(problems))
    write_registry(selection.entries, output_directory / "candidates.json")
    return written


def write_report(
    store: DiscoveryStore,
    settings: DiscoverySettings,
    output_directory: Path,
    today: date,
    prompt_sample: int = 50,
    allow_degraded: bool = False,
) -> Report:
    """Evaluate the cache and write every output file.

    Args:
        store: Discovery cache.
        settings: Thresholds, prices and prompt sizes.
        output_directory: Directory for the output files.
        today: Date used for push ages in prompts and for the days an entry
            has been carried over.
        prompt_sample: Number of prompts saved in full.
        allow_degraded: Replace the registry even when the run is degraded.

    Returns:
        The content of ``report.json``. ``registry.written`` is False, and
        ``registry.problems`` says why, when the previous registry was kept.

    Raises:
        ValueError: If the existing ``registry.json`` cannot be read.
    """
    previous = read_registry(output_directory / "registry.json") or {}
    funnel, candidates = evaluate(store, settings)
    prompts = build_prompts(candidates, settings, today)
    selection = select(store, candidates, prompts, settings, previous)
    funnel.steps.append(selection.step)
    selection.carried = carry_over(funnel, previous, settings.declaration_cap)
    carried_days = _carried_days(store, selection.carried, today)
    problems = degradation(funnel, selection, previous, settings)
    volume = declaration_volume(candidates, settings.declaration_cap)
    cost = estimate_cost(
        [f"{prompt.stable}\n{prompt.volatile}" for prompt in prompts], settings
    )
    write_prompt_sample(prompts, output_directory / "prompts", prompt_sample)
    written = _write_registries(selection, output_directory, problems, allow_degraded)
    outcome = RegistryOutcome(
        written=written,
        problems=problems,
        selected=len(selection.registry),
        carried_over=carried_days,
        held=len(selection.held),
    )
    report = Report(funnel.rows(), volume, cost, outcome)
    summary = _summary(funnel, report, selection)
    write_text_atomic(output_directory / "summary.md", summary)
    write_text_atomic(output_directory / "report.json", report.to_json() + "\n")
    return report
