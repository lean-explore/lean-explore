"""Write the funnel, the volume and cost estimates, the registry and the summary.

Output files, all in one directory, each replaced in one step:

- ``registry.json``: packages selected by a verdict on their current commit,
  within the cost limits.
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
from datetime import date
from pathlib import Path
from typing import Any

from lean_explore.extract.discovery.classify import estimate_cost
from lean_explore.extract.discovery.funnel import declaration_volume, evaluate
from lean_explore.extract.discovery.registry import (
    read_registry_names,
    summary_table,
    write_registry,
)
from lean_explore.extract.discovery.selection import Selection, degradation, select
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.stages import build_prompts, write_prompt_sample
from lean_explore.extract.discovery.store import DiscoveryStore
from lean_explore.extract.discovery.text_files import write_text_atomic

logger = logging.getLogger(__name__)

SUMMARY_ROWS = 150


def _registry_lines(selection: Selection, problems: list[str]) -> list[str]:
    """Say what happened to the registry in the Markdown summary."""
    declarations = sum(
        min(entry["declarations"], entry["max_declarations"])
        for entry in selection.registry
    )
    lines = [
        "## Registry",
        "",
        f"Selected packages: {len(selection.registry)}, with at most "
        f"{declarations:,} declarations after the cap. Held for review: "
        f"{len(selection.held)}.",
        "",
    ]
    if problems:
        lines += ["The registry was NOT replaced:", ""]
        lines += [f"- {problem}" for problem in problems]
        lines.append("")
    return lines


def _summary(
    funnel_text: str,
    volume: dict[str, int],
    cost: dict[str, Any],
    selection: Selection,
    problems: list[str],
) -> str:
    """Compose the Markdown summary."""
    entries = selection.entries
    return "\n".join(
        [
            "# Repository discovery",
            "",
            *_registry_lines(selection, problems),
            "## Funnel",
            "",
            "```",
            funnel_text,
            "```",
            "",
            "## Estimates",
            "",
            f"Candidates after the cheap filters: {volume['repositories']}.",
            "",
            f"Declarations to index: {volume['declarations']:,} "
            f"({volume['authored']:,} written in source); with a cap of "
            f"{volume['cap']:,} per repository: {volume['declarations_capped']:,} "
            f"({volume['over_cap']} repositories over the cap).",
            "",
            f"Classification: {cost['requests']} requests, about "
            f"{cost['user_tokens'] + cost['system_tokens'] * cost['requests']:,} "
            f"input and {cost['output_tokens']:,} output tokens; "
            f"${cost['standard_dollars']:.2f} standard, "
            f"${cost['batch_dollars']:.2f} batch.",
            "",
            f"## Largest candidates (top {SUMMARY_ROWS})",
            "",
            summary_table(entries, SUMMARY_ROWS),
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
        write_registry(selection.registry, output_directory / "registry.json")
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
) -> dict[str, Any]:
    """Evaluate the cache and write every output file.

    Args:
        store: Discovery cache.
        settings: Thresholds, prices and prompt sizes.
        output_directory: Directory for the output files.
        today: Date used for push ages in prompts.
        prompt_sample: Number of prompts saved in full.
        allow_degraded: Replace the registry even when the run is degraded.

    Returns:
        The content of ``report.json``. ``registry.written`` is False, and
        ``registry.problems`` says why, when the previous registry was kept.

    Raises:
        ValueError: If the existing ``registry.json`` cannot be read.
    """
    previous_names = read_registry_names(output_directory / "registry.json")
    funnel, candidates = evaluate(store, settings)
    prompts = build_prompts(candidates, settings, today)
    selection = select(store, candidates, prompts, settings, previous_names)
    problems = degradation(funnel, selection, previous_names, settings)
    funnel.steps.append(selection.step)
    volume = declaration_volume(candidates, settings.declaration_cap)
    cost = estimate_cost(
        [f"{prompt.stable}\n{prompt.volatile}" for prompt in prompts], settings
    ).as_dict()
    write_prompt_sample(prompts, output_directory / "prompts", prompt_sample)
    written = _write_registries(selection, output_directory, problems, allow_degraded)
    summary = _summary(funnel.render(), volume, cost, selection, problems)
    write_text_atomic(output_directory / "summary.md", summary)
    report = {
        "funnel": funnel.as_dict(),
        "volume": volume,
        "cost": cost,
        "registry": {
            "written": written,
            "problems": problems,
            "selected": len(selection.registry),
            "held": len(selection.held),
        },
    }
    write_text_atomic(
        output_directory / "report.json", json.dumps(report, indent=2) + "\n"
    )
    return report
