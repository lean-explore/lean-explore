"""Write the funnel, the volume and cost estimates, the registry and the summary.

Output files, all in one directory:

- ``registry.json``: packages selected by a current verdict.
- ``candidates.json``: every repository that passed the cheap filters, with its
  verdict when there is one.
- ``summary.md``: the funnel, the estimates and the largest candidates.
- ``report.json``: the funnel and the estimates as data.
- ``prompts/prompts.jsonl``: the full requests of a sample of candidates.
"""

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from lean_explore.extract.discovery.classify import estimate_cost
from lean_explore.extract.discovery.funnel import (
    Candidate,
    FunnelStep,
    declaration_volume,
    evaluate,
)
from lean_explore.extract.discovery.registry import (
    registry_entry,
    summary_table,
    write_registry,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.stages import (
    build_prompts,
    selected_verdict,
    write_prompt_sample,
)
from lean_explore.extract.discovery.store import DiscoveryStore

SUMMARY_ROWS = 150


def _verdicts(
    store: DiscoveryStore, candidates: list[Candidate], settings: DiscoverySettings
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], FunnelStep]:
    """Pair candidates with their verdicts and count the classification stage."""
    verdicts = store.stage("classifications")
    entries, selected = [], []
    rejected: Counter = Counter()
    for candidate in candidates:
        cached = verdicts.get(candidate.record["key"])
        verdict = cached[1] if cached else None
        entry = registry_entry(
            candidate.record, candidate.probe, candidate.sources, verdict
        )
        entries.append(entry)
        if verdict is None:
            rejected["not-classified"] += 1
        elif selected_verdict(cached, settings):
            selected.append(entry)
        else:
            rejected[f"declined-{verdict['category']}"] += 1
    return entries, selected, FunnelStep("classify", len(selected), rejected)


def _summary(
    funnel_text: str,
    volume: dict[str, int],
    cost: dict[str, Any],
    entries: list[dict[str, Any]],
) -> str:
    """Compose the Markdown summary."""
    return "\n".join(
        [
            "# Repository discovery",
            "",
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


def write_report(
    store: DiscoveryStore,
    settings: DiscoverySettings,
    output_directory: Path,
    today: date,
    prompt_sample: int = 50,
) -> dict[str, Any]:
    """Evaluate the cache and write every output file.

    Args:
        store: Discovery cache.
        settings: Thresholds, prices and prompt sizes.
        output_directory: Directory for the output files.
        today: Date used for push ages in prompts.
        prompt_sample: Number of prompts saved in full.

    Returns:
        The content of ``report.json``.
    """
    funnel, candidates = evaluate(store, settings)
    entries, selected, step = _verdicts(store, candidates, settings)
    funnel.steps.append(step)
    volume = declaration_volume(candidates, settings.declaration_cap)
    prompts = build_prompts(candidates, settings, today)
    cost = estimate_cost(
        [f"{prompt.stable}\n{prompt.volatile}" for prompt in prompts], settings
    ).as_dict()
    write_prompt_sample(prompts, output_directory / "prompts", prompt_sample)
    write_registry(selected, output_directory / "registry.json")
    write_registry(entries, output_directory / "candidates.json")
    summary = _summary(funnel.render(), volume, cost, entries)
    (output_directory / "summary.md").write_text(summary, encoding="utf-8")
    report = {"funnel": funnel.as_dict(), "volume": volume, "cost": cost}
    (output_directory / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
