"""Decide which classified candidates enter the registry.

A candidate is selected only by a verdict whose fingerprint matches the
candidate's current prompt, that is, a verdict given for the same commit, model
and instructions. The model's answer alone never decides what is spent:

- a package the previous registry did not hold, with more than
  ``review_declarations`` declarations, is held for a person to review unless
  its repository is in ``approved_repositories``;
- the packages one report adds may bring at most ``new_declaration_budget``
  declarations, each counted up to ``declaration_cap``; the rest wait for a
  later report;
- every entry carries ``max_declarations`` for the index build to enforce.

The module also decides whether a run is too degraded to replace the previous
registry.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from lean_explore.extract.discovery.classify import Verdict, should_index
from lean_explore.extract.discovery.funnel import Candidate, Funnel, FunnelStep
from lean_explore.extract.discovery.registry import registry_entry
from lean_explore.extract.discovery.retries import failure_reason
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.stages import Prompt
from lean_explore.extract.discovery.store import DiscoveryStore

_FAILED_SOURCE_REASONS = (
    "fetch-failed",
    "read-failed",
    "parse-crashed",
    "parse-timeout",
    "parse-failed",
    "parser-missing",
    "inspect-error",
)
"""Reasons of the sources stage that are failures, not judgements."""


@dataclass
class Selection:
    """The outcome of pairing candidates with their verdicts.

    Attributes:
        entries: Every candidate as a registry entry, selected or not.
        registry: Entries that enter the registry.
        held: Newly selected entries held for review.
        step: Funnel step of the classification stage.
    """

    entries: list[dict[str, Any]] = field(default_factory=list)
    registry: list[dict[str, Any]] = field(default_factory=list)
    held: list[dict[str, Any]] = field(default_factory=list)
    step: FunnelStep = field(default_factory=lambda: FunnelStep("classify", 0))


def selected_verdict(
    cached: tuple[str | None, dict[str, Any]] | None,
    prompt: Prompt,
    settings: DiscoverySettings,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return the verdict that applies to a prompt, and why it does not select.

    Returns:
        ``(verdict, reason)``. The verdict is None when none was stored for
        this fingerprint. The reason is None when the verdict selects the
        repository.
    """
    if cached is None or cached[0] != prompt.fingerprint:
        return None, "not-classified"
    record = cached[1]
    fields = {key: record[key] for key in Verdict.__dataclass_fields__}
    if should_index(Verdict(**fields), settings):
        return record, None
    return record, f"declined-{record['category']}"


def _admit_new(
    selection: Selection,
    new: list[tuple[str, dict[str, Any]]],
    settings: DiscoverySettings,
) -> None:
    """Hold, admit or defer the selected packages the last registry lacked.

    Packages with more stars come first, so the budget goes to them.
    """
    budget = settings.new_declaration_budget
    approved = {name.lower() for name in settings.approved_repositories}
    for key, entry in sorted(new, key=lambda item: (-item[1]["stars"], item[0])):
        cost = min(entry["declarations"], settings.declaration_cap)
        if entry["declarations"] > settings.review_declarations and key not in approved:
            selection.held.append(entry)
            selection.step.rejected["held-for-review"] += 1
        elif cost > budget:
            selection.step.rejected["deferred-budget"] += 1
        else:
            budget -= cost
            selection.registry.append(entry)


def select(
    store: DiscoveryStore,
    candidates: list[Candidate],
    prompts: list[Prompt],
    settings: DiscoverySettings,
    previous_names: set[str] | None,
) -> Selection:
    """Pair candidates with their verdicts and apply the cost limits.

    Args:
        store: Discovery cache.
        candidates: Candidates that passed the cheap filters.
        prompts: The current prompt of each candidate, in the same order.
        settings: Selection rule, cap, budget and review threshold.
        previous_names: Package names of the registry being replaced, or None
            when there is none.

    Returns:
        The entries, the registry, the held entries and the funnel step.
    """
    verdicts = store.stage("classifications")
    failures = store.failures("classifications")
    selection = Selection()
    new = []
    for candidate, prompt in zip(candidates, prompts, strict=True):
        key = candidate.record["key"]
        verdict, reason = selected_verdict(verdicts.get(key), prompt, settings)
        entry = registry_entry(
            candidate.record,
            candidate.probe,
            candidate.sources,
            verdict,
            settings.declaration_cap,
        )
        selection.entries.append(entry)
        if verdict is None and key in failures:
            reason = failure_reason(failures[key], settings)
        if reason:
            selection.step.rejected[reason] += 1
        elif not entry["repo"] or not entry["ref"]:
            selection.step.rejected["invalid-entry"] += 1
        elif previous_names is not None and entry["name"] in previous_names:
            selection.registry.append(entry)
        else:
            new.append((key, entry))
    _admit_new(selection, new, settings)
    selection.step.remaining = len(selection.registry)
    return selection


def _share(rejected: Counter, reasons: tuple[str, ...], total: int) -> float:
    """Return the share of ``total`` rejected for the given reasons."""
    if not total:
        return 0.0
    count = sum(
        number
        for reason, number in rejected.items()
        if reason.removeprefix("gave-up-") in reasons
    )
    return count / total


def _stage_shares(
    funnel: Funnel, settings: DiscoverySettings
) -> list[tuple[str, float, float]]:
    """Return, per threshold, a label, the measured share and its limit."""
    steps = {step.stage: step for step in funnel.steps}
    probed, parsed = steps["probe"], steps["sources"]
    listed, reachable = steps["metadata"].remaining, probed.remaining
    return [
        (
            "not probed",
            _share(probed.rejected, ("not-probed", "probe-failed"), listed),
            settings.max_not_probed_share,
        ),
        (
            "not parsed",
            _share(parsed.rejected, ("not-parsed",), reachable),
            settings.max_not_parsed_share,
        ),
        (
            "failed to fetch or parse",
            _share(parsed.rejected, _FAILED_SOURCE_REASONS, reachable),
            settings.max_fetch_failed_share,
        ),
    ]


def degradation(
    funnel: Funnel,
    selection: Selection,
    previous_names: set[str] | None,
    settings: DiscoverySettings,
) -> list[str]:
    """List the reasons a run should not replace the previous registry.

    Args:
        funnel: Funnel with the ``metadata``, ``probe`` and ``sources`` steps.
        selection: Selection of this run.
        previous_names: Package names of the registry being replaced, or None.
        settings: The ``max_*_share`` thresholds.

    Returns:
        One sentence per threshold that the run exceeds; empty when the
        registry may be written.
    """
    problems = [
        f"{share:.1%} of the repositories are {label} (limit {limit:.1%})"
        for label, share, limit in _stage_shares(funnel, settings)
        if share > limit
    ]
    if previous_names:
        kept = {entry["name"] for entry in selection.registry}
        dropped = len(previous_names - kept) / len(previous_names)
        if dropped > settings.max_selected_drop_share:
            problems.append(
                f"{dropped:.1%} of the previous registry's packages would be "
                f"dropped (limit {settings.max_selected_drop_share:.1%})"
            )
    return problems
