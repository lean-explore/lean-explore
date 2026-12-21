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

A package of the previous registry is removed only by a judgement: a filter or
the model rejects it, or it is no longer listed. While a stage has no result
for its current input, because the stage has not run or keeps failing, its
previous entry is carried over unchanged. That entry names a commit that was
judged and costs nothing new, so there is no limit on how long it may stay.

The module also decides whether a run is too degraded to replace the previous
registry.
"""

from dataclasses import dataclass, field
from typing import Any

from lean_explore.extract.discovery.candidates import Candidate, package_name
from lean_explore.extract.discovery.classify import Prompt, Verdict, should_index
from lean_explore.extract.discovery.report.registry import registry_entry
from lean_explore.extract.discovery.selection import Funnel, FunnelStep
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import DiscoveryStore, failure_reason


@dataclass
class Selection:
    """The outcome of pairing candidates with their verdicts.

    Attributes:
        entries: Every candidate as a registry entry, selected or not.
        registry: Entries selected by a current verdict.
        carried: Entries of the previous registry that stay in it although
            their repository has no current result.
        held: Newly selected entries held for review.
        step: Funnel step of the classification stage.
    """

    entries: list[dict[str, Any]] = field(default_factory=list)
    registry: list[dict[str, Any]] = field(default_factory=list)
    carried: list[dict[str, Any]] = field(default_factory=list)
    held: list[dict[str, Any]] = field(default_factory=list)
    step: FunnelStep = field(default_factory=lambda: FunnelStep("classify"))

    @property
    def published(self) -> list[dict[str, Any]]:
        """Every entry of the new registry."""
        return [*self.registry, *self.carried]


def selected_verdict(
    cached: tuple[str | None, dict[str, Any]] | None,
    prompt: Prompt,
    settings: DiscoverySettings,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return the verdict that applies to a prompt, and why it does not select.

    Returns:
        ``(verdict, reason)``. Both are None when no verdict was stored for
        this fingerprint. The reason alone is None when the verdict selects
        the repository.
    """
    if cached is None or cached[0] != prompt.fingerprint:
        return None, None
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
    previous: dict[str, dict[str, Any]],
) -> Selection:
    """Pair candidates with their verdicts and apply the cost limits.

    Args:
        store: Discovery cache.
        candidates: Candidates that passed the cheap filters.
        prompts: The current prompt of each candidate, in the same order.
        settings: Selection rule, cap, budget and review threshold.
        previous: Entries of the registry being replaced, by name.

    Returns:
        The entries, the registry, the held entries and the funnel step.
        ``carry_over`` fills in the carried entries.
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
        if verdict is None:
            selection.step.leave_unfinished(
                key,
                failure_reason(
                    failures.get(key), prompt.attempt_key, "not-classified", settings
                ),
            )
        elif reason:
            selection.step.rejected[reason] += 1
        elif not entry["repo"] or not entry["ref"]:
            selection.step.rejected["invalid-entry"] += 1
        elif entry["name"] in previous:
            selection.registry.append(entry)
        else:
            new.append((key, entry))
    _admit_new(selection, new, settings)
    selection.step.remaining = len(selection.registry)
    return selection


def carry_over(
    funnel: Funnel, previous: dict[str, dict[str, Any]], declaration_cap: int
) -> list[dict[str, Any]]:
    """Return the previous entries of repositories without a current result.

    An entry is unchanged but for ``max_declarations``, which a lower cap
    lowers.

    Args:
        funnel: Funnel with every step, the ``classify`` step included.
        previous: Entries of the registry being replaced, by name.
        declaration_cap: Most declarations an entry may allow now.
    """
    names = {package_name(key) for step in funnel.steps for key in step.unfinished}
    entries = [previous[name] for name in sorted(names & previous.keys())]
    return [
        {
            **entry,
            "max_declarations": min(
                entry.get("max_declarations", declaration_cap), declaration_cap
            ),
        }
        for entry in entries
    ]


def _stage_shares(
    funnel: Funnel, settings: DiscoverySettings
) -> list[tuple[str, float, float]]:
    """Return, per threshold, a label, the measured share and its limit."""
    steps = {step.stage: step for step in funnel.steps}
    probe, sources = steps["probe"], steps["sources"]
    listed = max(steps["metadata"].remaining, 1)
    reachable = max(probe.remaining, 1)
    not_parsed = sources.rejected["not-parsed"]
    failed = len(sources.unfinished) - not_parsed
    return [
        ("not probed", len(probe.unfinished) / listed, settings.max_not_probed_share),
        ("not parsed", not_parsed / reachable, settings.max_not_parsed_share),
        (
            "failed to fetch or parse",
            failed / reachable,
            settings.max_fetch_failed_share,
        ),
    ]


def degradation(
    funnel: Funnel,
    selection: Selection,
    previous: dict[str, dict[str, Any]],
    settings: DiscoverySettings,
) -> list[str]:
    """List the reasons a run should not replace the previous registry.

    Args:
        funnel: Funnel with the ``metadata``, ``probe`` and ``sources`` steps.
        selection: Selection of this run, with the carried entries.
        previous: Entries of the registry being replaced, by name.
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
    if previous:
        kept = {entry["name"] for entry in selection.published}
        dropped = len(previous.keys() - kept) / len(previous)
        if dropped > settings.max_selected_drop_share:
            problems.append(
                f"{dropped:.1%} of the previous registry's packages would be "
                f"dropped (limit {settings.max_selected_drop_share:.1%})"
            )
    return problems
