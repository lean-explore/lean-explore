"""Apply the filters to the cache and count what each one removes.

The funnel reads only the cache, so it can be recomputed with other thresholds
without any request. A repository that a stage has not reached yet is counted
as ``not-probed`` or ``not-parsed`` rather than silently dropped, and one whose
last attempt failed is counted under the reason of the failure.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from lean_explore.extract.discovery.candidates import Candidate
from lean_explore.extract.discovery.selection.filters import (
    metadata_rejection,
    probe_rejection,
    sources_rejection,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import is_current_summary
from lean_explore.extract.discovery.storage import DiscoveryStore, failure_reason


@dataclass
class FunnelStep:
    """Repositories left after one stage, and why the others were removed.

    Attributes:
        stage: Name of the stage.
        remaining: Number of repositories left.
        rejected: Number of repositories removed, by reason.
        unfinished: Reason of each repository, by lowercase ``owner/name``,
            that was removed only because the stage has no result for its
            current input. These are counted in ``rejected`` as well.
    """

    stage: str
    remaining: int = 0
    rejected: Counter = field(default_factory=Counter)
    unfinished: dict[str, str] = field(default_factory=dict)

    def leave_unfinished(self, name: str, reason: str) -> None:
        """Remove a repository that the stage has no current result for."""
        self.rejected[reason] += 1
        self.unfinished[name] = reason


@dataclass
class Funnel:
    """Counts after every stage, in order."""

    steps: list[FunnelStep] = field(default_factory=list)

    def render(self) -> str:
        """Format the funnel as plain text, one stage per line."""
        lines = []
        for step in self.steps:
            reasons = ", ".join(
                f"{name} {count}" for name, count in step.rejected.most_common()
            )
            lines.append(f"{step.stage:<10} {step.remaining:>7}   {reasons}".rstrip())
        return "\n".join(lines)

    def as_dict(self) -> list[dict[str, Any]]:
        """Return the funnel as JSON-ready dictionaries."""
        return [
            {
                "stage": step.stage,
                "remaining": step.remaining,
                "rejected": dict(step.rejected),
            }
            for step in self.steps
        ]


def _after_metadata(
    store: DiscoveryStore, settings: DiscoverySettings, funnel: Funnel
) -> list[Candidate]:
    """Keep the listed repositories that pass the metadata filters."""
    records = list(store.repositories())
    funnel.steps.append(FunnelStep("listed", len(records)))
    step = FunnelStep("metadata")
    kept = []
    for record in records:
        reason = metadata_rejection(record, settings)
        if reason:
            step.rejected[reason] += 1
        else:
            kept.append(Candidate(record))
    step.remaining = len(kept)
    funnel.steps.append(step)
    return kept


def _after_probe(
    candidates: list[Candidate],
    store: DiscoveryStore,
    settings: DiscoverySettings,
    funnel: Funnel,
) -> list[Candidate]:
    """Keep the candidates whose current probe passes the probe filters."""
    probes = store.stage("probes")
    failures = store.failures("probes")
    step = FunnelStep("probe")
    kept = []
    for candidate in candidates:
        key = candidate.record["key"]
        cached = probes.get(key)
        pushed_at = candidate.record["pushed_at"]
        if cached is None or cached[0] != pushed_at:
            step.leave_unfinished(
                key,
                failure_reason(failures.get(key), pushed_at, "not-probed", settings),
            )
            continue
        candidate.probe = cached[1]
        reason = probe_rejection(candidate.probe, settings)
        if reason:
            step.rejected[reason] += 1
        else:
            kept.append(candidate)
    step.remaining = len(kept)
    funnel.steps.append(step)
    return kept


def _after_sources(
    candidates: list[Candidate],
    store: DiscoveryStore,
    settings: DiscoverySettings,
    funnel: Funnel,
) -> list[Candidate]:
    """Keep the candidates whose parsed sources pass the source filters."""
    sources = store.stage("sources")
    failures = store.failures("sources")
    step = FunnelStep("sources")
    kept = []
    for candidate in candidates:
        key = candidate.record["key"]
        cached = sources.get(key)
        commit = candidate.probe["commit"]
        if cached is None or not is_current_summary(cached, commit, settings):
            step.leave_unfinished(
                key, failure_reason(failures.get(key), commit, "not-parsed", settings)
            )
            continue
        candidate.sources = cached[1]
        reason = sources_rejection(candidate.sources, settings)
        if reason:
            step.rejected[reason] += 1
        else:
            kept.append(candidate)
    step.remaining = len(kept)
    funnel.steps.append(step)
    return kept


def evaluate(
    store: DiscoveryStore, settings: DiscoverySettings, through: str = "sources"
) -> tuple[Funnel, list[Candidate]]:
    """Run the cached repositories through the filters.

    Args:
        store: Discovery cache.
        settings: Thresholds to apply.
        through: Last stage to apply: ``metadata``, ``probe`` or ``sources``.

    Returns:
        The funnel and the candidates that pass every applied stage.
    """
    funnel = Funnel()
    candidates = _after_metadata(store, settings, funnel)
    if through == "metadata":
        return funnel, candidates
    candidates = _after_probe(candidates, store, settings, funnel)
    if through == "probe":
        return funnel, candidates
    return funnel, _after_sources(candidates, store, settings, funnel)


def declaration_volume(candidates: list[Candidate], cap: int) -> dict[str, int]:
    """Sum the declarations source extraction would store, with and without a cap.

    ``authored`` counts every declaration written in source, for comparison.
    """
    counts = [
        candidate.sources.get("indexed_declarations", 0) for candidate in candidates
    ]
    return {
        "repositories": len(counts),
        "authored": sum(
            candidate.sources.get("declarations", 0) for candidate in candidates
        ),
        "declarations": sum(counts),
        "declarations_capped": sum(min(count, cap) for count in counts),
        "cap": cap,
        "over_cap": sum(1 for count in counts if count > cap),
    }
