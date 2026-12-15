"""Apply the filters to the cache and count what each one removes.

The funnel reads only the cache, so it can be recomputed with other thresholds
without any request. A repository that a stage has not reached yet is counted
as ``not-probed`` or ``not-parsed`` rather than silently dropped.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from lean_explore.extract.discovery.filters import (
    metadata_rejection,
    probe_rejection,
    sources_rejection,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SUMMARY_VERSION
from lean_explore.extract.discovery.store import DiscoveryStore


@dataclass
class Candidate:
    """A repository with the results of every stage it has passed."""

    record: dict[str, Any]
    probe: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, Any] = field(default_factory=dict)


@dataclass
class FunnelStep:
    """Repositories left after one stage, and why the others were removed."""

    stage: str
    remaining: int
    rejected: Counter = field(default_factory=Counter)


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


def is_current_summary(
    cached: tuple[str | None, dict[str, Any]] | None, commit: str | None
) -> bool:
    """Tell whether a cached source summary describes this commit and version."""
    return (
        cached is not None
        and cached[0] == commit
        and cached[1].get("summary_version") == SUMMARY_VERSION
    )


def _after_metadata(
    store: DiscoveryStore, settings: DiscoverySettings, funnel: Funnel
) -> list[Candidate]:
    """Keep the listed repositories that pass the metadata filters."""
    records = list(store.repositories())
    funnel.steps.append(FunnelStep("listed", len(records)))
    rejected: Counter = Counter()
    kept = []
    for record in records:
        reason = metadata_rejection(record, settings)
        if reason:
            rejected[reason] += 1
        else:
            kept.append(Candidate(record))
    funnel.steps.append(FunnelStep("metadata", len(kept), rejected))
    return kept


def _after_probe(
    candidates: list[Candidate],
    probes: dict[str, tuple[str | None, dict[str, Any]]],
    settings: DiscoverySettings,
    funnel: Funnel,
) -> list[Candidate]:
    """Keep the candidates whose current probe passes the probe filters."""
    rejected: Counter = Counter()
    kept = []
    for candidate in candidates:
        cached = probes.get(candidate.record["key"])
        if cached is None or cached[0] != candidate.record["pushed_at"]:
            rejected["not-probed"] += 1
            continue
        candidate.probe = cached[1]
        reason = probe_rejection(candidate.probe, settings)
        if reason:
            rejected[reason] += 1
        else:
            kept.append(candidate)
    funnel.steps.append(FunnelStep("probe", len(kept), rejected))
    return kept


def _after_sources(
    candidates: list[Candidate],
    sources: dict[str, tuple[str | None, dict[str, Any]]],
    settings: DiscoverySettings,
    funnel: Funnel,
) -> list[Candidate]:
    """Keep the candidates whose parsed sources pass the source filters."""
    rejected: Counter = Counter()
    kept = []
    for candidate in candidates:
        cached = sources.get(candidate.record["key"])
        if cached is None or not is_current_summary(cached, candidate.probe["commit"]):
            rejected["not-parsed"] += 1
            continue
        candidate.sources = cached[1]
        reason = sources_rejection(candidate.sources, settings)
        if reason:
            rejected[reason] += 1
        else:
            kept.append(candidate)
    funnel.steps.append(FunnelStep("sources", len(kept), rejected))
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
    candidates = _after_probe(candidates, store.stage("probes"), settings, funnel)
    if through == "probe":
        return funnel, candidates
    return funnel, _after_sources(candidates, store.stage("sources"), settings, funnel)


def declaration_volume(candidates: list[Candidate], cap: int) -> dict[str, int]:
    """Sum the declarations source extraction would store, with and without a cap.

    ``authored`` counts every declaration written in source, for comparison.
    """
    counts = [
        candidate.sources.get("indexed_declarations", 0) for candidate in candidates
    ]
    return {
        "repositories": len(counts),
        "authored": sum(c.sources.get("declarations", 0) for c in candidates),
        "declarations": sum(counts),
        "declarations_capped": sum(min(count, cap) for count in counts),
        "cap": cap,
        "over_cap": sum(1 for count in counts if count > cap),
    }
