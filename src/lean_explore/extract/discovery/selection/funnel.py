"""Apply the filters to the cache and count what each one removes.

The funnel reads only the cache, so it can be recomputed with other thresholds
without any request. A repository that a stage has not reached yet is counted
as ``not-probed`` or ``not-parsed`` rather than silently dropped, and one whose
last attempt failed is counted under the reason of the failure.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from lean_explore.extract.discovery.candidates import Candidate, ProbedRepository
from lean_explore.extract.discovery.github import PROBES
from lean_explore.extract.discovery.records import ListedRepository
from lean_explore.extract.discovery.selection.filters import (
    metadata_rejection,
    probe_rejection,
    sources_rejection,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.sources import SOURCES, current_summary
from lean_explore.extract.discovery.storage import (
    DiscoveryStore,
    current_record,
    failure_reason,
)

FunnelStage = Literal["listed", "metadata", "probe", "sources", "classify"]
"""Stages of the funnel, in order."""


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

    stage: FunnelStage
    remaining: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    unfinished: dict[str, str] = field(default_factory=dict)

    def leave_unfinished(self, name: str, reason: str) -> None:
        """Remove a repository that the stage has no current result for."""
        self.rejected[reason] += 1
        self.unfinished[name] = reason


@dataclass(frozen=True)
class FunnelRow:
    """One step of the funnel as the report shows it."""

    stage: FunnelStage
    remaining: int
    rejected: dict[str, int]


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

    def rows(self) -> list[FunnelRow]:
        """Return the counts of every stage."""
        return [
            FunnelRow(step.stage, step.remaining, dict(step.rejected))
            for step in self.steps
        ]


def filter_metadata(
    store: DiscoveryStore, settings: DiscoverySettings
) -> tuple[Funnel, list[ListedRepository]]:
    """Return the listed repositories that pass the metadata filters."""
    repositories = store.repositories()
    step = FunnelStep("metadata")
    kept = []
    for name, repository in repositories.items():
        if repository is None:
            step.leave_unfinished(name, "unreadable-record")
        elif reason := metadata_rejection(repository, settings):
            step.rejected[reason] += 1
        else:
            kept.append(repository)
    step.remaining = len(kept)
    return Funnel([FunnelStep("listed", len(repositories)), step]), kept


def filter_probes(
    store: DiscoveryStore, settings: DiscoverySettings
) -> tuple[Funnel, list[ProbedRepository]]:
    """Return the repositories whose current probe passes the probe filters too."""
    funnel, repositories = filter_metadata(store, settings)
    probes = store.results(PROBES)
    failures = store.failures("probes")
    step = FunnelStep("probe")
    kept = []
    for repository in repositories:
        key, pushed_at = repository.key, repository.pushed_at
        probe = current_record(probes.get(key), pushed_at)
        if probe is None:
            step.leave_unfinished(
                key,
                failure_reason(failures.get(key), pushed_at, "not-probed", settings),
            )
        elif reason := probe_rejection(probe, settings):
            step.rejected[reason] += 1
        else:
            kept.append(ProbedRepository(repository, probe))
    step.remaining = len(kept)
    funnel.steps.append(step)
    return funnel, kept


def evaluate(
    store: DiscoveryStore, settings: DiscoverySettings
) -> tuple[Funnel, list[Candidate]]:
    """Run the cached repositories through every free filter.

    Args:
        store: Discovery cache.
        settings: Thresholds to apply.

    Returns:
        The funnel and the candidates that pass every filter.
    """
    funnel, repositories = filter_probes(store, settings)
    summaries = store.results(SOURCES)
    failures = store.failures("sources")
    step = FunnelStep("sources")
    kept = []
    for item in repositories:
        key, commit = item.repository.key, item.commit
        sources = current_summary(summaries.get(key), commit, settings)
        if sources is None:
            step.leave_unfinished(
                key, failure_reason(failures.get(key), commit, "not-parsed", settings)
            )
        elif reason := sources_rejection(sources, settings):
            step.rejected[reason] += 1
        else:
            kept.append(Candidate(item.repository, item.probe, sources))
    step.remaining = len(kept)
    funnel.steps.append(step)
    return funnel, kept


@dataclass(frozen=True)
class DeclarationVolume:
    """The declarations of a set of repositories.

    Attributes:
        repositories: Number of repositories.
        authored: Declarations written in source.
        declarations: Declarations that source extraction would store.
        declarations_capped: The same with at most ``cap`` per repository.
        cap: Most declarations taken from one repository.
        over_cap: Repositories with more.
    """

    repositories: int
    authored: int
    declarations: int
    declarations_capped: int
    cap: int
    over_cap: int


def declaration_volume(candidates: list[Candidate], cap: int) -> DeclarationVolume:
    """Sum the declarations of the candidates, with and without a cap."""
    summaries = [candidate.sources.declarations for candidate in candidates]
    return DeclarationVolume(
        repositories=len(summaries),
        authored=sum(summary.authored for summary in summaries),
        declarations=sum(summary.indexed for summary in summaries),
        declarations_capped=sum(min(summary.indexed, cap) for summary in summaries),
        cap=cap,
        over_cap=sum(summary.indexed > cap for summary in summaries),
    )
