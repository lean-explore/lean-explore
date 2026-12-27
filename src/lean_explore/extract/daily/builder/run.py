"""Build a new index version on the build server.

The build run keeps one working database and brings it up to date the way
``python -m lean_explore.extract --run-doc-gen4 --update --informalize``
does, by calling the same steps: fetch every package's sources, update the
declarations in place, and describe the declarations that have no
description. It adds what a scheduled run needs around them:

- a lock, so that two runs never overlap;
- limits on how many declarations one run, and the runs of the last days,
  may send to the model, checked before the first request and before any
  description is cleared (see ``describing``);
- holding back a version in which too many declarations lack a description;
- a version: a consistent copy of the database in a directory named after
  the time, with a manifest of what it was made from and of its files;
- sending the version to the serving server, and sending it again in the
  next run if that failed;
- deleting the oldest versions.

A run that finds every package at the commit of the last version, and no
description that the last version lacks, makes no version. A version is
named after the time its run started.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from lean_explore.extract.daily.builder.assembly import (
    WorkLayout,
    manifest_packages,
    prune_builds,
    write_version,
)
from lean_explore.extract.daily.builder.describing import (
    Described,
    describe,
    limit_check,
    prepare_records,
    reset_attempts,
)
from lean_explore.extract.daily.builder.state import (
    load_state,
    save_state,
)
from lean_explore.extract.daily.builder.transfer import send_version
from lean_explore.extract.daily.settings import BuildSettings
from lean_explore.extract.daily.versions import (
    DATABASE_NAME,
    Counts,
    Details,
    Manifest,
    describe_database,
    new_version_name,
)
from lean_explore.extract.lock import extraction_lock, run_lock, sources_lock
from lean_explore.extract.packages.registry import (
    PACKAGE_REGISTRY,
    UNREAD_REGISTRY_FILES,
)
from lean_explore.extract.packages.registry_entry import RegistryPackage
from lean_explore.extract.packages.registry_file import install_registry_files
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.prune import Prune
from lean_explore.extract.resolve import database_url_for, require_openrouter_key
from lean_explore.extract.source.fetch import fetch_sources
from lean_explore.extract.update import update_declarations
from lean_explore.extract.versions import PROMPT_KEY, current_versions
from lean_explore.models import create_schema
from lean_explore.util.text_generation import TextGenerator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildOptions:
    """How one build run behaves.

    Attributes:
        force: Make a version even when nothing changed.
        allow_undescribed: Make a version however many declarations lack a
            description.
        retry_descriptions: Ask again for the descriptions that earlier runs
            asked for too often.
        generator: Model to send requests to in place of the configured one.
        now: Time the build starts, for the version name.
    """

    force: bool = False
    allow_undescribed: bool = False
    retry_descriptions: bool = False
    generator: TextGenerator | None = None
    now: datetime | None = None


@dataclass
class BuildResult:
    """What a build run did.

    Attributes:
        status: ``unchanged``, ``built`` or ``held``.
        version: The version built, or the last one when none was made.
        directory: Where the built version is.
        counts: The counts recorded in its manifest, or that would have been.
        note: Why a build was held.
        problems: What a person should look at whatever the status, by a name
            that stays the same from run to run.
    """

    status: str
    version: str | None = None
    directory: Path | None = None
    counts: Counts = field(default_factory=Counts)
    note: str | None = None
    problems: dict[str, str] = field(default_factory=dict)


@dataclass
class _Run:
    """What one run has found out so far, for the manifest.

    Attributes:
        started: When the run started; the version is named after it.
        described: What the description step did.
        not_fetched: Why each package that could not be fetched was not.
        left_out: Why each package that was fetched and not read was not.
        limited: Of which packages not every declaration was taken, and how
            many were left out.
    """

    started: datetime
    described: Described = Described()
    not_fetched: dict[str, str] = field(default_factory=dict)
    left_out: dict[str, str] = field(default_factory=dict)
    limited: dict[str, str] = field(default_factory=dict)

    def problems(self) -> dict[str, str]:
        """Say what a person should look at although the run went on, by name."""
        found = {
            f"fetch {name}": f"Package {name} could not be fetched and stays as it "
            f"was: {reason}"
            for name, reason in self.not_fetched.items()
        }
        for name, reason in self.left_out.items():
            found[f"left out {name}"] = (
                f"Package {name} was left out and keeps the declarations it "
                f"had: {reason}"
            )
        for name, reason in self.limited.items():
            found[f"limited {name}"] = f"Package {name} was not taken whole: {reason}"
        for path in UNREAD_REGISTRY_FILES:
            if Path(path).exists():
                found[f"registry {path}"] = (
                    f"Registry file {path} cannot be read in full"
                )
        if self.described.failure:
            found["descriptions"] = (
                f"The model did not describe everything: {self.described.failure}"
            )
        if self.described.rewrite_failure:
            found["long descriptions"] = (
                "Some long descriptions stay paragraphs, as rewriting them "
                f"stopped early: {self.described.rewrite_failure}"
            )
        return found


def _of_registered(reasons: dict[str, str]) -> dict[str, str]:
    """Leave out the packages that are no longer in the registry."""
    return {name: why for name, why in reasons.items() if name in PACKAGE_REGISTRY}


async def _refresh_declarations(
    engine: AsyncEngine, settings: BuildSettings, layout: WorkLayout, run: _Run
) -> None:
    """Fetch every package's sources and update the declarations to match.

    The sources are held from the first fetch to the end of the update, so
    that what is parsed is what was fetched. A package that cannot be
    fetched keeps the checkout it had. The update is refused, with nothing
    written, if it would leave more declarations to describe than the run
    may send, or clear a description that the run may not replace.
    """
    check = limit_check(settings.informalize, run.started.date())
    prune = Prune(
        settings.prune_removed,
        settings.prune_max_fraction,
        settings.prune_after_days,
    )
    with sources_lock(layout.lean_root):
        configurations = [PACKAGE_REGISTRY[name] for name in get_extraction_order()]
        report = fetch_sources(configurations, layout.lean_root)
        summary = await update_declarations(
            engine, layout.lean_root, prune=prune, before_commit=check
        )
    state = load_state(layout.state_file)
    if summary.parsed:
        state = replace(
            state, left_out=dict(summary.refused), limited=dict(summary.limited)
        )
        save_state(layout.state_file, state)
    # A run that parses nothing leaves these packages as the last parse did.
    run.not_fetched = dict(report.failed)
    run.left_out = _of_registered(state.left_out)
    run.limited = _of_registered(state.limited)


async def bring_up_to_date(
    settings: BuildSettings, layout: WorkLayout, options: BuildOptions, run: _Run
) -> None:
    """Fetch, update and describe the working database.

    Args:
        settings: Build settings.
        layout: Paths of the work directory.
        options: Run options.
        run: What the run has found out, which this adds to.

    Raises:
        InformalizationBudgetError: If more declarations need a description
            than the settings allow. Nothing was sent to the model, and the
            working database is as the last run left it.
        DescriptionsDisabledError: If the update would clear descriptions
            while the settings let none be made; it was not made.
    """
    engine = create_async_engine(database_url_for(layout.extraction))
    try:
        async with engine.begin() as connection:
            await connection.run_sync(create_schema)
        await prepare_records(engine)
        if options.retry_descriptions:
            await reset_attempts(engine)
        await _refresh_declarations(engine, settings, layout, run)
        if settings.informalize.enabled:
            run.described = await describe(
                engine, settings.informalize, run.started.date(), options.generator
            )
    finally:
        await engine.dispose()


def send_pending(settings: BuildSettings) -> None:
    """Send the last built version if the serving server does not have it yet.

    A transfer that failed is therefore retried by the next run, even when
    nothing else changed.

    Args:
        settings: Build settings.
    """
    transfer = settings.transfer
    layout = WorkLayout(settings.work_directory)
    state = load_state(layout.state_file)
    if not transfer.enabled or state.version in (None, state.sent_version):
        return
    directory = layout.builds / state.version
    send_version(directory, transfer.destination, transfer.ssh_command)
    save_state(layout.state_file, replace(state, sent_version=state.version))


def _held(
    settings: BuildSettings, options: BuildOptions, run: _Run, counts: Counts
) -> str | None:
    """Say why no version should be made of the working database, if so.

    A version is held when a larger share of its declarations lacks a
    description than the settings allow, as after a night on which the
    model did not answer, or while the settings let none be made.
    """
    informalize = settings.informalize
    total, lacking = counts["declarations"], counts["undescribed"]
    if options.allow_undescribed or not total:
        return None
    limit = informalize.max_undescribed_fraction
    if lacking <= total * limit:
        return None
    cause = "" if informalize.enabled else " Describing them is turned off."
    if run.described.failure:
        cause = f" The model: {run.described.failure}."
    return (
        f"No version was made: {lacking} of {total} declarations lack a "
        f"description ({lacking / total:.1%}; at most {limit:.1%} may).{cause} "
        f"The next run asks again for those asked fewer than "
        f"{informalize.max_attempts} times; build --allow-undescribed makes "
        "the version anyway"
    )


def _details(run: _Run, prompt_version: str | None) -> Details:
    """Return what the manifest says about the run beside its counts."""
    return {
        "prompt_version": prompt_version,
        "description_failure": run.described.failure,
        "not_fetched": run.not_fetched,
        "left_out": run.left_out,
        "limited": run.limited,
    }


def _make_version(
    settings: BuildSettings,
    options: BuildOptions,
    packages: Sequence[RegistryPackage],
    run: _Run,
) -> BuildResult:
    """Make a version of the working database unless it would change nothing.

    The caller holds the working database against other runs, so the counts
    and the copy are of one state.
    """
    layout = WorkLayout(settings.work_directory)
    state = load_state(layout.state_file)
    sources = current_versions(layout.lean_root)
    database = layout.extraction / DATABASE_NAME
    counts = describe_database(database, layout.database(state.version))
    counts["sent"] = run.described.sent
    counts["given_up"] = run.described.given_up
    counts["rewritten"] = run.described.rewritten
    changed = any(
        (
            counts["added"],
            counts["changed"],
            counts["removed"],
            counts["newly_described"],
        )
    )
    if state.version is not None and not options.force:
        if state.sources == sources and not changed:
            logger.info("Nothing changed since version %s", state.version)
            return BuildResult("unchanged", state.version)
    note = _held(settings, options, run, counts)
    if note is not None:
        return BuildResult("held", state.version, counts=counts, note=note)
    version = new_version_name(run.started)
    manifest = Manifest(
        version=version,
        previous_version=state.version,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        packages=manifest_packages(packages, sources, run.left_out),
        counts=counts,
        details=_details(run, sources.get(PROMPT_KEY)),
    )
    directory = write_version(layout, version, manifest)
    save_state(
        layout.state_file, replace(state, version=version, sources=dict(sources))
    )
    prune_builds(layout, settings.keep_builds)
    logger.info("Built version %s: %s", version, counts)
    return BuildResult("built", version, directory, counts)


async def _build_version(
    settings: BuildSettings,
    options: BuildOptions,
    packages: Sequence[RegistryPackage],
) -> BuildResult:
    """Bring the working database up to date and make a version of it."""
    layout = WorkLayout(settings.work_directory)
    run = _Run(options.now or datetime.now(timezone.utc))
    layout.extraction.mkdir(parents=True, exist_ok=True)
    with extraction_lock(layout.extraction, exclusive=True):
        await bring_up_to_date(settings, layout, options, run)
        result = _make_version(settings, options, packages, run)
    result.problems = run.problems()
    return result


async def run_build(settings: BuildSettings, options: BuildOptions) -> BuildResult:
    """Run the build stage once.

    Args:
        settings: Build settings.
        options: Run options.

    Returns:
        What the run did.

    Raises:
        ExtractionBusyError: If another build run is in progress.
        RegistryError: If the first registry file is malformed.
        RuntimeError: If no package could be fetched, or a curated one could
            not and has no whole checkout of an earlier run.
        UpdateRefusedError: If the checkout of a curated package cannot be
            trusted; the working database is as it was.
        InformalizationBudgetError: If more declarations need a description
            than the settings allow; nothing is sent to the model and no
            version is made.
        TransferError: If the destination is an index root of this machine.
        subprocess.CalledProcessError: If the version was built and could
            not be sent; the next run sends it again.
    """
    layout = WorkLayout(settings.work_directory)
    informalize = settings.informalize
    with run_lock(layout.root, "index build"):
        packages = install_registry_files(
            settings.registries,
            settings.allow_file_urls,
            settings.registry_allowed_hosts,
        )
        if informalize.enabled and options.generator is None:
            if informalize.provider == "openrouter":
                require_openrouter_key()
        result = await _build_version(settings, options, packages)
        send_pending(settings)
        return result
