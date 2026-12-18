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
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from lean_explore.extract.daily.describing import (
    Described,
    allowed_now,
    describe,
    exhausted,
    limit_check,
    reset_attempts,
)
from lean_explore.extract.daily.manifest import DATABASE_NAME, Manifest, write_manifest
from lean_explore.extract.daily.settings import BuildSettings
from lean_explore.extract.daily.snapshot import describe_database, snapshot_database
from lean_explore.extract.daily.state import (
    load_state,
    save_state,
    with_generated,
)
from lean_explore.extract.daily.transfer import send_version
from lean_explore.extract.daily.versions import VERSION_PATTERN, new_version_name
from lean_explore.extract.lock import extraction_lock, run_lock, sources_lock
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.registry_file import (
    RegistryPackage,
    install_registry_files,
)
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.prune import Prune
from lean_explore.extract.resolve import database_url_for, require_openrouter_key
from lean_explore.extract.source.fetch import FETCH_SETTINGS, fetch_sources
from lean_explore.extract.update import update_declarations
from lean_explore.extract.versions import PROMPT_KEY, current_versions
from lean_explore.models import create_schema
from lean_explore.util.text_generation import TextGenerator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkLayout:
    """Paths inside the build server's work directory.

    Attributes:
        root: The work directory, which also holds the run lock.
    """

    root: Path

    @property
    def lean_root(self) -> Path:
        """Clones, one per package, at ``<name>/source``."""
        return self.root / "lean"

    @property
    def extraction(self) -> Path:
        """Directory of the working database, which is updated in place."""
        return self.root / "extraction"

    @property
    def builds(self) -> Path:
        """Built versions, one directory each."""
        return self.root / "builds"

    @property
    def state_file(self) -> Path:
        """What the last completed build was made from."""
        return self.root / "state.json"

    def database(self, version: str | None) -> Path | None:
        """Return the database of a built version, if it is still kept."""
        if version is None:
            return None
        path = self.builds / version / DATABASE_NAME
        return path if path.is_file() else None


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
    """

    status: str
    version: str | None = None
    directory: Path | None = None
    counts: dict[str, int] = field(default_factory=dict)
    note: str | None = None


@dataclass
class _Run:
    """What one run has found out so far, for the manifest.

    Attributes:
        started: When the run started; the version is named after it.
        described: What the description step did.
        details: Packages that could not be fetched or were left out.
        generator: Model to send requests to in place of the configured one.
    """

    started: datetime
    described: Described = Described()
    details: dict[str, Any] = field(default_factory=dict)
    generator: TextGenerator | None = None


async def _refresh_declarations(
    engine: AsyncEngine, settings: BuildSettings, layout: WorkLayout, run: _Run
) -> None:
    """Fetch every package's sources and update the declarations to match.

    The sources are held from the first fetch to the end of the update, so
    that what is parsed is what was fetched. A package that cannot be
    fetched keeps the checkout it had. The update is refused, with nothing
    written, if it would leave more declarations to describe than the run
    may send.
    """
    informalize = settings.informalize
    check = None
    if informalize.enabled:
        today = run.started.date()
        allowed = allowed_now(informalize, load_state(layout.state_file), today)
        given_up = await exhausted(engine, informalize.max_attempts)
        check = limit_check(allowed, len(given_up))
    prune = Prune(settings.prune_removed, settings.prune_max_fraction)
    with sources_lock(layout.lean_root):
        configurations = [PACKAGE_REGISTRY[name] for name in get_extraction_order()]
        report = fetch_sources(configurations, layout.lean_root)
        summary = await update_declarations(
            engine, layout.lean_root, prune=prune, before_commit=check
        )
    run.details["not_fetched"] = dict(report.failed)
    run.details["left_out"] = dict(summary.refused)


async def _describe(
    engine: AsyncEngine, settings: BuildSettings, layout: WorkLayout, run: _Run
) -> Described:
    """Describe what lacks a description, counting what is sent in the state."""
    today = run.started.date()
    informalize = settings.informalize
    state = load_state(layout.state_file)

    def record_sent(count: int) -> None:
        kept = with_generated(state, today, count, informalize.window_days)
        save_state(layout.state_file, kept)

    allowed = allowed_now(informalize, state, today)
    return await describe(engine, informalize, allowed, run.generator, record_sent)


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
    """
    engine = create_async_engine(database_url_for(layout.extraction))
    try:
        async with engine.begin() as connection:
            await connection.run_sync(create_schema)
        if options.retry_descriptions:
            await reset_attempts(engine)
        await _refresh_declarations(engine, settings, layout, run)
        if settings.informalize.enabled:
            run.generator = options.generator
            run.described = await _describe(engine, settings, layout, run)
    finally:
        await engine.dispose()


def _manifest_packages(
    packages: Sequence[RegistryPackage], sources: dict[str, str]
) -> list[dict[str, str]]:
    """Describe each package of a version: where it is and what was read."""
    registered = {package.name: package for package in packages}
    described = []
    for name, configuration in PACKAGE_REGISTRY.items():
        entry = {"name": name, "repo": configuration.git_url}
        if name in sources:
            entry["commit"] = sources[name].split()[0]
        if name in registered:
            entry["ref"] = registered[name].ref
            entry["licence"] = registered[name].licence
        described.append(entry)
    return described


def write_version(
    layout: WorkLayout,
    version: str,
    manifest: Manifest,
) -> Path:
    """Copy the working database into a new version directory.

    The version is made under a hidden name and renamed when its manifest
    is written, so a directory with a version's name is complete.

    Args:
        layout: Paths of the work directory.
        version: Name of the version.
        manifest: Its manifest, without the files.

    Returns:
        The version's directory.
    """
    partial = layout.builds / f".{version}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    snapshot_database(layout.extraction / DATABASE_NAME, partial / DATABASE_NAME)
    write_manifest(partial, manifest)
    final = layout.builds / version
    partial.rename(final)
    return final


def prune_builds(layout: WorkLayout, keep: int) -> list[str]:
    """Delete the oldest built versions beyond the newest ``keep``.

    Args:
        layout: Paths of the work directory.
        keep: How many of the newest versions to keep, at least one.

    Returns:
        The versions deleted. Directories of versions that were never
        completed are deleted too.
    """
    for leftover in layout.builds.glob(".*.partial"):
        shutil.rmtree(leftover)
    kept = sorted(
        path.name
        for path in layout.builds.iterdir()
        if path.is_dir() and VERSION_PATTERN.fullmatch(path.name)
    )
    removed = kept[: max(len(kept) - max(keep, 1), 0)]
    for version in removed:
        shutil.rmtree(layout.builds / version)
        logger.info("Deleted old build %s", version)
    return removed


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
    settings: BuildSettings, options: BuildOptions, run: _Run, counts: dict[str, int]
) -> str | None:
    """Say why no version should be made of the working database, if so.

    A version is held when a larger share of its declarations lacks a
    description than the settings allow, as after a night on which the
    model did not answer.
    """
    informalize = settings.informalize
    total, lacking = counts["declarations"], counts["undescribed"]
    if not informalize.enabled or options.allow_undescribed or not total:
        return None
    limit = informalize.max_undescribed_fraction
    if lacking <= total * limit:
        return None
    cause = f" The model: {run.described.failure}." if run.described.failure else ""
    return (
        f"No version was made: {lacking} of {total} declarations lack a "
        f"description ({lacking / total:.1%}; at most {limit:.1%} may).{cause} "
        f"The next run asks again for those asked fewer than "
        f"{informalize.max_attempts} times; build --allow-undescribed makes "
        "the version anyway"
    )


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
    changed = any(
        counts[key] for key in ("added", "changed", "removed", "newly_described")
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
        packages=_manifest_packages(packages, sources),
        counts=counts,
        details={"prompt_version": sources.get(PROMPT_KEY), **run.details},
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
        return _make_version(settings, options, packages, run)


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
        InformalizationBudgetError: If more declarations need a description
            than the settings allow; nothing is sent to the model and no
            version is made.
        TransferError: If the destination is an index root of this machine.
        subprocess.CalledProcessError: If the version was built and could
            not be sent; the next run sends it again.
    """
    layout = WorkLayout(settings.work_directory)
    informalize = settings.informalize
    file_urls = FETCH_SETTINGS.allow_file_urls
    with run_lock(layout.root, "index build"):
        FETCH_SETTINGS.allow_file_urls = settings.allow_file_urls
        try:
            packages = install_registry_files(
                settings.registries,
                settings.allow_file_urls,
                settings.registry_allowed_hosts,
            )
            if informalize.enabled and options.generator is None:
                if informalize.provider == "openrouter":
                    require_openrouter_key()
            result = await _build_version(settings, options, packages)
        finally:
            FETCH_SETTINGS.allow_file_urls = file_urls
        send_pending(settings)
        return result
