"""Build a new index version on the build server.

The build run keeps one working database and brings it up to date the way
``python -m lean_explore.extract --run-doc-gen4 --update --informalize``
does, by calling the same steps: fetch every package's sources, update the
declarations in place, and describe the declarations that have no
description. It adds what a scheduled run needs around them:

- a lock, so that two runs never overlap;
- a limit on how many declarations one run may send to the model, checked
  before the first request;
- a version: a consistent copy of the database in a directory named after
  the time, with a manifest of what it was made from and of its files;
- sending the version to the serving server, and sending it again in the
  next run if that failed;
- deleting the oldest versions.

A run that finds every package at the commit of the last version, and no
description that the last version lacks, makes no version.
"""

import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from lean_explore.extract.daily.manifest import Manifest, write_manifest
from lean_explore.extract.daily.settings import BuildSettings
from lean_explore.extract.daily.snapshot import (
    compare_databases,
    database_counts,
    snapshot_database,
)
from lean_explore.extract.daily.state import BuildState, load_state, save_state
from lean_explore.extract.daily.transfer import send_version
from lean_explore.extract.daily.versions import VERSION_PATTERN, new_version_name
from lean_explore.extract.informalize.pipeline import informalize_declarations
from lean_explore.extract.lock import extraction_lock, run_lock, sources_lock
from lean_explore.extract.packages.registry import PACKAGE_REGISTRY
from lean_explore.extract.packages.registry_file import (
    RegistryPackage,
    install_registry_files,
)
from lean_explore.extract.packages.workspace import get_extraction_order
from lean_explore.extract.resolve import database_url_for, require_openrouter_key
from lean_explore.extract.source.fetch import fetch_package_sources
from lean_explore.extract.update import UpdateSummary, update_declarations
from lean_explore.extract.versions import PROMPT_KEY, current_versions
from lean_explore.models import create_schema
from lean_explore.util.text_generation import TextGenerator

logger = logging.getLogger(__name__)

DATABASE_NAME = "lean_explore.db"
"""File name of the working database and of a version's database."""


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
        generator: Model to send requests to in place of the configured one.
        now: Time the build starts, for the version name.
    """

    force: bool = False
    generator: TextGenerator | None = None
    now: datetime | None = None


@dataclass
class BuildResult:
    """What a build run did.

    Attributes:
        status: ``unchanged`` or ``built``.
        version: The version built, or the last one when nothing changed.
        directory: Where the built version is.
        counts: The counts recorded in its manifest.
    """

    status: str
    version: str | None = None
    directory: Path | None = None
    counts: dict[str, int] = field(default_factory=dict)


async def _refresh_declarations(engine: AsyncEngine, lean_root: Path) -> UpdateSummary:
    """Fetch every package's sources and update the declarations to match.

    The sources are held from the first fetch to the end of the update, so
    that what is parsed is what was fetched.
    """
    with sources_lock(lean_root):
        for name in get_extraction_order():
            fetch_package_sources(PACKAGE_REGISTRY[name], lean_root)
        return await update_declarations(engine, lean_root)


async def _describe(
    engine: AsyncEngine, settings: BuildSettings, generator: TextGenerator | None
) -> None:
    """Describe the declarations that have no description, within the limit."""
    informalize = settings.informalize
    await informalize_declarations(
        engine,
        provider=informalize.provider,
        model=informalize.resolved_model,
        reasoning_effort=informalize.reasoning_effort,
        group_size=informalize.group_size,
        max_concurrent=informalize.max_concurrent,
        generator=generator,
        max_generated=informalize.max_generated,
    )


async def bring_up_to_date(
    settings: BuildSettings, layout: WorkLayout, options: BuildOptions
) -> dict[str, str]:
    """Fetch, update and describe the working database.

    Args:
        settings: Build settings.
        layout: Paths of the work directory.
        options: Run options.

    Returns:
        What each package was read as and the prompt version, as recorded
        by the update.

    Raises:
        InformalizationBudgetError: If more declarations need a description
            than the settings allow. The declarations are up to date by
            then, and nothing was sent to the model.
    """
    layout.extraction.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(database_url_for(layout.extraction))
    try:
        with extraction_lock(layout.extraction, exclusive=True):
            async with engine.begin() as connection:
                await connection.run_sync(create_schema)
            await _refresh_declarations(engine, layout.lean_root)
            if settings.informalize.enabled:
                await _describe(engine, settings, options.generator)
    finally:
        await engine.dispose()
    return current_versions(layout.lean_root)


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


def _make_version(
    settings: BuildSettings,
    options: BuildOptions,
    packages: Sequence[RegistryPackage],
    sources: dict[str, str],
    state: BuildState,
) -> BuildResult:
    """Make a version of the working database unless it would change nothing."""
    layout = WorkLayout(settings.work_directory)
    database = layout.extraction / DATABASE_NAME
    changes = compare_databases(database, layout.database(state.version))
    unchanged = state.sources == sources and not any(changes.values())
    if state.version is not None and unchanged and not options.force:
        logger.info("Nothing changed since version %s", state.version)
        return BuildResult("unchanged", state.version)
    version = new_version_name(options.now)
    counts = {**database_counts(database), **changes}
    manifest = Manifest(
        version=version,
        previous_version=state.version,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        packages=_manifest_packages(packages, sources),
        counts=counts,
        details={"prompt_version": sources.get(PROMPT_KEY)},
    )
    directory = write_version(layout, version, manifest)
    save_state(
        layout.state_file, replace(state, version=version, sources=dict(sources))
    )
    prune_builds(layout, settings.keep_builds)
    logger.info("Built version %s: %s", version, counts)
    return BuildResult("built", version, directory, counts)


async def run_build(settings: BuildSettings, options: BuildOptions) -> BuildResult:
    """Run the build stage once.

    Args:
        settings: Build settings.
        options: Run options.

    Returns:
        What the run did.

    Raises:
        ExtractionBusyError: If another build run is in progress.
        RegistryError: If a registry file is malformed.
        InformalizationBudgetError: If more declarations need a description
            than the settings allow; nothing is sent to the model and no
            version is made.
        subprocess.CalledProcessError: If the version was built and could
            not be sent; the next run sends it again.
    """
    layout = WorkLayout(settings.work_directory)
    informalize = settings.informalize
    with run_lock(layout.root, "index build"):
        packages = install_registry_files(settings.registries, settings.allow_file_urls)
        if informalize.enabled and options.generator is None:
            if informalize.provider == "openrouter":
                require_openrouter_key()
        sources = await bring_up_to_date(settings, layout, options)
        state = load_state(layout.state_file)
        result = _make_version(settings, options, packages, sources, state)
        send_pending(settings)
        return result
