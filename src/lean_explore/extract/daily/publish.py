"""Publish a received version on the serving server: embed, index, switch.

One run looks at the incoming directory, where each received version has a
directory of its name. If the newest complete one is not yet published, the
run copies it into ``staging``, checks every file against the manifest and
the database against the live version, reuses the embedding of every
description the live version embedded with the same model, embeds the rest,
builds the search indices, loads them as the backend does, and makes the
version live (see ``switching``).

A journal records how far a publication got (see ``journal``). A run that
finds one left by a run that died undoes it first. Every attempt on a
version is counted; a version that fails for good, or too often, is marked
and left alone until a person runs ``publish --retry``, and a person is told
once.
"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract.daily.checks import (
    DATABASE_NAME,
    PublishError,
    check_indices,
    check_received,
)
from lean_explore.extract.daily.journal import (
    Journal,
    advance,
    clear_journal,
    count_attempt,
    failure_marker,
    forget_attempts,
    manifest_key,
    mark_failed,
    read_journal,
)
from lean_explore.extract.daily.manifest import (
    MANIFEST_NAME,
    Manifest,
    read_manifest,
    verify_files,
    write_manifest,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.staging import (
    EMBEDDING_DETAIL,
    carry_forward,
    embed_and_index,
    stage_received,
)
from lean_explore.extract.daily.switching import (
    PublishOptions,
    go_back,
    go_live,
    probe_before_switch,
)
from lean_explore.extract.daily.versions import (
    STAGING_DIRECTORY,
    VERSION_PATTERN,
    Switch,
    current_version,
    looks_like_index_root,
    previous_version,
    prune,
    version_directory,
    withdraw,
)
from lean_explore.extract.lock import run_lock

logger = logging.getLogger(__name__)

__all__ = ["PublishError", "PublishOptions", "PublishResult", "run_publish"]


@dataclass
class PublishResult:
    """What a publish run did.

    Attributes:
        status: ``nothing`` or ``published``.
        version: The version received, if any.
        switch: The switch made, if any.
        counts: Counts recorded in the published manifest.
    """

    status: str
    version: str | None = None
    switch: Switch | None = None
    counts: dict[str, int] | None = None


def received_versions(incoming: Path) -> list[Path]:
    """Return the complete received versions, oldest first.

    A version is complete when its directory has a manifest, which the
    build server sends last.
    """
    if not incoming.is_dir():
        return []
    return sorted(
        entry
        for entry in incoming.iterdir()
        if VERSION_PATTERN.fullmatch(entry.name)
        and entry.is_dir()
        and not entry.is_symlink()
        and (entry / MANIFEST_NAME).is_file()
    )


def reconcile(settings: PublishSettings, options: PublishOptions) -> None:
    """Undo a publication that an earlier run did not finish.

    Raises:
        PublishError: If that run had moved the links, and so perhaps
            restarted the backend on the version. The version is marked as
            failed and the error, which is final, says where things stand.
    """
    root = settings.index_root
    journal = read_journal(root)
    if journal is None:
        shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
        return
    if journal.reached("healthy"):
        clear_journal(root)
        return
    version, step = journal.version, journal.step
    told = journal.reached("linked") or current_version(root) == version
    if not told:
        withdraw(root, version, journal.before, journal.previous)
        shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
        clear_journal(root)
        logger.warning("Undid a publication of %s interrupted at %s", version, step)
        return
    outcome = go_back(settings, options, journal)
    reason = f"A publication of {version} was interrupted at step {step}. {outcome}"
    mark_failed(root, version, reason)
    raise PublishError(reason, final=True)


def _read_received(root: Path, received: Path) -> Manifest | None:
    """Read a received manifest; one that cannot be read is reported once.

    Raises:
        PublishError: The first time a malformed manifest is seen. It is
            marked by its content, and later runs return None for it.
    """
    try:
        manifest = read_manifest(received)
        if manifest.version != received.name:
            raise ValueError(
                f"it names version {manifest.version} in directory {received.name}"
            )
        return manifest
    except (ValueError, OSError) as error:
        key = manifest_key(received / MANIFEST_NAME)
        if failure_marker(root, key).exists():
            logger.info("Leaving the malformed manifest in %s alone", received)
            return None
        reason = f"The manifest in {received} cannot be used: {error}"
        mark_failed(root, key, reason)
        raise PublishError(reason, final=True) from error


def _wanted(root: Path, manifest: Manifest, retry: bool) -> bool:
    """Tell whether a received version still needs publishing."""
    version = manifest.version
    if version_directory(root, version).exists():
        return False
    live = current_version(root)
    if live is not None and version < live:
        logger.info("Received version %s is older than the live %s", version, live)
        return False
    marker = failure_marker(root, version)
    if marker.exists() and not retry:
        logger.info("Version %s failed before; publish --retry to try again", version)
        return False
    if marker.exists():
        marker.unlink()
        forget_attempts(root)
    return True


async def _publish_received(
    settings: PublishSettings,
    options: PublishOptions,
    received: Path,
    manifest: Manifest,
) -> PublishResult:
    """Stage, verify, embed, index and switch to one received version."""
    root = settings.index_root
    before = current_version(root)
    journal = Journal(manifest.version, before, previous_version(root))
    journal = advance(root, journal, "intent")
    probe_before_switch(settings, options)
    live = None if before is None else version_directory(root, before)
    # The staged copy is what gets verified, so a transfer that starts while
    # it is being copied makes the checksums fail instead of mixing versions.
    staging = stage_received(received, root, manifest)
    problems = verify_files(staging, manifest)
    if problems:
        raise PublishError(
            f"Version {manifest.version} is damaged: {'; '.join(problems)}"
        )
    live_database = None if live is None else live / DATABASE_NAME
    check_received(
        staging, manifest, live_database, settings.max_shrink_fraction, options.force
    )
    carry_forward(staging, live, settings.carry_forward)
    journal = advance(root, journal, "staged")
    manifest.details[EMBEDDING_DETAIL] = await embed_and_index(staging, settings, live)
    manifest.counts.update(check_indices(staging, settings.require_embedding_view))
    manifest.stage = "published"
    write_manifest(staging, manifest)
    journal = advance(root, journal, "indexed")
    switch = go_live(settings, options, staging, journal)
    clear_journal(root)
    shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
    forget_attempts(root)
    return PublishResult("published", manifest.version, switch, manifest.counts)


def _clean_up(settings: PublishSettings, published: str) -> None:
    """Delete old versions and the received copies that are no longer needed.

    A failure here is logged: the version is live and healthy, and what is
    left behind is deleted by a later run.
    """
    try:
        prune(settings.index_root, settings.keep_versions)
        for received in received_versions(settings.incoming):
            if received.name < published:
                shutil.rmtree(received)
    except OSError as error:
        logger.error("Could not delete old versions: %s", error)


def _give_up(root: Path, version: str, reason: str, cause: Exception | None) -> None:
    """Mark a version as failed and raise the final error for it."""
    mark_failed(root, version, reason)
    raise PublishError(reason, final=True) from cause


async def _attempt(
    settings: PublishSettings,
    options: PublishOptions,
    received: Path,
    manifest: Manifest,
) -> PublishResult:
    """Count an attempt on a version and make it; mark the version when done for.

    Raises:
        PublishError: Final if the version is now marked as failed.
    """
    root, version, limit = settings.index_root, manifest.version, settings.max_attempts
    made = count_attempt(root, version)
    if made > limit:
        reason = (
            f"Version {version} was not published in {limit} attempts, each of "
            "which ended without a result (killed, out of memory or timed out?)"
        )
        _give_up(root, version, reason, None)
    try:
        return await _publish_received(settings, options, received, manifest)
    except Exception as error:
        journal = read_journal(root)
        if journal is not None:
            # Whatever the failed attempt left in place is taken back; after
            # a failed switch that is already done and the journal is gone.
            withdraw(root, version, journal.before, journal.previous)
            clear_journal(root)
        shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
        if getattr(error, "final", False) or made >= limit:
            _give_up(root, version, f"{error} (attempt {made} of {limit})", error)
        raise PublishError(
            f"Attempt {made} of {limit} on version {version} failed and will "
            f"be repeated: {error}"
        ) from error


async def run_publish(
    settings: PublishSettings, options: PublishOptions
) -> PublishResult:
    """Run the publish stage once.

    Args:
        settings: Publish settings.
        options: Run options.

    Returns:
        What the run did.

    Raises:
        ExtractionBusyError: If another publish run is in progress.
        PublishError: If a version could not be published. With ``final``
            set, the version is marked as failed and later runs leave it
            alone; otherwise the next run tries again.
    """
    root = settings.index_root
    with run_lock(root, "index publish"):
        if looks_like_index_root(settings.incoming):
            raise PublishError(
                f"{settings.incoming} holds published versions; it cannot be "
                "the incoming directory",
                final=True,
            )
        reconcile(settings, options)
        received = received_versions(settings.incoming)
        if not received:
            return PublishResult("nothing")
        manifest = _read_received(root, received[-1])
        if manifest is None or not _wanted(root, manifest, options.retry):
            return PublishResult("nothing")
        result = await _attempt(settings, options, received[-1], manifest)
        _clean_up(settings, manifest.version)
        return result
