"""Publish a received version on the serving server: embed, index, switch.

A run that finds something an earlier one left unfinished settles it (see
``recovery``). It otherwise looks at the incoming directory. If the newest
complete version there is not yet published, the run copies it into
``staging``, checks every file against the manifest and the database against
the live version, reuses the embedding of every description the live version
embedded with the same model, embeds the rest, builds the search indices,
loads them as the backend does, and makes the version live (see
``switching``).

Every attempt on a version is counted; a version that fails for good, or too
often, is marked and left alone until a person runs ``publish --retry``. A
condition that is not the version's fault, such as a backend that is down,
costs it no attempt.
"""

import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lean_explore.extract.daily.publisher.checks import (
    PublishError,
    check_indices,
    check_received,
)
from lean_explore.extract.daily.publisher.incoming import (
    check_free_space,
    delete_superseded,
    is_future,
    read_received,
    received_versions,
)
from lean_explore.extract.daily.publisher.journal import (
    Publication,
    advance,
    clear_journal,
    count_attempt,
    failure_marker,
    forget_attempts,
    mark_failed,
    read_journal,
)
from lean_explore.extract.daily.publisher.recovery import clear_unlinked, reconcile
from lean_explore.extract.daily.publisher.staging import (
    EMBEDDING_DETAIL,
    carry_forward,
    embed_and_index,
    stage_received,
)
from lean_explore.extract.daily.publisher.switching import (
    Followed,
    PublishOptions,
    check_live,
    go_live,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    DATABASE_NAME,
    STAGING_DIRECTORY,
    Manifest,
    current_version,
    delete_version,
    list_versions,
    looks_like_index_root,
    previous_version,
    prune,
    verify_files,
    version_directory,
    version_time,
    write_manifest,
)
from lean_explore.extract.lock import run_lock

logger = logging.getLogger(__name__)


@dataclass
class PublishResult:
    """What a publish run did.

    Attributes:
        status: ``nothing``, ``published``, or ``recovered`` when the run
            only finished what an earlier one had begun.
        version: The version published, if any.
        before: The version that was live before it, if any.
        counts: Counts recorded in the published manifest.
        notes: What else a person should know.
    """

    status: str
    version: str | None = None
    before: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def check_fresh(settings: PublishSettings, now: datetime | None = None) -> None:
    """Fail when no version has gone live for longer than the settings allow.

    A run that finds nothing to publish cannot tell why. When that goes on
    for days, the build server is off or sends somewhere else, or a version
    dated in the future makes every other one look old.

    Raises:
        PublishError: If the live version is too old, dated in the future or
            missing.
    """
    limit, now = settings.max_live_age_days, now or datetime.now(timezone.utc)
    if limit is None:
        return
    live = current_version(settings.index_root)
    if live is None:
        problem = "No version is live and none was received"
    elif is_future(live, now):
        problem = (
            f"The live version {live} is dated in the future, so every version "
            "received until then counts as older"
        )
    elif now - version_time(live) > timedelta(days=limit):
        age = (now - version_time(live)).days
        problem = (
            f"The live version {live} is {age} days old, more than {limit}, and "
            "nothing newer can be published: check the build server, the "
            "destination it sends to and the versions marked in failed"
        )
    else:
        return
    raise PublishError(problem, condition="stale")


def _wanted(root: Path, manifest: Manifest, options: PublishOptions) -> bool:
    """Tell whether a received version still needs publishing."""
    version, live = manifest.version, current_version(root)
    marker = failure_marker(root, version)
    if live is not None and version <= live:
        if version != live:
            logger.info("Received version %s is older than the live one", version)
        return False
    if marker.exists():
        if options.retry or options.force:
            return True
        logger.info("Version %s failed; publish --retry to try again", version)
        return False
    return not version_directory(root, version).exists()


def _forget_failure(settings: PublishSettings, version: str) -> None:
    """Make room to publish a version that failed before, if it did.

    The backend was just seen to serve the live version, so a copy that was
    kept because it might be in use can be deleted.

    Raises:
        PublishError: If there is such a copy and the backend cannot say
            what it serves.
    """
    root = settings.index_root
    if version_directory(root, version).exists():
        if not settings.can_verify:
            raise PublishError(
                f"{version_directory(root, version)} may still be in use; restart "
                "the backend and delete it by hand",
                condition="kept",
            )
        delete_version(root, version)
    marker = failure_marker(root, version)
    if marker.exists():
        marker.unlink()
        forget_attempts(root)


async def _complete(
    settings: PublishSettings,
    options: PublishOptions,
    received: Path,
    manifest: Manifest,
    publication: Publication,
) -> tuple[Path, Publication]:
    """Stage, verify, embed and index a received version."""
    root, before = settings.index_root, publication.before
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
    publication = advance(root, publication, "staged")
    manifest.details[EMBEDDING_DETAIL] = await embed_and_index(staging, settings, live)
    manifest.counts.update(check_indices(staging, settings.require_embedding_view))
    manifest.stage = "published"
    write_manifest(staging, manifest)
    return staging, advance(root, publication, "indexed")


def _clean_up(settings: PublishSettings, followed: Followed) -> str | None:
    """Clear the journal and delete the versions that are no longer needed.

    Versions are deleted only when the backend is known to serve the live
    one. The version is live, so a failure here is logged and what is left
    is dealt with by a later run.

    Returns:
        What a person should know, if anything.
    """
    root = settings.index_root
    try:
        clear_journal(root)
        shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
        forget_attempts(root)
        if followed.verified:
            linked = {current_version(root), previous_version(root)}
            for version in list_versions(root):
                if version not in linked and failure_marker(root, version).exists():
                    delete_version(root, version)
            prune(root, settings.keep_versions)
    except OSError as error:
        logger.error("Could not clean up: %s", error)
    kept = len(list_versions(root))
    if followed.verified or kept <= settings.keep_versions:
        return None
    return (
        f"{kept} versions are kept, as the backend cannot say which it reads; "
        "delete the old ones by hand"
    )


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
        mark_failed(root, version, reason)
        raise PublishError(reason, final=True)
    before = current_version(root)
    publication = Publication(version, before, previous_version(root))
    try:
        publication = advance(root, publication, "intent")
        staging, publication = await _complete(
            settings, options, received, manifest, publication
        )
        followed = go_live(settings, options, staging, publication)
    except Exception as error:
        raise _failure(settings, version, made, error) from error
    kept = _clean_up(settings, followed)
    notes = [] if followed.verified else [f"{version} is live, {followed.account}"]
    notes += [kept] if kept else []
    return PublishResult("published", version, before, manifest.counts, notes)


def _failure(
    settings: PublishSettings, version: str, made: int, error: Exception
) -> PublishError:
    """Undo what a failed attempt left, and return the error to raise for it."""
    root, limit = settings.index_root, settings.max_attempts
    clear_unlinked(settings)
    condition = getattr(error, "condition", None)
    if condition:
        forget_attempts(root)
        return PublishError(str(error), condition=condition)
    if isinstance(read_journal(root), Publication):
        return PublishError(
            f"Publishing {version} stopped after the links moved: {error}. The "
            "next run settles it",
            condition="unsettled",
        )
    if getattr(error, "final", False) or made >= limit:
        reason = f"{error} (attempt {made} of {limit})"
        mark_failed(root, version, reason)
        return PublishError(reason, final=True)
    return PublishError(
        f"Attempt {made} of {limit} on version {version} failed and will be "
        f"repeated: {error}"
    )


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
            alone. With a ``condition``, something other than the version
            needs a person, and every run fails until it is put right.
            Otherwise the next run tries again.
    """
    root, now = settings.index_root, options.now or datetime.now(timezone.utc)
    with run_lock(root, "index publish"):
        if looks_like_index_root(settings.incoming):
            raise PublishError(
                f"{settings.incoming} holds published versions; it cannot be "
                "the incoming directory",
                condition="incoming",
            )
        delete_superseded(settings.incoming, now)
        settled = reconcile(settings)
        if settled:
            version = current_version(root)
            return PublishResult("recovered", version, notes=[settled])
        received = received_versions(settings.incoming)
        usable = [entry for entry in received if not is_future(entry.name, now)]
        manifest = read_received(root, usable[-1]) if usable else None
        if manifest is None or not _wanted(root, manifest, options):
            if len(usable) < len(received):
                raise PublishError(
                    f"{received[-1]} is dated in the future and is not published: "
                    "check the build server's clock, then delete it",
                    condition="future",
                )
            return PublishResult("nothing")
        check_live(settings)
        _forget_failure(settings, manifest.version)
        check_free_space(settings, usable[-1])
        return await _attempt(settings, options, usable[-1], manifest)
