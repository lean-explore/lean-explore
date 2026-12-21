"""Settle what an earlier run left unfinished, before anything else is done.

What is left to do follows from the journal and from where the links are, not
from the step alone. As long as ``current`` names what it named before a
publication, the backend cannot have loaded the new version, which is then
deleted and tried again. Once the link has moved, the backend is asked: a
version it serves is published, and from any other it is made to go back.
"""

import logging
import shutil
from pathlib import Path

from lean_explore.extract.daily.publisher.checks import PublishError
from lean_explore.extract.daily.publisher.health import wait_for_version
from lean_explore.extract.daily.publisher.journal import (
    JOURNAL_NAME,
    Change,
    Publication,
    clear_journal,
    forget_attempts,
    read_journal,
    write_journal,
)
from lean_explore.extract.daily.publisher.switching import carry_out, go_back
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    STAGING_DIRECTORY,
    current_version,
    delete_version,
    finish_deletions,
    list_versions,
    version_directory,
)

logger = logging.getLogger(__name__)


def links_untouched(settings: PublishSettings, publication: Publication) -> bool:
    """Tell whether a publication ended before it moved the ``current`` link."""
    live = current_version(settings.index_root)
    return publication.step != "linked" and live == publication.before


def clear_unlinked(settings: PublishSettings) -> None:
    """Delete what a publication made that never moved the ``current`` link.

    A journal that says anything else is left as it is.
    """
    root = settings.index_root
    entry = read_journal(root)
    if isinstance(entry, Publication) and links_untouched(settings, entry):
        delete_version(root, entry.version)
        clear_journal(root)
        logger.warning("Undid a publication of %s at %s", entry.version, entry.step)
    shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)


def _serves(settings: PublishSettings, version: str) -> bool:
    """Wait for the backend to serve any version; tell whether it is this one."""
    if not settings.can_verify:
        return False
    try:
        timeout = settings.health_timeout_seconds
        return wait_for_version(settings, None, timeout) == version
    except PublishError as error:
        logger.error("The backend cannot say what it serves: %s", error)
        return False


def is_adoption(root: Path, change: Change) -> bool:
    """Tell whether a change is an adoption that is not finished."""
    if change.switch or change.previous or change.discard:
        return False
    return set(list_versions(root)) <= {change.target}


def _settle_change(settings: PublishSettings, change: Change) -> str | None:
    """Carry out a change that was interrupted.

    Raises:
        PublishError: If the backend did not follow, or an adoption was
            interrupted that only a person can repeat; or, final, once it has
            and a version was given up, which a person is told.
    """
    root = settings.index_root
    if not version_directory(root, change.target).is_dir():
        if is_adoption(root, change):
            # Without it a received version would become the first, with
            # nothing to go back to.
            raise PublishError(
                f"An adoption ended before {change.target} was in place. Run adopt "
                f"again, or delete {root / JOURNAL_NAME} to publish without it",
                condition="adoption",
            )
        clear_journal(root)
        return None
    followed = carry_out(settings, change)
    done = f"{change.reason}. {change.target} is live, {followed.account}"
    if change.discard is not None:
        raise PublishError(done, final=True)
    return done


def _settle_publication(
    settings: PublishSettings, publication: Publication
) -> str | None:
    """Finish a publication whose links have moved, or go back from it."""
    root, version = settings.index_root, publication.version
    live, before = current_version(root), publication.before
    if live == version and before is None:
        clear_journal(root)
        return (
            f"Version {version}, the first, is live, but its publication was "
            f"interrupted: make sure that the backend runs on {root}/current"
        )
    if live == version and before and _serves(settings, version):
        # Switched once more, in case the first switch ended half way. A version
        # that was served is not given up if that fails.
        reason = f"The interrupted publication of {version} was finished"
        change = Change(version, before, reason)
        write_journal(root, change)
        forget_attempts(root)
        return _settle_change(settings, change)
    # A link that somebody else has moved since is followed, not moved back.
    target = before if live == version else live or before
    if target is None:
        clear_journal(root)
        return f"A publication of {version} was interrupted, and nothing is live"
    reason = f"A publication of {version} was interrupted after the links moved"
    raise go_back(settings, publication, target, reason)


def reconcile(settings: PublishSettings) -> str | None:
    """Settle what an earlier run did not finish.

    Returns:
        What was finished, for a person, or None if nothing was, or only a
        publication was undone that the backend knows nothing of.

    Raises:
        PublishError: Final if a version was given up, which is marked as
            failed; otherwise if the backend did not follow the links, which
            the next run tries again.
    """
    finish_deletions(settings.index_root)
    clear_unlinked(settings)
    entry = read_journal(settings.index_root)
    if entry is None:
        return None
    if isinstance(entry, Change):
        note = _settle_change(settings, entry)
    else:
        note = _settle_publication(settings, entry)
    if note:
        logger.warning("%s", note)
    return note
