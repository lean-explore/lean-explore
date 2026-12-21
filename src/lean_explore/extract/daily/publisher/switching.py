"""Make a version live and the backend follow, or go back to the one before.

Everything that changes the live version does it in one order: write down in
the journal what is wanted, set the links, run the switch command, wait until
the backend serves the version, and only then delete what it no longer reads.
Until the backend is known to serve another version, a version it may be
reading stays where it is.
"""

import logging
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from lean_explore.extract.daily.notify import command_environment
from lean_explore.extract.daily.publisher.checks import PublishError
from lean_explore.extract.daily.publisher.health import wait_for_version
from lean_explore.extract.daily.publisher.journal import (
    Change,
    Publication,
    advance,
    clear_journal,
    mark_failed,
    write_journal,
)
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    current_version,
    delete_version,
    move_into_versions,
    set_links,
    version_directory,
)

logger = logging.getLogger(__name__)

STOP_SECONDS = 60
"""How long a switch command that ran out of time gets to clean up."""

SWITCH_VARIABLES = ("LEAN_EXPLORE_SERVICE", "LEAN_EXPLORE_WARM_UP")
"""Variables of the run's environment that the switch command also gets."""


@dataclass(frozen=True)
class PublishOptions:
    """How one publish run behaves.

    Attributes:
        retry: Publish a version whose publication failed before.
        force: Accept a database that lacks more of the live version's
            declarations or descriptions than the settings allow, also when
            its publication failed before.
        switch_first: Run the switch command and the health check also for
            the first version, when there is no earlier one to go back to.
        now: The time that a version's date is compared with; defaults to
            the present.
    """

    retry: bool = False
    force: bool = False
    switch_first: bool = False
    now: datetime | None = None


class Followed(NamedTuple):
    """Whether the backend followed the links.

    Attributes:
        verified: The backend itself reported the version.
        account: What is known, to follow a version's name in a sentence.
    """

    verified: bool
    account: str


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Ask a command to stop, and kill it if it does not."""
    process.terminate()
    try:
        process.wait(STOP_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_switch_command(settings: PublishSettings, version: str) -> None:
    """Run the command that makes the backend load the ``current`` version.

    It is told the version, the health URL and the time it has. When that is
    over it is asked to stop, so that it can clean up, before it is killed.

    Raises:
        PublishError: If the command fails or runs out of time.
    """
    timeout = settings.switch_timeout_seconds
    told = {
        "LEAN_EXPLORE_INDEX_VERSION": version,
        "LEAN_EXPLORE_SWITCH_TIMEOUT": str(timeout),
    }
    if settings.health_url:
        told["LEAN_EXPLORE_HEALTH_URL"] = settings.health_url
    environment = command_environment(told, SWITCH_VARIABLES)
    try:
        process = subprocess.Popen(settings.switch_command or [], env=environment)
    except OSError as error:
        raise PublishError(f"Switch command failed: {error}") from error
    try:
        status = process.wait(timeout)
    except subprocess.TimeoutExpired as error:
        _stop(process)
        raise PublishError(
            f"Switch command failed: it was stopped after {timeout} s"
        ) from error
    except BaseException:
        _stop(process)
        raise
    if status:
        raise PublishError(f"Switch command failed with status {status}")


def follow(settings: PublishSettings, version: str) -> Followed:
    """Make the backend serve the version that ``current`` names.

    Raises:
        PublishError: If the switch command fails, or the backend does not
            report the version in time.
    """
    if not settings.switch_command:
        return Followed(
            False,
            "which the backend loads when it next restarts, as no switch command "
            "is set",
        )
    run_switch_command(settings, version)
    if not settings.health_url:
        return Followed(
            False, "but without a health URL that the backend serves it is unverified"
        )
    wait_for_version(settings, version, settings.health_timeout_seconds)
    if not settings.can_verify:
        return Followed(
            False, "but the health URL names no version, so that is unverified"
        )
    return Followed(True, "which the backend serves")


def check_live(settings: PublishSettings, timeout_seconds: float = 0) -> None:
    """Refuse to go on while the backend does not serve the live version.

    A backend that is down, or a health URL that is wrong, would make every
    switch look like a failure and restart the backend twice for nothing.

    Raises:
        PublishError: If there is a live version and the health URL does not
            report it within the timeout.
    """
    live = current_version(settings.index_root)
    if live is None or not settings.health_url:
        return
    try:
        wait_for_version(settings, live, timeout_seconds)
    except PublishError as error:
        raise PublishError(
            f"Not publishing: the backend is not healthy on the live version "
            f"{live} ({error})",
            condition="backend",
        ) from error


def carry_out(settings: PublishSettings, change: Change) -> Followed:
    """Set the links of a journaled change and make the backend follow.

    It can be repeated from the start whenever it was interrupted.

    Args:
        settings: Publish settings.
        change: The change, which the journal holds.

    Returns:
        Whether the backend followed.

    Raises:
        PublishError: If the backend did not follow. The change stays in
            the journal, so the next run tries again, and nothing is deleted.
    """
    root, previous = settings.index_root, change.previous
    if previous and not version_directory(root, previous).is_dir():
        previous = None
    set_links(root, change.target, previous)
    followed = Followed(False, "for which the switch command was not run")
    if change.switch:
        try:
            followed = follow(settings, change.target)
        except PublishError as error:
            raise PublishError(
                f"{change.reason}. The links are on {change.target}, but the "
                f"backend did not follow and needs attention: {error}. Every "
                "publish run tries again",
                condition="following",
            ) from error
    if change.discard is not None:
        mark_failed(root, change.discard, change.reason)
        followed = _discard(root, change.discard, followed)
    clear_journal(root)
    return followed


def _discard(root: Path, version: str, followed: Followed) -> Followed:
    """Delete a version that failed, unless the backend may still read it."""
    if not followed.verified:
        kept = f"{followed.account}; {version} stays in versions, as it may be in use"
        return Followed(False, kept)
    try:
        delete_version(root, version)
    except OSError as error:
        logger.error("Could not delete version %s: %s", version, error)
    return followed


def go_back(
    settings: PublishSettings, publication: Publication, target: str, reason: str
) -> PublishError:
    """Give up a publication whose links have moved, and return to a version.

    Args:
        settings: Publish settings.
        publication: The publication to give up.
        target: The version to return to.
        reason: Why, for a person.

    Returns:
        The final error to raise, which says what the backend serves.

    Raises:
        PublishError: If the backend did not come back.
    """
    change = Change(target, publication.previous, reason, discard=publication.version)
    write_journal(settings.index_root, change)
    followed = carry_out(settings, change)
    return PublishError(
        f"{reason}. Rolled back to {target}, {followed.account}", final=True
    )


def go_live(
    settings: PublishSettings,
    options: PublishOptions,
    staging: Path,
    publication: Publication,
) -> Followed:
    """Make a completed, staged version live.

    Args:
        settings: Publish settings.
        options: Run options.
        staging: The completed version directory.
        publication: The publication, at step ``indexed``.

    Returns:
        Whether the backend followed.

    Raises:
        PublishError: After going back, if the switch command failed or the
            backend did not report the new version. It is final: the
            backend was restarted, so nothing tries again by itself.
    """
    root, version, before = settings.index_root, staging.name, publication.before
    check_live(settings, settings.health_timeout_seconds)
    move_into_versions(root, staging)
    publication = advance(root, publication, "moved")
    try:
        set_links(root, version, before)
        publication = advance(root, publication, "linked")
        if before is None and not options.switch_first:
            return Followed(
                False,
                "the first version, for which the switch command was not run: "
                f"start the backend on {root}/current",
            )
        return follow(settings, version)
    except Exception as error:
        if before is None:
            clear_journal(root)
            raise PublishError(
                f"Version {version} is live, but the backend did not follow and "
                f"needs attention: {error}. There is no earlier version to go "
                "back to",
                condition="following",
            ) from error
        reason = f"Version {version} was withdrawn: {error}"
        raise go_back(settings, publication, before, reason) from error
