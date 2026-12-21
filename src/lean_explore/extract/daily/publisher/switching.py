"""Make a completed version live, and go back when the backend does not serve it.

The steps after the indices are built change what the backend reads, so each
is recorded in the journal as it completes: the version is moved into
``versions``, the links are flipped, the switch command makes the backend
load ``current``, and the backend must then report the new version. Any
failure after the links have moved puts them back, withdraws the version,
runs the switch command again and checks that the backend serves the earlier
version; what a person is told says which of those succeeded.
"""

import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from lean_explore.extract.daily.notify import command_environment
from lean_explore.extract.daily.publisher.checks import PublishError
from lean_explore.extract.daily.publisher.health import (
    check_serving,
    wait_until_healthy,
)
from lean_explore.extract.daily.publisher.journal import Journal, advance, clear_journal
from lean_explore.extract.daily.settings import PublishSettings
from lean_explore.extract.daily.versions import (
    STAGING_DIRECTORY,
    Switch,
    current_version,
    make_live,
    move_into_versions,
    withdraw,
)

logger = logging.getLogger(__name__)

SWITCH_TIMEOUT_SECONDS = 300
"""Longest the switch command may run."""

HealthCheck = Callable[[PublishSettings, str | None, float], None]
"""Checks that the backend serves a version within a number of seconds."""


@dataclass(frozen=True)
class PublishOptions:
    """How one publish run behaves.

    Attributes:
        retry: Publish a version whose publication failed before.
        force: Accept a database that lacks more of the live version's
            declarations than the settings allow.
        switch_first: Run the switch command and the health check also for
            the first version, when there is no earlier one to go back to.
        health_check: Called with the settings, the version the backend
            must serve and a timeout; defaults to polling the health URL.
    """

    retry: bool = False
    force: bool = False
    switch_first: bool = False
    health_check: HealthCheck | None = None


def run_switch_command(command: list[str] | None) -> None:
    """Make the backend load the ``current`` version.

    Args:
        command: The command, as an argument list, or None.

    Raises:
        PublishError: If the command fails.
    """
    if not command:
        logger.warning(
            "No switch command is set; the backend loads the new version "
            "when it next restarts"
        )
        return
    try:
        subprocess.run(
            command,
            check=True,
            timeout=SWITCH_TIMEOUT_SECONDS,
            env=command_environment(),
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise PublishError(f"Switch command failed: {error}") from error


def poll_health_url(
    settings: PublishSettings, version: str | None, timeout_seconds: float
) -> None:
    """Wait until the health URL reports the version, as the settings ask."""
    assert settings.health_url is not None
    field = settings.health_version_field
    wait_until_healthy(settings.health_url, timeout_seconds, field, version)


def check_backend(
    settings: PublishSettings,
    options: PublishOptions,
    version: str | None,
    timeout_seconds: float,
) -> None:
    """Check that the backend serves a version, if a health URL is set.

    Raises:
        PublishError: If it does not within the timeout.
    """
    if settings.health_url:
        check = options.health_check or poll_health_url
        check(settings, version, timeout_seconds)


def probe_before_switch(settings: PublishSettings, options: PublishOptions) -> None:
    """Refuse to go on while the backend does not serve the live version.

    A backend that is down, or a health URL that is wrong, would make every
    switch look like a failure and restart the backend twice for nothing.

    Raises:
        PublishError: If there is a live version and the health URL does not
            report it now.
    """
    live = current_version(settings.index_root)
    if live is None or not settings.health_url:
        return
    try:
        if options.health_check is not None:
            options.health_check(settings, live, 0)
        else:
            field = settings.health_version_field
            check_serving(settings.health_url, field, live)
    except PublishError as error:
        raise PublishError(
            f"Not switching: the backend is not healthy on the live version "
            f"{live} ({error})"
        ) from error


def go_back(
    settings: PublishSettings, options: PublishOptions, journal: Journal
) -> str:
    """Withdraw the journal's version and make the backend serve the earlier one.

    Args:
        settings: Publish settings.
        options: Run options.
        journal: The publication to undo.

    Returns:
        A sentence on where that leaves the backend, true to what was
        verified.
    """
    root = settings.index_root
    withdraw(root, journal.version, journal.before, journal.previous)
    shutil.rmtree(root / STAGING_DIRECTORY, ignore_errors=True)
    clear_journal(root)
    before = journal.before
    if before is None:
        return (
            "There was no earlier version: nothing is live now, and the switch "
            "command was not run again"
        )
    try:
        run_switch_command(settings.switch_command)
        check_backend(settings, options, before, settings.health_timeout_seconds)
    except Exception as error:
        return (
            f"The links are back on {before}, but the backend did not come "
            f"back on it and needs attention: {error}"
        )
    if not settings.health_url:
        return f"Rolled back to {before}; without a health URL that is unverified"
    return f"Rolled back to {before}, which the backend serves again"


def go_live(
    settings: PublishSettings,
    options: PublishOptions,
    staging: Path,
    journal: Journal,
) -> Switch:
    """Make a completed, staged version live.

    Args:
        settings: Publish settings.
        options: Run options.
        staging: The completed version directory.
        journal: The publication's journal, at step ``indexed``.

    Returns:
        The switch that was made.

    Raises:
        PublishError: After going back, if the switch command failed or the
            backend did not report the new version. It is final: the
            backend was restarted, so nothing tries again by itself.
    """
    root, version = settings.index_root, staging.name
    probe_before_switch(settings, options)
    move_into_versions(root, staging)
    journal = advance(root, journal, "moved")
    switch = make_live(root, version)
    journal = advance(root, journal, "linked")
    if switch.before is None and not options.switch_first:
        logger.warning(
            "Version %s is the first; the switch command was not run. Start "
            "the backend on %s/current, or publish with --switch-first",
            version,
            root,
        )
        advance(root, journal, "healthy")
        return switch
    try:
        run_switch_command(settings.switch_command)
        journal = advance(root, journal, "switched")
        check_backend(settings, options, version, settings.health_timeout_seconds)
    except Exception as error:
        outcome = go_back(settings, options, journal)
        raise PublishError(
            f"Version {version} was withdrawn: {error}. {outcome}", final=True
        ) from error
    advance(root, journal, "healthy")
    return switch
