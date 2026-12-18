"""Command line of the scheduled index update.

``build`` runs on the build server and ``publish`` on the serving server, each
from a timer; ``rollback`` and ``status`` are for people. Every command reads
one JSON settings file. Logs go to standard output, which the systemd units
send to the journal, and a run ends them with a one-line JSON summary.

Exit status: 0 when the run succeeded or there was nothing to do, 1 when it
failed, 75 when another run holds the lock.
"""

import asyncio
import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

import click

from lean_explore.extract.daily.build import BuildOptions, run_build
from lean_explore.extract.daily.notify import notify
from lean_explore.extract.daily.publish import (
    PublishOptions,
    run_publish,
    run_switch_command,
)
from lean_explore.extract.daily.settings import (
    load_build_settings,
    load_publish_settings,
)
from lean_explore.extract.daily.versions import (
    current_version,
    list_versions,
    previous_version,
    rollback,
)
from lean_explore.extract.lock import ExtractionBusyError
from lean_explore.util.logging import setup_logging

logger = logging.getLogger(__name__)

LOCKED_EXIT_STATUS = 75
"""Exit status when another run holds the lock (``EX_TEMPFAIL``)."""

_SETTINGS = click.argument(
    "settings_file", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)


@click.group()
@click.option("--verbose", is_flag=True, help="Log debugging output.")
def main(verbose: bool) -> None:
    """Build, publish and roll back index versions."""
    setup_logging(verbose)
    # A repository that is gone or private fails instead of asking for a
    # password, which a run started from a terminal would wait on.
    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")


@main.command()
@_SETTINGS
@click.option("--force", is_flag=True, help="Make a version even if nothing changed.")
@click.option(
    "--max-generated",
    type=click.IntRange(min=0),
    default=None,
    help="Allow this many declarations to be sent, in place of the setting.",
)
def build(settings_file: Path, force: bool, max_generated: int | None) -> None:
    """Fetch, update and describe the index, and send a new version."""
    settings = load_build_settings(settings_file)
    if max_generated is not None:
        informalize = replace(settings.informalize, max_generated=max_generated)
        settings = replace(settings, informalize=informalize)
    try:
        result = asyncio.run(run_build(settings, BuildOptions(force=force)))
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except Exception as error:
        notify(settings.notify_command, "build", "failure", str(error))
        raise
    summary = json.dumps(
        {"status": result.status, "version": result.version, **result.counts}
    )
    if result.status == "built":
        notify(settings.notify_command, "build", "success", summary)
    click.echo(summary)


@main.command(name="publish")
@_SETTINGS
@click.option(
    "--retry", is_flag=True, help="Publish a version whose publication failed."
)
def publish_command(settings_file: Path, retry: bool) -> None:
    """Embed, index and switch to a received version."""
    settings = load_publish_settings(settings_file)
    try:
        result = asyncio.run(run_publish(settings, PublishOptions(retry=retry)))
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except Exception as error:
        notify(settings.notify_command, "publish", "failure", str(error))
        raise
    summary = json.dumps(
        {"status": result.status, "version": result.version, **(result.counts or {})}
    )
    if result.status == "published":
        notify(settings.notify_command, "publish", "success", summary)
    click.echo(summary)


@main.command(name="rollback")
@_SETTINGS
@click.option(
    "--to", "version", default=None, help="Version to return to; default: previous."
)
@click.option(
    "--no-switch",
    is_flag=True,
    help="Move the link only; do not run the switch command.",
)
def rollback_command(settings_file: Path, version: str | None, no_switch: bool) -> None:
    """Make an earlier version live again."""
    settings = load_publish_settings(settings_file)
    switch = rollback(settings.index_root, version)
    if not no_switch:
        run_switch_command(settings.switch_command)
    notify(
        settings.notify_command,
        "publish",
        "success",
        f"rolled back from {switch.before} to {switch.after}",
    )


@main.command()
@_SETTINGS
def status(settings_file: Path) -> None:
    """Show the live, previous and kept versions."""
    settings = load_publish_settings(settings_file)
    root = settings.index_root
    click.echo(
        json.dumps(
            {
                "current": current_version(root),
                "previous": previous_version(root),
                "versions": list_versions(root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
