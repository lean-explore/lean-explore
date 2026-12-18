"""Command line of the scheduled index update.

``build`` runs on the build server and ``publish`` on the serving server, each
from a timer; ``adopt``, ``rollback`` and ``status`` are for people. Every
command reads one JSON settings file. Logs go to standard output, which the
systemd units send to the journal, and a run ends them with a one-line JSON
summary.

Exit status: 0 when the run succeeded or there was nothing to do; 1 when it
failed, which the notification command was told; 3 when a build was held
back, likewise; 4 when an attempt to publish failed and the next run repeats
it, which nobody was told; 75 when another run holds the lock.
"""

import asyncio
import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

import click

from lean_explore.extract.daily.adopt import adopt
from lean_explore.extract.daily.build import BuildOptions, run_build
from lean_explore.extract.daily.manifest import read_manifest, verify_files
from lean_explore.extract.daily.notify import notify
from lean_explore.extract.daily.publish import PublishOptions, run_publish
from lean_explore.extract.daily.settings import (
    PublishSettings,
    load_build_settings,
    load_publish_settings,
)
from lean_explore.extract.daily.switching import check_backend, run_switch_command
from lean_explore.extract.daily.versions import (
    current_version,
    list_versions,
    previous_version,
    rollback,
    version_directory,
)
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from lean_explore.util.logging import setup_logging

logger = logging.getLogger(__name__)

LOCKED_EXIT_STATUS = 75
"""Exit status when another run holds the lock (``EX_TEMPFAIL``)."""

HELD_EXIT_STATUS = 3
"""Exit status when a build was held back and no version was made."""

REPEATED_EXIT_STATUS = 4
"""Exit status when an attempt to publish failed and will be repeated."""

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
    help="Allow this many declarations to be sent, in place of both limits.",
)
@click.option(
    "--allow-undescribed",
    is_flag=True,
    help="Make a version however many declarations lack a description.",
)
@click.option(
    "--retry-descriptions",
    is_flag=True,
    help="Ask again for the descriptions the model failed on too often.",
)
def build(
    settings_file: Path,
    force: bool,
    max_generated: int | None,
    allow_undescribed: bool,
    retry_descriptions: bool,
) -> None:
    """Fetch, update and describe the index, and send a new version."""
    settings = load_build_settings(settings_file)
    if max_generated is not None:
        informalize = replace(
            settings.informalize,
            max_generated=max_generated,
            max_generated_in_window=None,
        )
        settings = replace(settings, informalize=informalize)
    options = BuildOptions(
        force=force,
        allow_undescribed=allow_undescribed,
        retry_descriptions=retry_descriptions,
    )
    try:
        result = asyncio.run(run_build(settings, options))
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except Exception as error:
        notify(settings.notify_command, "build", "failure", str(error))
        raise
    summary = json.dumps(
        {"status": result.status, "version": result.version, **result.counts}
    )
    click.echo(summary)
    if result.status == "held":
        notify(settings.notify_command, "build", "held", result.note or summary)
        sys.exit(HELD_EXIT_STATUS)
    if result.status == "built":
        notify(settings.notify_command, "build", "success", summary)


@main.command(name="publish")
@_SETTINGS
@click.option(
    "--retry", is_flag=True, help="Publish a version whose publication failed."
)
@click.option(
    "--force",
    is_flag=True,
    help="Accept a database that lost more declarations than the settings allow.",
)
@click.option(
    "--switch-first",
    is_flag=True,
    help="Run the switch command also when there is no earlier version.",
)
def publish_command(
    settings_file: Path, retry: bool, force: bool, switch_first: bool
) -> None:
    """Embed, index and switch to a received version."""
    settings = load_publish_settings(settings_file)
    options = PublishOptions(retry=retry, force=force, switch_first=switch_first)
    try:
        result = asyncio.run(run_publish(settings, options))
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except Exception as error:
        # A failure that the next run repeats by itself is only logged; a
        # person is told once, when the version is given up on.
        logger.exception("The publish run failed")
        if not getattr(error, "final", True):
            sys.exit(REPEATED_EXIT_STATUS)
        notify(settings.notify_command, "publish", "failure", str(error))
        sys.exit(1)
    summary = json.dumps(
        {"status": result.status, "version": result.version, **(result.counts or {})}
    )
    if result.status == "published":
        notify(settings.notify_command, "publish", "success", summary)
    click.echo(summary)


@main.command(name="adopt")
@_SETTINGS
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("--as", "version", default=None, help="Version name to give it.")
@click.option("--copy", is_flag=True, help="Copy the directory; do not move it.")
def adopt_command(
    settings_file: Path, directory: Path, version: str | None, copy: bool
) -> None:
    """Make an existing index directory the first version."""
    settings = load_publish_settings(settings_file)
    try:
        with run_lock(settings.index_root, "index publish"):
            switch = adopt(settings, directory, version, copy)
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except (ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps({"status": "adopted", "version": switch.after}))


def _roll_back(settings: PublishSettings, version: str | None, switch: bool) -> str:
    """Move the links back and make the backend follow; say what was verified.

    Raises:
        ValueError: If the version is not a published one.
        PublishError: If the links moved and the backend did not follow.
    """
    made = rollback(settings.index_root, version)
    moved = f"rolled back from {made.before} to {made.after}"
    if not switch:
        return f"{moved}; the switch command was not run"
    try:
        run_switch_command(settings.switch_command)
        timeout = settings.health_timeout_seconds
        check_backend(settings, PublishOptions(), made.after, timeout)
    except Exception as error:
        raise RuntimeError(
            f"{moved}, but the backend did not follow and needs attention: {error}"
        ) from error
    if not settings.health_url:
        return f"{moved}; without a health URL that the backend serves it is unverified"
    return f"{moved}, which the backend serves"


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
    try:
        with run_lock(settings.index_root, "index publish"):
            summary = _roll_back(settings, version, not no_switch)
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    except RuntimeError as error:
        notify(settings.notify_command, "rollback", "failure", str(error))
        sys.exit(1)
    notify(settings.notify_command, "rollback", "success", summary)
    click.echo(summary)


@main.command()
@_SETTINGS
@click.option(
    "--verify",
    is_flag=True,
    help="Check the live version's files against its manifest.",
)
def status(settings_file: Path, verify: bool) -> None:
    """Show the live, previous and kept versions."""
    settings = load_publish_settings(settings_file)
    root = settings.index_root
    report: dict[str, object] = {
        "current": current_version(root),
        "previous": previous_version(root),
        "versions": list_versions(root),
    }
    problems: list[str] = []
    if verify and report["current"] is not None:
        live = version_directory(root, str(report["current"]))
        try:
            problems = verify_files(live, read_manifest(live))
        except (OSError, ValueError) as error:
            problems = [f"the manifest cannot be read: {error}"]
        report["problems"] = problems
    click.echo(json.dumps(report, indent=2))
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
