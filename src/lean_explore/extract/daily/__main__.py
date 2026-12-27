"""Command line of the scheduled index update.

``build`` runs on the build server and ``publish`` on the serving server, each
from a timer; ``adopt``, ``rollback`` and ``status`` are for people. Every
command reads one JSON settings file. Logs go to standard output, which the
systemd units send to the journal, and a run ends them with a one-line JSON
summary.

Exit status: 0 when the run succeeded or there was nothing to do; 5 when it
failed and 3 when a build was held back, both of which the notification
command was told; 4 when publishing failed and either the next run repeats it
or a person was told of the same condition in the last day; 75 when another
run holds the lock. Anything else, such as 1, means that nobody was told: the
settings cannot be read, there is no notification command, or it failed.
"""

import asyncio
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from typing import NoReturn, TypedDict, TypeVar

import click

from lean_explore.extract.daily.builder import BuildOptions, BuildResult, run_build
from lean_explore.extract.daily.builder.rewriting import run_rewriting
from lean_explore.extract.daily.notify import NOTICES_NAME, Notices, notify
from lean_explore.extract.daily.publisher import (
    PublishError,
    PublishOptions,
    adopt,
    check_fresh,
    read_journal,
    roll_back,
    run_publish,
)
from lean_explore.extract.daily.settings import (
    BuildSettings,
    PublishSettings,
    SettingsError,
    load_build_settings,
    load_publish_settings,
)
from lean_explore.extract.daily.versions import (
    Counts,
    current_version,
    list_versions,
    previous_version,
    read_manifest,
    verify_files,
    version_directory,
)
from lean_explore.extract.lock import ExtractionBusyError, run_lock
from lean_explore.util.logging import setup_logging

logger = logging.getLogger(__name__)

SettingsT = TypeVar("SettingsT", BuildSettings, PublishSettings)

LOCKED_EXIT_STATUS = 75
"""Exit status when another run holds the lock (``EX_TEMPFAIL``)."""

HELD_EXIT_STATUS = 3
"""Exit status when a build was held back and no version was made."""

REPEATED_EXIT_STATUS = 4
"""Exit status when publishing failed and there is nothing new to tell."""

REPORTED_EXIT_STATUS = 5
"""Exit status when the run failed and a person was told."""

UNREPORTED_EXIT_STATUS = 1
"""Exit status when a person should know something and was not told."""

PROBLEM_REMINDER = timedelta(days=6, hours=12)
"""How long a problem that does not stop the nightly build goes unmentioned
after a person was told of it: a week of builds, whatever hour they start."""

_PROBLEMS_TOLD = 20
"""Problems spelled out in one notification; the log has them all."""

_SETTINGS = click.argument(
    "settings_file", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)


def _load(loader: Callable[[Path], SettingsT], settings_file: Path) -> SettingsT:
    """Read a settings file, or end the run with what is wrong with it."""
    try:
        return loader(settings_file)
    except (SettingsError, OSError) as error:
        raise click.ClickException(str(error)) from error


def _end(told: bool, status: int) -> NoReturn:
    """End the run with a status that says whether a person was told."""
    sys.exit(status if told else UNREPORTED_EXIT_STATUS)


def _summary(
    status: str, version: str | None, counts: Counts, notes: Sequence[str] = ()
) -> str:
    """Return what a run did as one line of JSON."""
    said = {"notes": list(notes)} if notes else {}
    return json.dumps({"status": status, "version": version, **counts, **said})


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
    settings = _load(load_build_settings, settings_file)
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
        logger.exception("The build run failed")
        told = notify(settings.notify_command, "build", "failure", str(error))
        _end(told, REPORTED_EXIT_STATUS)
    _report_build(settings, result)


def _report_build(settings: BuildSettings, result: BuildResult) -> None:
    """Print what a build did, and tell a person what they should know.

    A problem that did not stop the build is told when it is new and then
    once a week, while a held build or a model that failed is told each time.
    """
    summary = _summary(result.status, result.version, result.counts)
    click.echo(summary)
    notices = Notices(settings.work_directory / NOTICES_NAME)
    due = [
        name
        for name in result.problems
        if name == "descriptions" or notices.due(name, PROBLEM_REMINDER)
    ]
    problems = [result.problems[name] for name in due[:_PROBLEMS_TOLD]]
    if len(due) > len(problems):
        problems.append(f"and {len(due) - len(problems)} more problems; see the log")
    for problem in result.problems.values():
        logger.error("%s", problem)
    told, command = True, settings.notify_command
    if result.status == "held":
        text = "; ".join([result.note or summary, *problems])
        told = notify(command, "build", "held", text)
    elif problems:
        text = "; ".join([*problems, summary])
        told = notify(command, "build", "degraded", text)
    elif result.status == "built":
        notify(command, "build", "success", summary)
    notices.record(due if told else [], still=result.problems)
    if result.status == "held":
        _end(told, HELD_EXIT_STATUS)
    if not told:
        sys.exit(UNREPORTED_EXIT_STATUS)


@main.command()
@_SETTINGS
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    required=True,
    help="Rewrite at most this many descriptions.",
)
def rewrite(settings_file: Path, limit: int) -> None:
    """Put long descriptions of the working database in the structured form."""
    settings = _load(load_build_settings, settings_file)
    try:
        done = asyncio.run(run_rewriting(settings, limit))
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    outcomes = {each.value: count for each, count in done.outcomes.items()}
    click.echo(json.dumps({**outcomes, "left": done.left, "failure": done.failure}))


@main.command(name="publish")
@_SETTINGS
@click.option(
    "--retry", is_flag=True, help="Publish a version whose publication failed."
)
@click.option(
    "--force",
    is_flag=True,
    help="Accept a database that lost more than the settings allow.",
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
    settings = _load(load_publish_settings, settings_file)
    options = PublishOptions(retry=retry, force=force, switch_first=switch_first)
    notices = Notices(settings.index_root / NOTICES_NAME)
    try:
        result = asyncio.run(run_publish(settings, options))
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        # Checked here too: a run that never ends holds the lock for ever.
        _check_age(settings, notices)
        sys.exit(LOCKED_EXIT_STATUS)
    except Exception as error:
        logger.exception("The publish run failed")
        _fail_publish(settings, notices, error)
    if result.status == "nothing":
        _check_age(settings, notices)
    notices.record([])
    summary = _summary(result.status, result.version, result.counts, result.notes)
    click.echo(summary)
    if result.status != "nothing":
        told = notify(settings.notify_command, "publish", "success", summary)
        if result.notes and not told:
            sys.exit(UNREPORTED_EXIT_STATUS)


def _check_age(settings: PublishSettings, notices: Notices) -> None:
    """End the run as failed if nothing has gone live for too long."""
    try:
        check_fresh(settings)
    except PublishError as error:
        logger.error("%s", error)
        _fail_publish(settings, notices, error)


def _fail_publish(
    settings: PublishSettings, notices: Notices, error: Exception
) -> NoReturn:
    """End a publish run that failed, telling a person if there is news.

    A version that is given up on is told once. A lasting condition is told
    when it is new and then once a day. A failure that the next run repeats
    by itself is only logged; its last repetition gives the version up.
    """
    command, summary = settings.notify_command, str(error)
    if getattr(error, "final", False):
        told = notify(command, "publish", "failure", summary)
        _end(told, REPORTED_EXIT_STATUS)
    condition = getattr(error, "condition", type(error).__name__)
    if condition is None or not notices.due(condition):
        sys.exit(REPEATED_EXIT_STATUS)
    told = notify(command, "publish", "failure", summary)
    notices.record([condition] if told else [])
    _end(told, REPORTED_EXIT_STATUS)


@main.command(name="adopt")
@_SETTINGS
@click.argument("directory", type=click.Path(file_okay=False, path_type=Path))
@click.option("--as", "version", default=None, help="Version name to give it.")
@click.option("--copy", is_flag=True, help="Copy the directory; do not move it.")
def adopt_command(
    settings_file: Path, directory: Path, version: str | None, copy: bool
) -> None:
    """Make an existing index directory the first version."""
    settings = _load(load_publish_settings, settings_file)
    try:
        with run_lock(settings.index_root, "index publish"):
            name = adopt(settings, directory, version, copy)
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except (ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps({"status": "adopted", "version": name}))
    click.echo(
        "The switch command was not run: start the backend on "
        f"{settings.index_root}/current",
        err=True,
    )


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
    settings = _load(load_publish_settings, settings_file)
    try:
        with run_lock(settings.index_root, "index publish"):
            summary = roll_back(settings, version, not no_switch)
    except ExtractionBusyError as error:
        logger.warning("%s", error)
        sys.exit(LOCKED_EXIT_STATUS)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    except (RuntimeError, OSError) as error:
        logger.error("%s", error)
        told = notify(settings.notify_command, "rollback", "failure", str(error))
        _end(told, REPORTED_EXIT_STATUS)
    notify(settings.notify_command, "rollback", "success", summary)
    click.echo(summary)


class _Verified(TypedDict, total=False):
    """What ``status`` prints with ``--verify``."""

    problems: list[str]


class _StatusReport(_Verified):
    """What ``status`` prints."""

    current: str | None
    previous: str | None
    versions: list[str]
    unfinished: dict[str, str | bool | None] | None


@main.command()
@_SETTINGS
@click.option(
    "--verify",
    is_flag=True,
    help="Check the live version's files against its manifest.",
)
def status(settings_file: Path, verify: bool) -> None:
    """Show the live, previous and kept versions, and what is unfinished."""
    settings = _load(load_publish_settings, settings_file)
    root = settings.index_root
    unfinished, live = read_journal(root), current_version(root)
    report: _StatusReport = {
        "current": live,
        "previous": previous_version(root),
        "versions": list_versions(root),
        "unfinished": asdict(unfinished) if unfinished else None,
    }
    problems: list[str] = []
    if verify and live is not None:
        directory = version_directory(root, live)
        try:
            problems = verify_files(directory, read_manifest(directory))
        except (OSError, ValueError) as error:
            problems = [f"the manifest cannot be read: {error}"]
        report["problems"] = problems
    click.echo(json.dumps(report, indent=2))
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
