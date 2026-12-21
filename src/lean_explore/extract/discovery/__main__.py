"""Command line for repository discovery.

Run ``python -m lean_explore.extract.discovery --help`` for the commands. Every
command reads and writes the cache in ``--state-directory``. A command exits
with a non-zero status when its stage is incomplete or degraded: an incomplete
listing, a stage that stopped early, succeeded for no repository or failed for
too many, or a report that kept the previous registry. Commands that share a
state directory exclude each other.
"""

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import click

from lean_explore.config import Config
from lean_explore.extract.discovery.classify import build_prompts, classify_prompts
from lean_explore.extract.discovery.github import (
    GithubClient,
    GithubError,
    ListingError,
    list_repositories,
    open_listing,
    probe_repositories,
)
from lean_explore.extract.discovery.report import write_report
from lean_explore.extract.discovery.selection import evaluate
from lean_explore.extract.discovery.settings import DiscoverySettings, load_settings
from lean_explore.extract.discovery.sources import run_sources
from lean_explore.extract.discovery.storage import (
    DiscoveryStore,
    StageError,
    StageOutcome,
)
from lean_explore.extract.lock import ExtractionBusyError, discovery_lock
from lean_explore.util.logging import setup_logging
from lean_explore.util.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)

_LAST_LISTING_KEY = "last_listing_date"


_LIMIT = click.IntRange(min=0)
_WORKERS = click.IntRange(min=1)


@contextlib.contextmanager
def _open_store(state_directory: Path) -> Iterator[DiscoveryStore]:
    """Open the cache inside the state directory, which no other command may use."""
    try:
        with discovery_lock(state_directory):
            store = DiscoveryStore(state_directory / "discovery.sqlite")
            with contextlib.closing(store):
                yield store
    except ExtractionBusyError as error:
        raise click.ClickException(str(error)) from error


def _now() -> datetime:
    """Return the current time in UTC, the zone of every timestamp stored."""
    return datetime.now(timezone.utc)


def _check(stage: str, outcome: StageOutcome, settings: DiscoverySettings) -> None:
    """Turn a stage that stopped early or failed too often into an error exit."""
    logger.info("%s: %d attempted, %d failed", stage, outcome.attempted, outcome.failed)
    try:
        outcome.check(stage, settings)
    except StageError as error:
        raise click.ClickException(str(error)) from error


def _parse_date(
    context: click.Context, parameter: click.Parameter, value: str | None
) -> str | None:
    """Check that an option is an ISO date."""
    if value is None:
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise click.BadParameter("expected a date such as 2026-12-01") from error


def resolve_pushed_since(
    full: bool, pushed_since: str | None, last_listing: str | None
) -> str | None:
    """Choose between a full and an incremental listing.

    Args:
        full: Whether ``--full`` was passed.
        pushed_since: Date given with ``--pushed-since``, if any.
        last_listing: Date of the last completed listing, if any.

    Returns:
        The push date that bounds an incremental listing, or None for a full
        listing. Without options, a listing that follows an earlier one starts
        one day before it, so that nothing pushed during that run is missed.
    """
    if full:
        return None
    if pushed_since:
        return pushed_since
    if last_listing:
        return (date.fromisoformat(last_listing) - timedelta(days=1)).isoformat()
    return None


def next_listing_date(
    since: str | None, last_listing: str | None, listed: str
) -> str | None:
    """Return the date the next incremental listing may continue from.

    Args:
        since: Push date that bounded the completed listing, or None when it
            was full.
        last_listing: Date stored by an earlier listing, if any.
        listed: Date on which the completed listing started.

    Returns:
        ``listed``, or ``last_listing`` when the completed listing began later
        than an automatic one would have: the pushes between are unlisted.
    """
    automatic = resolve_pushed_since(False, None, last_listing)
    if since is None or (automatic is not None and since <= automatic):
        return listed
    return last_listing


@click.group()
@click.option(
    "--state-directory",
    type=click.Path(file_okay=False, path_type=Path),
    default=lambda: Config.DATA_DIRECTORY / "discovery",
    show_default="data/discovery",
    help="Directory of the discovery cache and outputs.",
)
@click.option(
    "--settings",
    "settings_path",
    type=click.Path(dir_okay=False, exists=True, path_type=Path),
    default=None,
    help="JSON settings file (model, prices, thresholds).",
)
@click.option("--verbose", is_flag=True, help="Enable verbose logging.")
@click.pass_context
def main(
    context: click.Context,
    state_directory: Path,
    settings_path: Path | None,
    verbose: bool,
) -> None:
    """Discover Lean 4 repositories on GitHub and select the ones to index."""
    setup_logging(verbose)
    try:
        settings = load_settings(settings_path)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    context.obj = {"state_directory": state_directory, "settings": settings}


@main.command("list")
@click.option("--full", is_flag=True, help="List every repository again.")
@click.option(
    "--pushed-since",
    default=None,
    callback=_parse_date,
    help="List repositories pushed since this date (YYYY-MM-DD).",
)
@click.pass_context
def list_command(context: click.Context, full: bool, pushed_since: str | None) -> None:
    """List Lean repositories through partitioned GitHub searches."""
    if full and pushed_since:
        raise click.UsageError("--full and --pushed-since exclude each other")
    with _open_store(context.obj["state_directory"]) as store:
        last_listing = store.get_state(_LAST_LISTING_KEY)
        since = resolve_pushed_since(full, pushed_since, last_listing)
        listing = open_listing(store, since, _now().timestamp())
        logger.info("Listing %s, pushed since %s", listing.run, since or "any date")
        try:
            list_repositories(
                GithubClient(),
                store,
                context.obj["settings"],
                listing.run,
                since,
                listing.end,
            )
        except (ListingError, GithubError) as error:
            raise click.ClickException(f"The listing is incomplete: {error}") from error
        listed = datetime.fromtimestamp(listing.end, timezone.utc).date().isoformat()
        date_reached = next_listing_date(since, last_listing, listed)
        if date_reached:
            store.set_state(_LAST_LISTING_KEY, date_reached)


@main.command("probe")
@click.option(
    "--jobs", type=_WORKERS, default=4, show_default=True, help="Queries in flight."
)
@click.pass_context
def probe_command(context: click.Context, jobs: int) -> None:
    """Read the Lake files and README of repositories that pass the metadata."""
    settings = context.obj["settings"]
    with _open_store(context.obj["state_directory"]) as store:
        _, candidates = evaluate(store, settings, through="metadata")
        records = [item.record for item in candidates]
        outcome = probe_repositories(GithubClient(), store, records, settings, jobs)
    _check("probe", outcome, settings)


@main.command("sources")
@click.option(
    "--jobs", type=_WORKERS, default=4, show_default=True, help="Parallel fetches."
)
@click.option(
    "--limit", type=_LIMIT, default=None, help="Parse at most this many that are due."
)
@click.option(
    "--work-directory",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for temporary clones [default: <state>/clones].",
)
@click.option("--keep", is_flag=True, help="Keep the clones.")
@click.pass_context
def sources_command(
    context: click.Context,
    jobs: int,
    limit: int | None,
    work_directory: Path | None,
    keep: bool,
) -> None:
    """Fetch and parse the Lean files of repositories that pass the probe."""
    state_directory: Path = context.obj["state_directory"]
    settings = context.obj["settings"]
    with _open_store(state_directory) as store:
        _, candidates = evaluate(store, settings, through="probe")
        outcome = run_sources(
            store,
            candidates,
            settings,
            work_directory or state_directory / "clones",
            jobs,
            keep,
            limit,
        )
    _check("sources", outcome, settings)


@main.command("classify")
@click.option(
    "--concurrency",
    type=_WORKERS,
    default=8,
    show_default=True,
    help="Parallel requests.",
)
@click.option(
    "--limit",
    type=_LIMIT,
    default=None,
    help="Classify at most this many that are due.",
)
@click.pass_context
def classify_command(
    context: click.Context, concurrency: int, limit: int | None
) -> None:
    """Classify candidates with the configured model (paid requests)."""
    settings = context.obj["settings"]
    if not os.getenv("OPENROUTER_API_KEY"):
        raise click.ClickException("OPENROUTER_API_KEY is not set")
    if not settings.model:
        raise click.ClickException("Set the classification model in the settings file")
    with _open_store(context.obj["state_directory"]) as store:
        _, candidates = evaluate(store, settings)
        prompts = build_prompts(candidates, settings, _now().date())
        client = OpenRouterClient()
        outcome = asyncio.run(
            classify_prompts(store, prompts, settings, client, concurrency, limit)
        )
    _check("classify", outcome, settings)


@main.command("report")
@click.option(
    "--output-directory",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for the outputs [default: <state>/report].",
)
@click.option("--prompt-sample", default=50, show_default=True, help="Prompts saved.")
@click.option(
    "--allow-degraded",
    is_flag=True,
    help="Replace the registry even when the run is degraded.",
)
@click.pass_context
def report_command(
    context: click.Context,
    output_directory: Path | None,
    prompt_sample: int,
    allow_degraded: bool,
) -> None:
    """Write the funnel, the estimates, the registry and the prompt sample."""
    state_directory: Path = context.obj["state_directory"]
    with _open_store(state_directory) as store:
        try:
            report = write_report(
                store,
                context.obj["settings"],
                output_directory or state_directory / "report",
                _now().date(),
                prompt_sample,
                allow_degraded,
            )
        except ValueError as error:
            raise click.ClickException(str(error)) from error
    click.echo(json.dumps(report, indent=2))
    if not report["registry"]["written"]:
        problems = "; ".join(report["registry"]["problems"])
        raise click.ClickException(f"The previous registry was kept: {problems}")


if __name__ == "__main__":
    main()
