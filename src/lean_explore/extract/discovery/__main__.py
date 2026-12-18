"""Command line for repository discovery.

Run ``python -m lean_explore.extract.discovery --help`` for the commands. Every
command reads and writes the cache in ``--state-directory``. A command exits
with a non-zero status when its stage is incomplete or degraded: an incomplete
listing, a stage that stopped on a streak of failures or failed for too many
repositories, or a report that kept the previous registry.
"""

import asyncio
import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import click

from lean_explore.config import Config
from lean_explore.extract.discovery.funnel import evaluate
from lean_explore.extract.discovery.github_client import GithubClient, GithubError
from lean_explore.extract.discovery.listing import ListingError, list_repositories
from lean_explore.extract.discovery.probe import probe_repositories
from lean_explore.extract.discovery.report import write_report
from lean_explore.extract.discovery.retries import StageError, StageOutcome
from lean_explore.extract.discovery.settings import DiscoverySettings, load_settings
from lean_explore.extract.discovery.stages import (
    build_prompts,
    classify_prompts,
    run_sources,
)
from lean_explore.extract.discovery.store import DiscoveryStore
from lean_explore.util.logging import setup_logging
from lean_explore.util.openrouter_client import OpenRouterClient

logger = logging.getLogger(__name__)

_LAST_LISTING_KEY = "last_listing_date"


def _open_store(state_directory: Path) -> DiscoveryStore:
    """Open the cache inside the state directory."""
    return DiscoveryStore(state_directory / "discovery.sqlite")


def _today() -> date:
    """Return the current date in UTC, the zone of every timestamp stored."""
    return datetime.now(timezone.utc).date()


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
    store = _open_store(context.obj["state_directory"])
    since = resolve_pushed_since(full, pushed_since, store.get_state(_LAST_LISTING_KEY))
    today = _today().isoformat()
    run = f"{'incremental' if since else 'full'}-{today}"
    logger.info("Listing run %s, pushed since %s", run, since or "any date")
    try:
        list_repositories(GithubClient(), store, context.obj["settings"], run, since)
        # Only a complete listing moves the date the next incremental one starts at.
        store.set_state(_LAST_LISTING_KEY, today)
    except (ListingError, GithubError) as error:
        raise click.ClickException(f"The listing is incomplete: {error}") from error
    finally:
        store.close()


@main.command("probe")
@click.option("--jobs", default=4, show_default=True, help="Queries in flight.")
@click.pass_context
def probe_command(context: click.Context, jobs: int) -> None:
    """Read the Lake files and README of repositories that pass the metadata."""
    settings = context.obj["settings"]
    store = _open_store(context.obj["state_directory"])
    _, candidates = evaluate(store, settings, through="metadata")
    records = [item.record for item in candidates]
    outcome = probe_repositories(GithubClient(), store, records, settings, jobs)
    store.close()
    _check("probe", outcome, settings)


@main.command("sources")
@click.option("--jobs", default=4, show_default=True, help="Parallel fetches.")
@click.option("--limit", default=None, type=int, help="Parse at most this many.")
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
    store = _open_store(state_directory)
    _, candidates = evaluate(store, settings, through="probe")
    outcome = run_sources(
        store,
        candidates[:limit],
        settings,
        work_directory or state_directory / "clones",
        jobs,
        keep,
    )
    store.close()
    _check("sources", outcome, settings)


@main.command("classify")
@click.option("--concurrency", default=8, show_default=True, help="Parallel requests.")
@click.option("--limit", default=None, type=int, help="Classify at most this many.")
@click.pass_context
def classify_command(
    context: click.Context, concurrency: int, limit: int | None
) -> None:
    """Classify candidates with the configured model (paid requests)."""
    settings = context.obj["settings"]
    if not os.getenv("OPENROUTER_API_KEY"):
        raise click.ClickException("OPENROUTER_API_KEY is not set")
    store = _open_store(context.obj["state_directory"])
    _, candidates = evaluate(store, settings)
    prompts = build_prompts(candidates[:limit], settings, _today())
    try:
        outcome = asyncio.run(
            classify_prompts(store, prompts, settings, OpenRouterClient(), concurrency)
        )
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    finally:
        store.close()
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
    store = _open_store(state_directory)
    output = output_directory or state_directory / "report"
    try:
        report = write_report(
            store,
            context.obj["settings"],
            output,
            _today(),
            prompt_sample,
            allow_degraded,
        )
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    finally:
        store.close()
    click.echo(json.dumps(report, indent=2))
    if not report["registry"]["written"]:
        problems = "; ".join(report["registry"]["problems"])
        raise click.ClickException(f"The previous registry was kept: {problems}")


if __name__ == "__main__":
    main()
