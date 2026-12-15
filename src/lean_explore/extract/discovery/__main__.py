"""Command line for repository discovery.

Run ``python -m lean_explore.extract.discovery --help`` for the commands. Every
command reads and writes the cache in ``--state-directory``.
"""

import asyncio
import json
import logging
import os
import time
from datetime import date, timedelta
from pathlib import Path

import click

from lean_explore.config import Config
from lean_explore.extract.discovery.funnel import evaluate
from lean_explore.extract.discovery.github_client import GithubClient
from lean_explore.extract.discovery.listing import list_repositories
from lean_explore.extract.discovery.probe import probe_repositories
from lean_explore.extract.discovery.report import write_report
from lean_explore.extract.discovery.settings import load_settings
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
    context.obj = {
        "state_directory": state_directory,
        "settings": load_settings(settings_path),
    }


@main.command("list")
@click.option("--full", is_flag=True, help="List every repository again.")
@click.option("--pushed-since", default=None, help="List repositories pushed since.")
@click.pass_context
def list_command(context: click.Context, full: bool, pushed_since: str | None) -> None:
    """List Lean repositories through partitioned GitHub searches."""
    store = _open_store(context.obj["state_directory"])
    since = resolve_pushed_since(full, pushed_since, store.get_state(_LAST_LISTING_KEY))
    today = time.strftime("%Y-%m-%d", time.gmtime())
    run = f"{'incremental' if since else 'full'}-{today}"
    logger.info("Listing run %s, pushed since %s", run, since or "any date")
    list_repositories(GithubClient(), store, context.obj["settings"], run, since)
    store.set_state(_LAST_LISTING_KEY, today)
    store.close()


@main.command("probe")
@click.option("--jobs", default=4, show_default=True, help="Queries in flight.")
@click.pass_context
def probe_command(context: click.Context, jobs: int) -> None:
    """Read the Lake files and README of repositories that pass the metadata."""
    store = _open_store(context.obj["state_directory"])
    _, candidates = evaluate(store, context.obj["settings"], through="metadata")
    records = [item.record for item in candidates]
    probe_repositories(GithubClient(), store, records, jobs)
    store.close()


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
    store = _open_store(state_directory)
    _, candidates = evaluate(store, context.obj["settings"], through="probe")
    run_sources(
        store,
        candidates[:limit],
        context.obj["settings"],
        work_directory or state_directory / "clones",
        jobs,
        keep,
    )
    store.close()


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
    prompts = build_prompts(candidates[:limit], settings, date.today())
    asyncio.run(
        classify_prompts(store, prompts, settings, OpenRouterClient(), concurrency)
    )
    store.close()


@main.command("report")
@click.option(
    "--output-directory",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for the outputs [default: <state>/report].",
)
@click.option("--prompt-sample", default=50, show_default=True, help="Prompts saved.")
@click.pass_context
def report_command(
    context: click.Context, output_directory: Path | None, prompt_sample: int
) -> None:
    """Write the funnel, the estimates, the registry and the prompt sample."""
    state_directory: Path = context.obj["state_directory"]
    store = _open_store(state_directory)
    output = output_directory or state_directory / "report"
    report = write_report(
        store, context.obj["settings"], output, date.today(), prompt_sample
    )
    store.close()
    click.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
