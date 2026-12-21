"""List Lean repositories through partitioned GitHub searches.

A full listing covers every creation date since ``earliest_creation``. An
incremental listing adds ``pushed:>=<date>`` and so returns only repositories
created or pushed since then; their records replace the cached ones. GitHub
search leaves forks out unless asked for them.

GitHub search can answer with partial results. A listing is complete only if
no answer was marked incomplete and the repositories returned add up to the
totals GitHub counted, within ``listing_tolerance``; otherwise the run fails
with ``ListingError`` and keeps what it saved. Only a complete full listing may
count a repository as missed, and a repository is dropped from the cache after
two such listings in a row missed it.
"""

import calendar
import logging
import math
import time
from collections.abc import Callable
from datetime import date
from typing import Any

from lean_explore.extract.discovery.github.client import GithubClient
from lean_explore.extract.discovery.github.search_planner import (
    SEARCH_RESULT_CAP,
    build_query,
    plan_partitions,
)
from lean_explore.extract.discovery.sanitise import (
    MAX_DESCRIPTION_CHARACTERS,
    clean_line,
    clean_topics,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.storage import DiscoveryStore

logger = logging.getLogger(__name__)

PAGE_SIZE = 100
_INCOMPLETE_ATTEMPTS = 4
_INCOMPLETE_BACKOFF_SECONDS = 20.0


class ListingError(RuntimeError):
    """A listing that GitHub did not answer in full."""


def normalise_repository(item: dict[str, Any], listed_at: str) -> dict[str, Any]:
    """Keep the fields of a search result that later stages use.

    Args:
        item: One entry of ``items`` in a repository search response.
        listed_at: Timestamp of the listing run.

    Returns:
        A flat record keyed by the lowercase ``owner/name``.
    """
    licence = item.get("license") or {}
    return {
        "key": item["full_name"].lower(),
        "full_name": item["full_name"],
        "node_id": item["node_id"],
        "url": item["html_url"],
        "clone_url": item["clone_url"],
        "description": clean_line(item.get("description"), MAX_DESCRIPTION_CHARACTERS),
        "homepage": clean_line(item.get("homepage"), MAX_DESCRIPTION_CHARACTERS),
        "topics": clean_topics(item.get("topics")),
        "stars": item.get("stargazers_count", 0),
        "forks": item.get("forks_count", 0),
        "licence": licence.get("spdx_id"),
        "licence_key": licence.get("key"),
        "created_at": item.get("created_at"),
        "pushed_at": item.get("pushed_at"),
        "size_kilobytes": item.get("size", 0),
        "default_branch": item.get("default_branch"),
        "archived": bool(item.get("archived")),
        "fork": bool(item.get("fork")),
        "mirror_url": item.get("mirror_url"),
        "is_template": bool(item.get("is_template")),
        "listed_at": listed_at,
    }


class SearchPager:
    """Fetch search pages through the cache of the current run."""

    def __init__(
        self,
        client: GithubClient,
        store: DiscoveryStore,
        run: str,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """Bind the pager to a client, a cache and a run identifier."""
        self.client = client
        self.store = store
        self.run = run
        self.sleep = sleep

    def page(self, query: str, page: int) -> dict[str, Any]:
        """Return one page of results, from the cache when this run has it.

        Only complete answers are cached or returned.

        Raises:
            ListingError: If GitHub keeps marking the answer incomplete or
                sends something else than a search result.
        """
        cached = self.store.search_page(self.run, query, page)
        if cached is not None:
            return cached
        parameters: dict[str, str | int] = {
            "q": query,
            "per_page": PAGE_SIZE,
            "page": page,
        }
        for attempt in range(1, _INCOMPLETE_ATTEMPTS + 1):
            payload = self.client.get("search/repositories", parameters).body
            if not isinstance(payload, dict) or "total_count" not in payload:
                raise ListingError(f"Unexpected search answer for {query!r}")
            if not payload.get("incomplete_results"):
                self.store.save_search_page(self.run, query, page, payload)
                return payload
            logger.warning("Incomplete results for %r page %d", query, page)
            if attempt < _INCOMPLETE_ATTEMPTS:
                self.sleep(_INCOMPLETE_BACKOFF_SECONDS * attempt)
        raise ListingError(
            f"GitHub keeps answering {query!r} page {page} with incomplete results"
        )

    def count(self, query: str) -> int:
        """Return the result count of a query; its first page stays cached."""
        return int(self.page(query, 1)["total_count"])


def _day_start(day: str) -> int:
    """Return the Unix time of midnight UTC of an ISO date."""
    return calendar.timegm(date.fromisoformat(day).timetuple())


def _list_partition(
    pager: SearchPager, query: str, total: int, listed_at: str
) -> list[dict[str, Any]]:
    """Fetch every page of one partition as records, one per repository."""
    pages = math.ceil(min(total, SEARCH_RESULT_CAP) / PAGE_SIZE)
    records = {}
    for number in range(1, pages + 1):
        for item in pager.page(query, number).get("items") or []:
            records[item["node_id"]] = normalise_repository(item, listed_at)
    return list(records.values())


def _require_complete_listing(
    store: DiscoveryStore,
    settings: DiscoverySettings,
    saved: int,
    expected: int,
    full_listing: bool,
) -> None:
    """Reject a listing that returned too few repositories.

    Args:
        store: Discovery cache; its search pages are dropped when the
            repositories returned do not add up to what GitHub counted.
        settings: Discovery settings (``listing_tolerance``).
        saved: Repositories saved by the listing.
        expected: Repositories GitHub counted across the partitions.
        full_listing: Whether the listing covered every repository.

    Raises:
        ListingError: If fewer repositories were saved than the tolerance
            allows, or a full listing returned none while the cache has some.
    """
    if saved < expected * (1 - settings.listing_tolerance):
        # The cached pages are the inconsistent answer; a rerun must ask again.
        store.drop_search_pages()
        raise ListingError(
            f"GitHub counted {expected} repositories but returned {saved}"
        )
    if full_listing and saved == 0 and store.repository_count() > 0:
        raise ListingError("A full listing returned no repository at all")


def list_repositories(
    client: GithubClient,
    store: DiscoveryStore,
    settings: DiscoverySettings,
    run: str,
    pushed_since: str | None = None,
    now: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """List repositories and save them in the store.

    Args:
        client: GitHub client.
        store: Discovery cache.
        settings: Discovery settings.
        run: Run identifier; search pages are cached under it.
        pushed_since: ISO date for an incremental listing, or None for a full
            one.
        now: Current Unix time, for tests.
        sleep: Function that waits a number of seconds.

    Returns:
        The number of repositories saved.

    Raises:
        ListingError: If the listing is incomplete. What was listed stays
            saved, the cached pages are kept so that a rerun resumes, and no
            repository is counted as missed.
    """
    current = int(now if now is not None else time.time())
    base_query = settings.search_query
    if pushed_since:
        base_query = f"{base_query} pushed:>={pushed_since}"
    store.drop_search_pages(keep_run=run)
    pager = SearchPager(client, store, run, sleep)
    plan = plan_partitions(
        base_query, _day_start(settings.earliest_creation), current, pager.count
    )
    logger.info("Planned %d partitions for %r", len(plan), base_query)
    listed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(current))
    saved = expected = 0
    for partition, total in plan:
        query = build_query(base_query, partition)
        records = _list_partition(pager, query, total, listed_at)
        saved += store.save_repositories(records, run)
        expected += min(total, SEARCH_RESULT_CAP)
    _require_complete_listing(store, settings, saved, expected, not pushed_since)
    store.drop_search_pages()
    if not pushed_since:
        forgotten = store.forget_unseen(run)
        logger.info("Dropped %d repositories that are gone from search", forgotten)
    logger.info("Listed %d repositories in %d requests", saved, client.request_count)
    return saved
