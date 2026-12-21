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

An interrupted listing resumes: the time it covers up to is stored with its
run identifier, so that a rerun asks the same queries and finds their pages in
the cache.
"""

import calendar
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from lean_explore.extract.discovery.github.client import GithubClient
from lean_explore.extract.discovery.github.search_planner import (
    SEARCH_RESULT_CAP,
    build_query,
    format_timestamp,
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
_LISTING_KEY = "unfinished_listing"
_RESUME_SECONDS = 24 * 3600
"""Age after which the pages of an interrupted listing are not used again."""


class ListingError(RuntimeError):
    """A listing that GitHub did not answer in full."""


@dataclass(frozen=True)
class ListingRun:
    """One listing, from its first request until it is complete.

    Attributes:
        run: Identifier under which its search pages are cached.
        pushed_since: Push date that bounds it, or None for a full listing.
        end: Unix time up to which it covers creation dates.
    """

    run: str
    pushed_since: str | None
    end: int


def _unfinished_listing(store: DiscoveryStore) -> ListingRun | None:
    """Return the listing that was started last if it did not complete."""
    stored = store.get_state(_LISTING_KEY)
    return ListingRun(**json.loads(stored)) if stored else None


def open_listing(
    store: DiscoveryStore, pushed_since: str | None, now: float
) -> ListingRun:
    """Return the interrupted listing to resume, or a new one.

    An interrupted listing is resumed when it asked for the same repositories
    and is less than a day old.
    """
    unfinished = _unfinished_listing(store)
    if (
        unfinished
        and unfinished.pushed_since == pushed_since
        and now - unfinished.end < _RESUME_SECONDS
    ):
        return unfinished
    kind = "incremental" if pushed_since else "full"
    return ListingRun(f"{kind}-{format_timestamp(int(now))}", pushed_since, int(now))


def normalise_repository(item: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields of a search result that later stages use.

    Args:
        item: One entry of ``items`` in a repository search response.

    Returns:
        A flat record keyed by the lowercase ``owner/name``.
    """
    licence = item.get("license") or {}
    return {
        "key": item["full_name"].lower(),
        "full_name": item["full_name"],
        "node_id": item["node_id"],
        "clone_url": item["clone_url"],
        "description": clean_line(item.get("description"), MAX_DESCRIPTION_CHARACTERS),
        "topics": clean_topics(item.get("topics")),
        "stars": item.get("stargazers_count", 0),
        "forks": item.get("forks_count", 0),
        "licence": licence.get("spdx_id"),
        "created_at": item.get("created_at"),
        "pushed_at": item.get("pushed_at"),
        "size_kilobytes": item.get("size", 0),
        "archived": bool(item.get("archived")),
        "fork": bool(item.get("fork")),
        "mirror_url": item.get("mirror_url"),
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


def _list_partition(pager: SearchPager, query: str, total: int) -> list[dict[str, Any]]:
    """Fetch every page of one partition as records, one per repository."""
    pages = math.ceil(min(total, SEARCH_RESULT_CAP) / PAGE_SIZE)
    records = {}
    for number in range(1, pages + 1):
        for item in pager.page(query, number).get("items") or []:
            records[item["node_id"]] = normalise_repository(item)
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
        run: Run identifier; search pages are cached under it. A run that was
            interrupted resumes when it is given the same identifier.
        pushed_since: ISO date for an incremental listing, or None for a full
            one.
        now: Unix time up to which a new run covers creation dates; defaults
            to the current time. A resumed run keeps the time it started with.
        sleep: Function that waits a number of seconds.

    Returns:
        The number of repositories saved.

    Raises:
        ListingError: If the listing is incomplete. What was listed stays
            saved, the cached pages are kept so that a rerun resumes, and no
            repository is counted as missed.
    """
    listing = _unfinished_listing(store)
    if listing is None or listing.run != run:
        end = int(now if now is not None else time.time())
        listing = ListingRun(run, pushed_since, end)
        store.set_state(_LISTING_KEY, json.dumps(asdict(listing)))
    base_query = settings.search_query
    if pushed_since:
        base_query = f"{base_query} pushed:>={pushed_since}"
    store.drop_search_pages(keep_run=run)
    pager = SearchPager(client, store, run, sleep)
    plan = plan_partitions(
        base_query, _day_start(settings.earliest_creation), listing.end, pager.count
    )
    logger.info("Planned %d partitions for %r", len(plan), base_query)
    saved = expected = 0
    for partition, total in plan:
        query = build_query(base_query, partition)
        records = _list_partition(pager, query, total)
        saved += store.save_repositories(records, run)
        expected += min(total, SEARCH_RESULT_CAP)
    _require_complete_listing(store, settings, saved, expected, not pushed_since)
    store.drop_search_pages()
    store.clear_state(_LISTING_KEY)
    if not pushed_since:
        forgotten = store.forget_unseen(run)
        logger.info("Dropped %d repositories that are gone from search", forgotten)
    logger.info("Listed %d repositories in %d requests", saved, client.request_count)
    return saved
