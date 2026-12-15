"""List Lean repositories through partitioned GitHub searches.

A full listing covers every creation date since ``earliest_creation`` and drops
cached repositories it no longer finds. An incremental listing adds
``pushed:>=<date>`` and so returns only repositories created or pushed since
then; their records replace the cached ones. GitHub search leaves forks out
unless asked for them.
"""

import calendar
import logging
import math
import time
from datetime import date
from typing import Any

from lean_explore.extract.discovery.github_client import GithubClient
from lean_explore.extract.discovery.search_planner import (
    SEARCH_RESULT_CAP,
    build_query,
    plan_partitions,
)
from lean_explore.extract.discovery.settings import DiscoverySettings
from lean_explore.extract.discovery.store import DiscoveryStore

logger = logging.getLogger(__name__)

PAGE_SIZE = 100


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
        "description": item.get("description") or "",
        "homepage": item.get("homepage") or "",
        "topics": item.get("topics") or [],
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

    def __init__(self, client: GithubClient, store: DiscoveryStore, run: str):
        """Bind the pager to a client, a cache and a run identifier."""
        self.client = client
        self.store = store
        self.run = run

    def page(self, query: str, page: int) -> dict[str, Any]:
        """Return one page of results, from the cache when this run has it."""
        cached = self.store.search_page(self.run, query, page)
        if cached is not None:
            return cached
        parameters: dict[str, str | int] = {
            "q": query,
            "per_page": PAGE_SIZE,
            "page": page,
        }
        for _ in range(3):
            payload = self.client.get("search/repositories", parameters).body
            if not payload.get("incomplete_results"):
                break
            logger.warning("Incomplete results for %r page %d, retrying", query, page)
        self.store.save_search_page(self.run, query, page, payload)
        return payload

    def count(self, query: str) -> int:
        """Return the result count of a query; its first page stays cached."""
        return int(self.page(query, 1)["total_count"])


def _day_start(day: str) -> int:
    """Return the Unix time of midnight UTC of an ISO date."""
    return calendar.timegm(date.fromisoformat(day).timetuple())


def list_repositories(
    client: GithubClient,
    store: DiscoveryStore,
    settings: DiscoverySettings,
    run: str,
    pushed_since: str | None = None,
    now: float | None = None,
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

    Returns:
        The number of repositories saved.
    """
    current = int(now if now is not None else time.time())
    base_query = settings.search_query
    if pushed_since:
        base_query = f"{base_query} pushed:>={pushed_since}"
    pager = SearchPager(client, store, run)
    plan = plan_partitions(
        base_query, _day_start(settings.earliest_creation), current, pager.count
    )
    logger.info("Planned %d partitions for %r", len(plan), base_query)
    listed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(current))
    saved = 0
    for partition, total in plan:
        query = build_query(base_query, partition)
        pages = math.ceil(min(total, SEARCH_RESULT_CAP) / PAGE_SIZE)
        items = [
            item
            for number in range(1, pages + 1)
            for item in pager.page(query, number).get("items", [])
        ]
        saved += store.save_repositories(
            (normalise_repository(item, listed_at) for item in items), run
        )
    store.drop_search_pages()
    if not pushed_since:
        forgotten = store.forget_unseen(run)
        logger.info("Dropped %d repositories that are gone from search", forgotten)
    logger.info("Listed %d repositories in %d requests", saved, client.request_count)
    return saved
